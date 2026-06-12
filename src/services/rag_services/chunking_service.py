import asyncio
import os
import uuid


from fastapi import HTTPException
from ollama import Client
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    VectorParams, PointStruct, Distance,
    SparseVectorParams, SparseIndexParams, SparseVector,
    Prefetch, FusionQuery, Fusion
)
from fastembed import SparseTextEmbedding
from sentence_transformers import CrossEncoder

from src.config.settings import Config
from src.config.logger import log as logger
from .health_check import checkHealthOfServices
from .chunking_utils import extract_text, chunk_text
from .doc_status import set_status

from src.db.qdrant import get_qdrant_client

ollama_client = Client(host=Config.OLLAMA_API_URL)
db_client = get_qdrant_client()

PERSISTENT_STORAGE = os.path.join(os.getcwd(), "storage", "manuals")
COLLECTION_NAME = "uploaded_docs"
RETRIEVAL_SCORE_THRESHOLD = 0.45

_sparse_embedding_model = None
_reranker = None


def get_active_collection() -> str:
    """Resolve the concrete collection name for COLLECTION_NAME alias, or default to COLLECTION_NAME."""
    try:
        aliases_resp = db_client.get_aliases()
        for alias_desc in aliases_resp.aliases:
            if alias_desc.alias_name == COLLECTION_NAME:
                return alias_desc.collection_name
    except Exception as e:
        logger.warning(f"Failed to get collection aliases: {e}")
    return COLLECTION_NAME


def clear_concrete_collection_if_needed():
    """If COLLECTION_NAME exists as a concrete collection (not an alias), delete it to allow aliases."""
    try:
        collections = [c.name for c in db_client.get_collections().collections]
        if COLLECTION_NAME in collections:
            aliases = db_client.get_aliases().aliases
            is_alias = any(a.alias_name == COLLECTION_NAME for a in aliases)
            if not is_alias:
                logger.info(f"Deleting concrete collection '{COLLECTION_NAME}' to allow alias creation...")
                db_client.delete_collection(COLLECTION_NAME)
    except Exception as e:
        logger.warning(f"Failed to clear concrete collection: {e}")


def get_sparse_embedding_model() -> SparseTextEmbedding:
    global _sparse_embedding_model
    if _sparse_embedding_model is None:
        logger.info("Initializing fastembed SparseTextEmbedding model ('Qdrant/bm25')...")
        _sparse_embedding_model = SparseTextEmbedding("Qdrant/bm25")
    return _sparse_embedding_model


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        logger.info("Initializing CrossEncoder reranker model ('BAAI/bge-reranker-v2-m3')...")
        _reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
    return _reranker


async def rerank(query: str, chunks: list[dict], top_n: int = 5) -> list[dict]:
    """
    Rerank retrieved chunks using a cross-encoder.
    Returns top_n chunks sorted by score (descending).
    """
    if not chunks:
        return chunks
    reranker = await asyncio.to_thread(get_reranker)
    pairs = [(query, c["text"]) for c in chunks]
    scores = await asyncio.to_thread(reranker.predict, pairs)
    scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    
    top_chunks = []
    for score, chunk in scored[:top_n]:
        chunk = chunk.copy()
        chunk["rerank_score"] = round(float(score), 4)
        top_chunks.append(chunk)
        
    logger.debug(f"Reranker scores (top {top_n}): {[c['rerank_score'] for c in top_chunks]}")
    return top_chunks


os.makedirs(PERSISTENT_STORAGE, exist_ok=True)


async def embed_with_ollama(texts):
    embeddings = []
    logger.debug(f"Embedding {len(texts)} chunks...")
    
    for i, text in enumerate(texts):
        try:
            # After T4+T5: chunks are pre-sized to fit model context window.
            # Log a warning for any unexpectedly large chunks (should not occur).
            if len(text) > 4000:
                logger.warning(
                    f"Chunk {i} is unusually long ({len(text)} chars). "
                    f"Check chunking configuration — parent_chunk_size may be too large."
                )

            resp = await asyncio.to_thread(
                lambda: ollama_client.embed(Config.OLLAMA_EMBEDDING_MODEL, text)
            )
            embeddings.append(resp.embeddings[0])
            
            if i % 50 == 0 and i > 0:
                logger.debug(f"Progress: {i}/{len(texts)} chunks embedded")
                
        except Exception as e:
            logger.error(f"Failed to embed chunk {i} (length: {len(text)}): {e}")
            # If a single chunk fails, we might want to skip it or raise
            raise e
            
    return embeddings


async def queue_file_upload(file, background_tasks):
    try:
        await checkHealthOfServices(db_client, ollama_client)

        # Save uploaded file to persistent storage
        storage_path = os.path.join(PERSISTENT_STORAGE, file.filename)
        with open(storage_path, "wb") as f:
            f.write(await file.read())
        logger.debug(f"Saved file to persistent storage: {storage_path}")

        # Set initial status to pending
        set_status(file.filename, "pending", "Queued for background processing.")

        # Add background task
        background_tasks.add_task(process_document_in_background, file.filename, storage_path)
        
        return {
            "status": "processing",
            "filename": file.filename,
            "message": "File uploaded successfully. Vision parsing, layout recognition, and embedding have started in the background."
        }
    except Exception as e:
        logger.error(f"Failed to queue file upload {file.filename}: {e}")
        set_status(file.filename, "failed", f"Failed to queue file: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


async def process_document_in_background(filename: str, storage_path: str):
    logger.info(f"Background parsing and indexing started for document: {filename}")
    set_status(filename, "processing", "Vision parsing, layout recognition, and header splitting in progress...")
    try:
        # Clear legacy concrete collection if it exists to allow collection alias structure
        await asyncio.to_thread(clear_concrete_collection_if_needed)

        # Extract text & chunk in separate thread pool to prevent blocking the event loop
        text = await asyncio.to_thread(extract_text, storage_path, filename)
        chunks = await asyncio.to_thread(chunk_text, text)
        logger.info(f"Background parsing: {len(chunks)} chunks extracted for {filename}")

        if len(chunks) == 0:
            logger.error(f"Background indexing failed for {filename}: No text chunks extracted")
            set_status(filename, "failed", "No text chunks could be extracted from this document.")
            return

        set_status(filename, "processing", f"Generating embeddings for {len(chunks)} chunks...")
        # Extract text strings for embedding
        chunk_texts = [c["text"] for c in chunks]
        embeddings = await embed_with_ollama(chunk_texts)

        # Generate sparse embeddings using fastembed in thread pool
        sparse_embeddings = await asyncio.to_thread(
            lambda: list(get_sparse_embedding_model().embed(chunk_texts))
        )
        sparse_vectors = [
            SparseVector(indices=list(se.indices), values=list(se.values))
            for se in sparse_embeddings
        ]

        # Connect to Qdrant
        alias_exists = False
        current_collection = None
        try:
            aliases_resp = await asyncio.to_thread(db_client.get_aliases)
            for alias_desc in aliases_resp.aliases:
                if alias_desc.alias_name == COLLECTION_NAME:
                    alias_exists = True
                    current_collection = alias_desc.collection_name
                    break
        except Exception as e:
            logger.warning(f"Failed to check Qdrant aliases: {e}")

        if not alias_exists:
            BLUE_COLLECTION = f"{COLLECTION_NAME}_blue"
            logger.info(f"Recreating blue collection '{BLUE_COLLECTION}' with dense + sparse vector configurations...")
            await asyncio.to_thread(
                db_client.recreate_collection,
                collection_name=BLUE_COLLECTION,
                vectors_config={
                    "dense": VectorParams(size=len(embeddings[0]), distance=Distance.COSINE)
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams(on_disk=False)
                    )
                }
            )
            # Create alias pointing to blue collection
            from qdrant_client.http.models import CreateAliasOperation, CreateAlias
            await asyncio.to_thread(
                db_client.update_collection_aliases,
                change_aliases_operations=[
                    CreateAliasOperation(
                        create_alias=CreateAlias(
                            collection_name=BLUE_COLLECTION,
                            alias_name=COLLECTION_NAME
                        )
                    )
                ]
            )
            current_collection = BLUE_COLLECTION
        else:
            # Check if active collection has sparse configured (in case it was migrated)
            try:
                col_info = await asyncio.to_thread(db_client.get_collection, current_collection)
                if getattr(col_info.config, "sparse_vectors_config", None) is None:
                    # Recreate it with sparse configured if missing
                    logger.info(f"Sparse config missing on '{current_collection}'. Recreating...")
                    await asyncio.to_thread(
                        db_client.recreate_collection,
                        collection_name=current_collection,
                        vectors_config={
                            "dense": VectorParams(size=len(embeddings[0]), distance=Distance.COSINE)
                        },
                        sparse_vectors_config={
                            "sparse": SparseVectorParams(
                                index=SparseIndexParams(on_disk=False)
                            )
                        }
                    )
            except Exception as e:
                logger.warning(f"Failed to check collection sparse config: {e}")

        set_status(filename, "processing", f"Uploading {len(chunks)} vectors to vector store...")
        # Upload to Qdrant in batches of 50
        UPSERT_BATCH_SIZE = 50
        for batch_start in range(0, len(chunks), UPSERT_BATCH_SIZE):
            batch_end = min(batch_start + UPSERT_BATCH_SIZE, len(chunks))
            batch_points = [
                PointStruct(
                    id=uuid.uuid4().hex,
                    vector={
                        "dense": embeddings[i],
                        "sparse": sparse_vectors[i]
                    },
                    payload={
                        "text": chunks[i]["text"],
                        "parent_text": chunks[i].get("parent_text", chunks[i]["text"]),
                        "source": filename,
                        "section": chunks[i]["section"]
                    },  # type: ignore
                )
                for i in range(batch_start, batch_end)
            ]
            await asyncio.to_thread(
                db_client.upsert,
                collection_name=current_collection,
                points=batch_points
            )
            logger.debug(f"Upserted batch {batch_start//UPSERT_BATCH_SIZE + 1}: points {batch_start} to {batch_end}")

        logger.info(f"Background indexing successfully completed for {filename}. Uploaded {len(chunks)} chunks to Qdrant.")
        set_status(filename, "done", "Indexed successfully.", chunk_count=len(chunks))
    except Exception as e:
        logger.error(f"Background indexing failed for {filename} with error: {e}", exc_info=True)
        set_status(filename, "failed", f"Failed during processing: {str(e)}")


async def retrieve(query: str, top_k: int = 10, score_threshold: float = RETRIEVAL_SCORE_THRESHOLD):
    # Check if active collection exists
    active_col = get_active_collection()
    try:
        collections = await asyncio.to_thread(db_client.get_collections)
        if active_col not in [c.name for c in collections.collections]:
            logger.warning(f"Active collection '{active_col}' does not exist. No documents have been indexed yet.")
            return {
                "answer": "No documents have been uploaded or indexed yet.",
                "sources": [],
                "chunks": [],
                "retrieved_count": 0
            }
    except Exception as e:
        logger.warning(f"Failed to check collections: {e}")

    # 1. Convert query to dense embedding
    query_embedding_obj = await asyncio.to_thread(
        lambda: ollama_client.embed(Config.OLLAMA_EMBEDDING_MODEL, query)
    )
    query_embedding = query_embedding_obj.embeddings[0]

    # Convert query to sparse embedding
    query_sparse_obj = list(get_sparse_embedding_model().embed([query]))[0]
    query_sparse_vector = SparseVector(
        indices=list(query_sparse_obj.indices),
        values=list(query_sparse_obj.values)
    )

    # 2. Search in Qdrant using Hybrid Prefetch (dense + sparse) fused with RRF
    # We fetch more candidate points (top_k * 3) for the reranker to evaluate
    results = await asyncio.to_thread(
        db_client.query_points,
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(
                query=query_embedding,
                using="dense",
                limit=top_k * 3,
                score_threshold=score_threshold
            ),
            Prefetch(
                query=query_sparse_vector,
                using="sparse",
                limit=top_k * 3
            )
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k * 3,
        with_payload=True
    )
    points = results.points

    # Early exit if no chunks pass
    if not points:
        logger.warning(f"No chunks retrieved for query: '{query[:80]}'")
        return {
            "answer": "I could not find relevant information in the uploaded documents for your query.",
            "sources": [],
            "chunks": [],
            "retrieved_count": 0
        }

    # Prepare chunks with metadata for reranking
    chunks_with_meta = [
        {
            "text": r.payload["text"],
            "parent_text": r.payload.get("parent_text", r.payload["text"]),
            "source": r.payload.get("source", "Unknown"),
            "section": r.payload.get("section", "General"),
            "score": round(r.score, 4)  # original RRF score
        }
        for r in points
    ]

    # 3. Rerank retrieved chunks with CrossEncoder (T9)
    reranked_chunks = await rerank(query, chunks_with_meta, top_n=top_k)

    context_texts = [c["parent_text"] for c in reranked_chunks]
    
    doc_sources = []
    for c in reranked_chunks:
        source = c["source"]
        section = c["section"]
        doc_sources.append(f"{source} (Section: {section})")
        
    doc_sources = list(set(doc_sources))

    # Debug: Log what we found
    if context_texts:
        logger.debug(f"Retrieved and reranked {len(context_texts)} chunks. Top rerank score: {reranked_chunks[0]['rerank_score']}")
    else:
        logger.warning("No relevant chunks found after reranking!")

    # 4. Generate answer with potential fallback
    answer, used_docs = await generate_answer(query, context_chunks=context_texts)
    
    # If AI had to use its own knowledge, set source to "AI"
    final_sources = doc_sources if used_docs else ["AI (General Knowledge)"]
    
    return {
        "answer": answer,
        "sources": final_sources,
        "chunks": reranked_chunks,
        "retrieved_count": len(reranked_chunks)
    }


async def generate_answer(query: str, context_chunks: list[str]):
    context_text = "\n".join(context_chunks)
    
    # Balanced prompt: Allow domain knowledge but refuse off-topic consumer/personal queries
    prompt = (
        f"You are Machinewise AI, a technical expert in industrial IoT and machine monitoring. "
        f"Use the provided context to answer the question accurately.\n\n"
        f"GUIDELINES:\n"
        f"1. PRIORITIZE the provided context for specific details (port numbers, settings, procedures).\n"
        f"2. If the question is about industrial machines, CNC, or factory operations but not explicitly covered in the context, you MAY use your general technical knowledge to provide a helpful answer. Start such answers with '[GENERAL KNOWLEDGE] '.\n"
        f"3. If the question is COMPLETELY UNRELATED to the industrial domain (e.g., consumer electronics, sports, personal advice), clearly state that you are specialized in industrial monitoring and cannot assist with that topic.\n"
        f"4. Always maintain a professional, industrial-focused tone.\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION: {query}\n"
        f"ANSWER:"
    )

    response_obj = await asyncio.to_thread(
        lambda: ollama_client.generate(Config.OLLAMA_MODEL, prompt)
    )
    
    response_text = response_obj.get("response", "").strip()
    
    # Detect if AI used general knowledge or stated info is missing
    used_docs = True
    response_lower = response_text.lower()
    
    # Phrases that indicate the AI couldn't find info in context
    missing_info_indicators = [
        "[general knowledge]",
        "not found in the context",
        "not mentioned in the context",
        "context does not contain",
        "provided documents do not provide",
        "i don't have information",
        "no information is provided"
    ]

    if any(indicator in response_lower for indicator in missing_info_indicators):
        if "[GENERAL KNOWLEDGE]" in response_text:
            used_docs = False
            response_text = response_text.replace("[GENERAL KNOWLEDGE]", "").strip()
        
    return response_text, used_docs


async def dropCollection():
    db_client.delete_collection(COLLECTION_NAME)


async def re_embed_all_documents():
    try:
        await checkHealthOfServices(db_client, ollama_client)

        # Clear legacy concrete collection if it exists to allow collection alias structure
        clear_concrete_collection_if_needed()

        BLUE_COLLECTION = f"{COLLECTION_NAME}_blue"
        GREEN_COLLECTION = f"{COLLECTION_NAME}_green"

        # Check which collection the alias is currently pointing to
        current_collection = None
        try:
            aliases_resp = db_client.get_aliases()
            for alias_desc in aliases_resp.aliases:
                if alias_desc.alias_name == COLLECTION_NAME:
                    current_collection = alias_desc.collection_name
                    break
        except Exception as e:
            logger.warning(f"Could not check aliases: {e}")

        # Target collection is the opposite of the current one
        if current_collection == BLUE_COLLECTION:
            target_collection = GREEN_COLLECTION
        else:
            target_collection = BLUE_COLLECTION

        logger.info(f"Blue-green re-embedding: Rebuilding to '{target_collection}'...")

        # Recreate target collection (ensuring it's clean and configured for hybrid search)
        dummy_embedding = await asyncio.to_thread(
            lambda: ollama_client.embed(Config.OLLAMA_EMBEDDING_MODEL, "test").embeddings[0]
        )
        vector_size = len(dummy_embedding)

        db_client.recreate_collection(
            collection_name=target_collection,
            vectors_config={
                "dense": VectorParams(size=vector_size, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(on_disk=False)
                )
            }
        )

        files = [
            f
            for f in os.listdir(PERSISTENT_STORAGE)
            if os.path.isfile(os.path.join(PERSISTENT_STORAGE, f))
        ]
        logger.info(f"Re-embedding {len(files)} files from persistent storage...")

        for file_name in files:
            file_path = os.path.join(PERSISTENT_STORAGE, file_name)
            text = extract_text(file_path, file_name)
            chunks = chunk_text(text)
            if not chunks:
                logger.warning(f"No chunks extracted from {file_name}, skipping...")
                continue

            chunk_texts = [c["text"] for c in chunks]
            embeddings = await embed_with_ollama(chunk_texts)

            # Generate sparse embeddings using fastembed
            sparse_embeddings = list(get_sparse_embedding_model().embed(chunk_texts))
            sparse_vectors = [
                SparseVector(indices=list(se.indices), values=list(se.values))
                for se in sparse_embeddings
            ]

            # Upsert in batches of 50
            BATCH_SIZE = 50
            for i in range(0, len(chunks), BATCH_SIZE):
                batch_end = min(i + BATCH_SIZE, len(chunks))
                points = [
                    PointStruct(
                        id=uuid.uuid4().hex,
                        vector={
                            "dense": embeddings[j],
                            "sparse": sparse_vectors[j]
                        },
                        payload={
                            "text": chunks[j]["text"],
                            "parent_text": chunks[j].get("parent_text", chunks[j]["text"]),
                            "source": file_name,
                            "section": chunks[j]["section"]
                        },  # type: ignore
                    )
                    for j in range(i, batch_end)
                ]
                db_client.upsert(collection_name=target_collection, points=points)

            logger.info(f"Uploaded {len(chunks)} chunks for {file_name}")

        # Atomically swap the alias
        from qdrant_client.http.models import CreateAliasOperation, CreateAlias, DeleteAliasOperation, DeleteAlias
        operations = [
            CreateAliasOperation(
                create_alias=CreateAlias(
                    collection_name=target_collection,
                    alias_name=COLLECTION_NAME
                )
            )
        ]
        if current_collection:
            operations.append(
                DeleteAliasOperation(
                    delete_alias=DeleteAlias(
                        alias_name=COLLECTION_NAME,
                        collection_name=current_collection
                    )
                )
            )

        db_client.update_collection_aliases(change_aliases_operations=operations)
        logger.info(f"Successfully swapped alias '{COLLECTION_NAME}' to point to '{target_collection}'")

        # Drop old concrete collection
        if current_collection:
            try:
                db_client.delete_collection(current_collection)
                logger.info(f"Dropped old concrete collection: {current_collection}")
            except Exception as e:
                logger.warning(f"Failed to drop old concrete collection {current_collection}: {e}")

        return {"message": f"Re-embedding of {len(files)} documents completed successfully using blue-green swap."}

    except Exception as e:
        logger.error(f"Failed to re-embed documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


async def listUploadedDocuments():
    try:
        os.makedirs(PERSISTENT_STORAGE, exist_ok=True)
        from src.services.rag_services.doc_status import get_all_statuses

        # Files on disk
        disk_files = {
            f: os.path.getsize(os.path.join(PERSISTENT_STORAGE, f))
            for f in os.listdir(PERSISTENT_STORAGE)
            if os.path.isfile(os.path.join(PERSISTENT_STORAGE, f))
        }

        # Files indexed in Qdrant (scroll to get unique sources)
        indexed_sources: set[str] = set()
        active_col = get_active_collection()
        try:
            collections = [c.name for c in db_client.get_collections().collections]
            if active_col in collections:
                offset = None
                while True:
                    resp, next_offset = db_client.scroll(
                        collection_name=active_col,
                        limit=100,
                        with_payload=["source"],
                        offset=offset
                    )
                    retrieved_points, next_offset = resp
                    for pt in retrieved_points:
                        if src := pt.payload.get("source"):
                            indexed_sources.add(src)
                    if not next_offset:
                        break
                    offset = next_offset
        except Exception as e:
            logger.warning(f"Could not enumerate Qdrant sources: {e}")

        status_map = {s["filename"]: s for s in get_all_statuses()}

        documents = []
        for fname, size in disk_files.items():
            documents.append({
                "filename": fname,
                "size_bytes": size,
                "indexed_in_qdrant": fname in indexed_sources,
                "processing_status": status_map.get(fname, {}).get("status", "unknown"),
                "chunk_count": status_map.get(fname, {}).get("chunk_count", 0),
            })

        # Orphan vectors (in Qdrant but not on disk)
        orphan_vectors = [s for s in indexed_sources if s not in disk_files]

        return {
            "documents": documents,
            "count": len(documents),
            "orphan_vectors": orphan_vectors,
        }
    except Exception as e:
        logger.error(f"Failed to list documents: {str(e)}")
        raise HTTPException(status_code=500, detail="Could not list documents")


async def delete_document(filename: str):
    try:
        storage_path = os.path.join(PERSISTENT_STORAGE, filename)

        # 1. Check if file exists
        if not os.path.exists(storage_path):
            raise HTTPException(status_code=404, detail=f"File '{filename}' not found in storage.")

        # 2. Delete file from persistent storage
        os.remove(storage_path)
        logger.info(f"Deleted file from storage: {storage_path}")

        # 3. Check if Qdrant collection exists
        active_col = get_active_collection()
        collections = [c.name for c in db_client.get_collections().collections]
        if active_col not in collections:
            logger.info(f"Collection '{active_col}' does not exist. Skipping vector deletion.")
            return {"message": f"File '{filename}' deleted, no vector data to clean."}

        # 4. Fetch all points where payload.source == filename
        # We need to search by payload since Qdrant doesn't support direct delete-by-payload
        # So we'll scroll through all points with the given source

        points_to_delete = []
        offset = None

        while True:
            # Scroll through points matching the source
            response = db_client.scroll(
                collection_name=active_col,
                scroll_filter={"must": [{"key": "source", "match": {"value": filename}}]},
                limit=100,
                with_payload=True,
                offset=offset,
            )
            retrieved_points, next_offset = response

            # Filter points with matching source
            for point in retrieved_points:
                if point.payload.get("source") == filename:
                    points_to_delete.append(point.id)

            # Break if no more results
            if not next_offset:
                break
            offset = next_offset

        # 5. Delete matching points from Qdrant
        if points_to_delete:
            db_client.delete(collection_name=active_col, points_selector=points_to_delete)
            logger.info(
                f"Deleted {len(points_to_delete)} vector points for '{filename}' from Qdrant"
            )
        else:
            logger.info(f"No vector points found for '{filename}' in Qdrant")

        return {
            "message": f"Successfully deleted '{filename}' and removed {len(points_to_delete)} associated vector(s)."
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document '{filename}': {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")
