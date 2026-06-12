import os
import logging
import uuid
from src.config.settings import config
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import Client
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, PointStruct, Distance
from qdrant_client.models import Filter, FieldCondition, MatchValue

logger = logging.getLogger(__name__)

OLLAMA_EMBEDDING_MODEL = config.OLLAMA_EMBEDDING_MODEL
COLLECTION_NAME = "system_manual"

from src.db.qdrant import get_qdrant_client

ollama_client = Client(host=config.OLLAMA_API_URL)
db_client = get_qdrant_client()


def _embed(texts: list[str]) -> list[list[float]]:
    return [ollama_client.embed(OLLAMA_EMBEDDING_MODEL, t).embeddings[0] for t in texts]


def reindex_manual_pdf(pdf_path: str = "user-manual.pdf"):
    try:
        if not os.path.exists(pdf_path):
            return False, f"PDF not found at: {pdf_path}", 0

        logger.info(f"Loading and vision-parsing PDF: {pdf_path}")
        from src.services.rag_services.chunking_utils import extract_text, chunk_text
        
        # Parse PDF using Marker and chunk by Markdown structure
        text = extract_text(pdf_path, pdf_path)
        chunks = chunk_text(text)
        logger.info(f"Created {len(chunks)} chunks from manual PDF")

        if not chunks:
            return False, "No chunks generated from PDF", 0

        texts = [c["text"] for c in chunks]

        logger.info("Generating embeddings...")
        embeddings = _embed(texts)
        vector_size = len(embeddings[0])
        logger.info(f"Embedding dimension: {vector_size}")

        # Drop existing collection if exists
        try:
            existing = [c.name for c in db_client.get_collections().collections]
            if COLLECTION_NAME in existing:
                db_client.delete_collection(COLLECTION_NAME)
                logger.info(f"Dropped existing collection: {COLLECTION_NAME}")
        except Exception as e:
            logger.warning(f"Error checking/dropping collection: {e}")

        # Create fresh collection with retry/handling for "already exists on disk"
        try:
            db_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
        except Exception as e:
            if "already exists" in str(e).lower():
                logger.info("Collection exists on disk but not in registry. Forcing recreate...")
                db_client.delete_collection(COLLECTION_NAME)
                db_client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )
            else:
                raise e

        logger.info(f"Created collection '{COLLECTION_NAME}' with dim={vector_size}")

        # Upload in batches of 50 to avoid memory issues
        batch_size = 50
        for i in range(0, len(texts), batch_size):
            batch_points = [
                PointStruct(
                    id=uuid.uuid4().hex,
                    vector=embeddings[j],
                    payload={
                        "text": chunks[j]["text"],
                        "source": pdf_path,
                        "section": chunks[j]["section"],
                    },
                )
                for j in range(i, min(i + batch_size, len(texts)))
            ]
            db_client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
            logger.info(
                f"Uploaded batch {i//batch_size + 1}: points {i} to {i + len(batch_points)}"
            )

        logger.info(f"Done. Total {len(texts)} vectors uploaded.")
        return True, f"Indexed manual PDF into {len(chunks)} chunks using vision parser", len(chunks)

    except Exception as e:
        logger.error(f"Reindexing failed: {e}", exc_info=True)
        return False, f"Reindexing failed: {str(e)}", 0


def search_manual_content(query: str, top_k: int = 5, score_threshold: float = 0.0):
    try:
        logger.info(f"[SEARCH] Incoming query: '{query}'")
        collections = [c.name for c in db_client.get_collections().collections]
        if COLLECTION_NAME not in collections:
            logger.error(
                f"Collection '{COLLECTION_NAME}' not found. Run reindex_manual_pdf() first."
            )
            return None

        query_embedding = ollama_client.embed(OLLAMA_EMBEDDING_MODEL, query).embeddings[0]
        logger.info(f"Query embedding dim: {len(query_embedding)}")

        # Use query_points (newer API, replaces deprecated search)
        results = db_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )

        return results.points

    except Exception as e:
        logger.error(f"Search failed: {e}", exc_info=True)
        return None


def format_manual_results(query: str, results) -> str:
    if not results:
        return (
            f"**No Manual Information Found**\n\n"
            f'Could not find relevant information for: "{query}"\n\n'
            f"**Try:**\n"
            f"- Rephrasing your question\n"
            f"- Using different keywords\n"
            f"- Being more specific about the procedure\n\n"
            f"Or contact your supervisor for guidance."
        )

    response = f"**Manual Search Results**\n"
    response += f"**Query:** {query}\n\n"
    response += "─" * 60 + "\n\n"

    seen = set()
    count = 0

    for point in results:
        text = point.payload.get("text", "").strip()
        if text in seen:
            continue
        seen.add(text)
        count += 1

        response += f"**Section {count}:**\n{text}\n"

        page = point.payload.get("page")
        source = point.payload.get("source", "")
        section = point.payload.get("section")
        
        if section:
            response += f"\n*Source: {os.path.basename(source)} (Section: {section})*\n"
        elif page is not None:
            response += f"\n*Source: Page {int(page) + 1}*\n"
        elif source:
            response += f"\n*Source: {os.path.basename(source)}*\n"

        response += f"\n{'─' * 60}\n\n"

    response += "**Tips:**\n"
    response += "- Check page numbers to find more detail in the PDF\n"
    response += "- Try more specific questions if results seem incomplete\n\n"
    response += "*Always follow your facility's safety protocols.*"

    return response
