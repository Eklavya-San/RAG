import os

from fastapi import APIRouter, UploadFile, File, Query, HTTPException, BackgroundTasks, status
from fastapi.responses import FileResponse

from src.services.rag_services import chunking_service
from src.services.rag_services.chunking_service import PERSISTENT_STORAGE
from src.models.chat_model import QueryRequest
from src.services.rag_services.doc_status import get_status, get_all_statuses

router = APIRouter()


@router.post("/upload", status_code=status.HTTP_202_ACCEPTED)
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    response = await chunking_service.queue_file_upload(file, background_tasks)
    return response


@router.post("/query")
async def query_doc(query: QueryRequest):
    response = await chunking_service.retrieve(query.question)
    return {"response": response}


@router.get("/re-embed-all")
async def re_embed_all_docs():
    return await chunking_service.re_embed_all_documents()


@router.get("/list-docs")
async def list_docs():
    return await chunking_service.listUploadedDocuments()


@router.delete("/docs")
async def delete_doc(filename: str = Query(..., description="Name of the file to delete")):
    return await chunking_service.delete_document(filename)


@router.get("/file/{filename}")
async def get_file(filename: str):
    file_path = os.path.join(PERSISTENT_STORAGE, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path)


@router.get("/status")
async def get_all_doc_statuses():
    """List processing status of all uploaded documents."""
    return {"statuses": get_all_statuses()}


@router.get("/status/{filename}")
async def get_doc_status(filename: str):
    """Check processing status of an uploaded document."""
    status = get_status(filename)
    if not status:
        raise HTTPException(status_code=404, detail=f"No status found for '{filename}'. Has it been uploaded?")
    return status
