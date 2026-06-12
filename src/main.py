import os
import logging
from dotenv import load_dotenv

load_dotenv(override=True)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.routes import chat_router, rag_router
from src.services.rag_services.chunking_service import ollama_client, db_client as rag_db_client
from src.services.rag_services.health_check import checkHealthOfServices, get_system_health

logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Returns the health status of the application and its dependencies."""
    health_report = await get_system_health(rag_db_client, ollama_client)
    return health_report


@app.on_event("startup")
async def startup_event():
    logger.info("Application starting up...")

    # 1. Check services and models health
    try:
        await checkHealthOfServices(rag_db_client, ollama_client)
        logger.info("Service and Model health check passed.")
    except Exception as e:
        logger.error(f"STARTUP HEALTH CHECK FAILED: {e}")




app.include_router(rag_router.router, prefix="/rag", tags=["RAG"])
app.include_router(chat_router.router, prefix="/ai", tags=["AI"])
