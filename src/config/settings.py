import os
from dotenv import load_dotenv

load_dotenv(override=True)


class Config:
    # server config
    PORT = int(os.getenv("PORT", 8453))
    HOST = os.getenv("HOST", "127.0.0.1")
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
    LOG_DIR = os.getenv("LOG_DIR", "/logs")

    # API configuration
    OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "https://ai.machinewiseapp.in/api")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:12b")
    OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest")
    QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
    QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
    # Feature flags
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    RELOAD = ENVIRONMENT.lower() == "development"


config = Config()
