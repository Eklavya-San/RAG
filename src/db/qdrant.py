"""Shared Qdrant client singleton."""
from qdrant_client import QdrantClient
from src.config.settings import config

_qdrant_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(
            host=config.QDRANT_HOST,
            port=config.QDRANT_PORT,
            check_compatibility=False
        )
    return _qdrant_client
