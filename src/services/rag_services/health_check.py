from datetime import datetime
from src.config.logger import log as logger
from fastapi import HTTPException
from src.config.settings import Config


async def checkHealthOfServices(db_client, ollama_client):
    """Simple health check that raises an exception if any service is down."""
    health = await get_system_health(db_client, ollama_client)
    if health["status"] != "healthy":
        error_details = health.get("details", "Service unhealthy")
        raise ConnectionError(error_details)
    return True


async def get_system_health(db_client, ollama_client):
    """Detailed health check that returns a status report."""
    report = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "services": {
            "qdrant": {"status": "unknown"},
            "ollama": {"status": "unknown"}
        }
    }

    # 1. Qdrant check
    try:
        db_client.get_collections()
        report["services"]["qdrant"] = {"status": "healthy", "host": Config.QDRANT_HOST}
    except Exception as e:
        report["services"]["qdrant"] = {"status": "unhealthy", "error": str(e)}
        report["status"] = "unhealthy"

    # 2. Ollama check
    try:
        models_response = ollama_client.list()
        models_list = models_response.get('models', []) if isinstance(models_response, dict) else getattr(models_response, 'models', [])
        
        available_models = []
        for m in models_list:
            name = m.get('name') if isinstance(m, dict) else getattr(m, 'name', None)
            if not name:
                name = m.get('model') if isinstance(m, dict) else getattr(m, 'model', None)
            if name:
                available_models.append(name)

        # Check required models
        required = [Config.OLLAMA_MODEL, Config.OLLAMA_EMBEDDING_MODEL]
        missing = [m for m in required if m not in available_models and f"{m}:latest" not in available_models]

        if missing:
            report["services"]["ollama"] = {
                "status": "degraded",
                "available_models": available_models,
                "missing_models": missing,
                "error": "Required models not pulled"
            }
            report["status"] = "unhealthy"
        else:
            report["services"]["ollama"] = {
                "status": "healthy",
                "available_models": available_models
            }
    except Exception as e:
        report["services"]["ollama"] = {"status": "unhealthy", "error": str(e)}
        report["status"] = "unhealthy"

    return report
