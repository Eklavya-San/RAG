# run.py
from dotenv import load_dotenv

load_dotenv(override=True)

import uvicorn
from src.config.settings import Config


if __name__ == "__main__":
    print(f"Starting server on http://{Config.HOST}:{Config.PORT}")
    print(f"Environment: {Config.ENVIRONMENT}")

    uvicorn.run(
        "src.main:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=Config.RELOAD,
    )
