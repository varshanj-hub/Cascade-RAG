from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "cascade")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIMS: int = int(os.getenv("EMBEDDING_DIMS", 384))
EMBEDDING_DEVICE: str = os.getenv("EMBEDDING_DEVICE", "cpu")
LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_RETRIEVAL_RESULTS: int = int(os.getenv("MAX_RETRIEVAL_RESULTS", 20))
SELF_RAG_MAX_ITERATIONS: int = int(os.getenv("SELF_RAG_MAX_ITERATIONS", 3))

API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", 8000))
API_VERSION: str = os.getenv("API_VERSION", "1.0.0")
CORS_ORIGINS: str = os.getenv("CORS_ORIGINS", "*")
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
