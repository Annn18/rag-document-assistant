import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if available
load_dotenv()

# Base project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = DATA_DIR / "vectorstore"
UPLOAD_DIR = DATA_DIR / "uploads"

# Ensure directories exist
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _is_hosted_deployment() -> bool:
    """
    True when the app is running on a shared host (Streamlit Community Cloud)
    rather than on the user's own machine.

    Set RAG_PERSIST_VECTOR_STORE=1 or =0 to override the detection.
    """
    override = os.getenv("RAG_PERSIST_VECTOR_STORE", "").strip().lower()
    if override in {"1", "true", "yes", "on"}:
        return False
    if override in {"0", "false", "no", "off"}:
        return True
    if os.getenv("STREAMLIT_SHARING_MODE"):
        return True
    # Streamlit Community Cloud clones the repo into /mount/src/<repo>.
    return Path("/mount/src").exists()


# Vector store persistence.
# Saving index.faiss / index.pkl to disk is convenient for local runs, but on a
# hosted deployment those files live on the server and every visitor would share
# them, so one person's documents would be readable by the next. The index is
# therefore kept in memory, per session, whenever the app is hosted.
PERSIST_VECTOR_STORE = not _is_hosted_deployment()

# Chunking Configuration
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

# Retrieval Configuration
DEFAULT_TOP_K = 4
# FAISS L2 distance on normalized embeddings: 0 = identical, ~1.4 = unrelated.
# Retrieved chunks further away than this are treated as "not in the documents".
DEFAULT_MAX_DISTANCE = 1.2

# Embeddings Model Configuration
# sentence-transformers/all-MiniLM-L6-v2 is lightweight (80MB), fast on CPU, and high quality
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# HuggingFace LLM Configuration
DEFAULT_LOCAL_LLM = "google/flan-t5-base"
DEFAULT_HF_ENDPOINT_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"

# HuggingFace API Token
HF_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
