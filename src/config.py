"""Configuration centralisée pour l'Atelier 5 (Agentic AI & MCP)."""

from pathlib import Path
import os
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

DATA_DIR = PROJECT_ROOT / "data"
MANUALS_DIR = DATA_DIR / "manuals"
USER_PHOTOS_DIR = DATA_DIR / "user_photos"
EXTRACTED_IMAGES_DIR = DATA_DIR / "extracted_images"
WARRANTIES_FILE = DATA_DIR / "warranties.json"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# Fournisseur LLM ("google" par défaut, ou "openai")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google").strip().lower()

GOOGLE_CHAT_MODEL = os.getenv("GOOGLE_CHAT_MODEL", "gemini-3.5-flash-lite")
GOOGLE_VISION_MODEL = os.getenv("GOOGLE_VISION_MODEL", "gemini-3.5-flash-lite")
GOOGLE_EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL", "models/gemini-embedding-001")

OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

MCP_SERVER_HOST = os.getenv("MCP_SERVER_HOST", "127.0.0.1")
MCP_SERVER_PORT = int(os.getenv("MCP_SERVER_PORT", "24000"))
MCP_SERVER_URL = os.getenv(
    "MCP_SERVER_URL", f"http://{MCP_SERVER_HOST}:{MCP_SERVER_PORT}/mcp"
)

CHROMA_COLLECTION_NAME = "sav_manuals_multimodal"
