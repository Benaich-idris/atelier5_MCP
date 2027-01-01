"""Fabrique centralisée pour les modèles de chat, vision et embeddings (Google Gemini ou OpenAI)."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from src.config import (
    GOOGLE_CHAT_MODEL,
    GOOGLE_EMBEDDING_MODEL,
    GOOGLE_VISION_MODEL,
    LLM_PROVIDER,
    OPENAI_CHAT_MODEL,
    OPENAI_EMBEDDING_MODEL,
    OPENAI_VISION_MODEL,
)


def get_chat_llm(model_name: str | None = None, temperature: float = 0) -> BaseChatModel:
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model_name or OPENAI_CHAT_MODEL, temperature=temperature)

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name or GOOGLE_CHAT_MODEL,
        temperature=temperature,
    )


def get_vision_llm(model_name: str | None = None, temperature: float = 0) -> BaseChatModel:
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model_name or OPENAI_VISION_MODEL, temperature=temperature)

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name or GOOGLE_VISION_MODEL,
        temperature=temperature,
    )


def get_embeddings(model_name: str | None = None) -> Embeddings:
    if LLM_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model_name or OPENAI_EMBEDDING_MODEL)

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=model_name or GOOGLE_EMBEDDING_MODEL,
    )


def extract_text(content) -> str:
    """Normalise le contenu texte retourné par Gemini ou OpenAI."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()
