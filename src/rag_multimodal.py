"""Moteur RAG multimodal interrogé par le serveur MCP (outil `RAG_multimodal`)."""

import base64
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    OPENAI_EMBEDDING_MODEL,
    OPENAI_VISION_MODEL,
    USER_PHOTOS_DIR,
)


def _encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _mime_for_path(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    if ext in ("jpg", "jpeg"):
        return "image/jpeg"
    if ext == "webp":
        return "image/webp"
    return "image/png"


def resolve_photo_path(photo_ref: Optional[str]) -> Optional[Path]:
    """Résout une référence photo (ex: 'img_px200_01') vers le fichier image correspondant."""
    if not photo_ref:
        return None
    ref = photo_ref.strip()
    if not ref:
        return None

    direct = Path(ref)
    if direct.is_file():
        return direct

    for candidate in (
        USER_PHOTOS_DIR / ref,
        USER_PHOTOS_DIR / f"{ref}.png",
        USER_PHOTOS_DIR / f"{ref}.jpg",
        USER_PHOTOS_DIR / f"{ref}.jpeg",
    ):
        if candidate.is_file():
            return candidate
    return None


def _get_vectorstore() -> Chroma:
    if not CHROMA_DIR.exists():
        raise RuntimeError(
            f"La base ChromaDB est introuvable dans {CHROMA_DIR}. "
            "Exécutez d'abord `poetry run python -m src.ingest`."
        )
    embeddings = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)
    return Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )


def _analyze_user_photo(vision_llm: ChatOpenAI, photo_path: Path, question: str) -> str:
    """Analyse la photo fournie par le client pour enrichir la requête de recherche RAG."""
    b64 = _encode_image(photo_path)
    mime = _mime_for_path(photo_path)
    msg = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "Décris en 2-3 phrases précises ce qui est visible sur cette photo d'appareil "
                    "(modèle visible, couleur/clignotement du voyant LED, forme exacte du pictogramme à l'écran) "
                    f"pour aider à retrouver la section correspondante dans le manuel technique.\nQuestion client : {question}"
                ),
            },
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    )
    resp = vision_llm.invoke([msg])
    return str(resp.content).strip()


def query_multimodal_rag(question: str, photo_ref: Optional[str] = None) -> str:
    """Recherche des passages texte et des figures dans ChromaDB et génère une réponse sourcée."""
    vectorstore = _get_vectorstore()
    vision_llm = ChatOpenAI(model=OPENAI_VISION_MODEL, temperature=0)

    photo_path = resolve_photo_path(photo_ref)
    photo_analysis = ""
    if photo_path is not None:
        photo_analysis = _analyze_user_photo(vision_llm, photo_path, question)

    enriched_query = f"{question}\n{photo_analysis}".strip()

    # Recherche dans les passages textuels ET dans les figures indexées
    text_docs = vectorstore.similarity_search(
        enriched_query, k=4, filter={"modality": "text"}
    )
    image_docs = vectorstore.similarity_search(
        enriched_query, k=3, filter={"modality": "image"}
    )

    context_blocks: list[str] = []
    for d in text_docs:
        src = d.metadata.get("source", "inconnu")
        page = d.metadata.get("page", "?")
        context_blocks.append(f"[Texte | Source: {src}, page {page}]\n{d.page_content}")

    for d in image_docs:
        src = d.metadata.get("source", "inconnu")
        page = d.metadata.get("page", "?")
        fig_id = d.metadata.get("figure_id", "figure")
        context_blocks.append(f"[Figure | Source: {src}, page {page}, id: {fig_id}]\n{d.page_content}")

    # Construction du message multimodal final (texte + photo client + figures du manuel)
    user_content: list[dict] = [
        {
            "type": "text",
            "text": (
                f"Question du client : {question}\n"
                + (
                    f"Référence photo jointe : {photo_ref} (fichier : {photo_path.name})\n"
                    f"Analyse visuelle de la photo client : {photo_analysis}\n"
                    if photo_path
                    else "Aucune photo jointe.\n"
                )
                + "\n--- EXTRAITS ET FIGURES DES MANUELS ---\n"
                + "\n\n".join(context_blocks)
            ),
        }
    ]

    if photo_path is not None:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{_mime_for_path(photo_path)};base64,{_encode_image(photo_path)}"
                },
            }
        )

    for d in image_docs[:2]:
        img_path_str = d.metadata.get("image_path")
        if img_path_str:
            p = Path(img_path_str)
            if p.is_file():
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{_mime_for_path(p)};base64,{_encode_image(p)}"
                        },
                    }
                )

    system_msg = SystemMessage(
        content=(
            "Tu es un agent RAG multimodal expert du service après-vente technique.\n"
            "En t'appuyant UNIQUEMENT sur les passages textuels et les figures extraits des manuels fournis :\n"
            "1. Identifie précisément la signification du voyant / pictogramme ou de la panne.\n"
            "2. Donne les étapes de dépannage claires et ordonnées issues du manuel.\n"
            "3. Cite explicitement tes sources (nom du manuel PDF, numéro(s) de page et référence de figure).\n"
            "Si une information n'est pas présente dans les manuels fournis, indique-le honnêtement."
        )
    )

    response = vision_llm.invoke([system_msg, HumanMessage(content=user_content)])
    return str(response.content)
