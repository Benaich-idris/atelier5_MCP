"""Pipeline d'indexation multimodale (PDF -> Texte + Images -> Embeddings -> ChromaDB)."""

import argparse
import base64
import shutil
from pathlib import Path

import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EXTRACTED_IMAGES_DIR,
    MANUALS_DIR,
    OPENAI_EMBEDDING_MODEL,
    OPENAI_VISION_MODEL,
)


def encode_image_base64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def describe_manual_figure(
    vision_llm: ChatOpenAI, image_path: Path, source_name: str, page_num: int, page_context: str
) -> str:
    """Utilise le LLM multimodal pour décrire précisément une figure/pictogramme extrait d'un manuel PDF."""
    b64 = encode_image_base64(image_path)
    prompt = (
        f"Tu analyses une figure extraite du manuel technique '{source_name}' (page {page_num}).\n"
        "Décris précisément en français :\n"
        "1. La couleur et l'état du voyant LED (fixe, clignotant, couleur).\n"
        "2. La forme exacte du pictogramme ou symbole affiché.\n"
        "3. Le code d'erreur et la signification technique visibles sur la figure.\n"
        "Sois concis, factuel et précis pour faciliter la recherche sémantique.\n\n"
        f"Contexte textuel de la page :\n{page_context[:800]}"
    )
    msg = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            },
        ]
    )
    response = vision_llm.invoke([msg])
    return str(response.content).strip()


def extract_documents_from_pdfs(use_vision: bool = True) -> list[Document]:
    """Extrait les passages textuels et les images/figures de tous les manuels PDF."""
    EXTRACTED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
    vision_llm = ChatOpenAI(model=OPENAI_VISION_MODEL, temperature=0) if use_vision else None

    documents: list[Document] = []
    pdf_files = sorted(MANUALS_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"Aucun manuel PDF trouvé dans {MANUALS_DIR}. Exécutez d'abord `poetry run python -m src.generate_sample_data`."
        )

    for pdf_path in pdf_files:
        print(f"Traitement du manuel : {pdf_path.name}")
        doc = pymupdf.open(pdf_path)
        for page_idx, page in enumerate(doc, start=1):
            # 1. Extraction du texte
            raw_text = page.get_text("text").strip()
            if raw_text:
                chunks = splitter.split_text(raw_text)
                for chunk_idx, chunk in enumerate(chunks, start=1):
                    documents.append(
                        Document(
                            page_content=chunk,
                            metadata={
                                "modality": "text",
                                "source": pdf_path.name,
                                "page": page_idx,
                                "chunk_id": f"{pdf_path.stem}_p{page_idx}_t{chunk_idx}",
                            },
                        )
                    )

            # 2. Extraction des figures/images intégrées
            seen_xrefs: set[int] = set()
            for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                ext = base_image.get("ext", "png")
                figure_id = f"{pdf_path.stem}_p{page_idx}_fig{img_idx}"
                img_out = EXTRACTED_IMAGES_DIR / f"{figure_id}.{ext}"
                img_out.write_bytes(image_bytes)

                if vision_llm is not None:
                    description = describe_manual_figure(
                        vision_llm=vision_llm,
                        image_path=img_out,
                        source_name=pdf_path.name,
                        page_num=page_idx,
                        page_context=raw_text,
                    )
                else:
                    description = f"Figure {figure_id} extraite de {pdf_path.name} (page {page_idx}). {raw_text[:400]}"

                documents.append(
                    Document(
                        page_content=f"[FIGURE {figure_id} | {pdf_path.name} p.{page_idx}]\n{description}",
                        metadata={
                            "modality": "image",
                            "source": pdf_path.name,
                            "page": page_idx,
                            "figure_id": figure_id,
                            "image_path": str(img_out),
                        },
                    )
                )
                print(f"  -> Figure indexée : {figure_id} (page {page_idx})")
        doc.close()

    return documents


def build_vectorstore(reset: bool = True) -> Chroma:
    """Construit et persiste la base vectorielle ChromaDB multimodale."""
    if reset and CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    docs = extract_documents_from_pdfs(use_vision=True)
    embeddings = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )

    n_text = sum(1 for d in docs if d.metadata.get("modality") == "text")
    n_img = sum(1 for d in docs if d.metadata.get("modality") == "image")
    print(
        f"\nIndexation ChromaDB terminée dans {CHROMA_DIR} : "
        f"{n_text} passages texte + {n_img} figures indexées."
    )
    return vectorstore


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexe les manuels PDF (texte + images) dans ChromaDB.")
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Ne pas supprimer l'index ChromaDB existant avant l'indexation.",
    )
    args = parser.parse_args()
    build_vectorstore(reset=not args.no_reset)


if __name__ == "__main__":
    main()
