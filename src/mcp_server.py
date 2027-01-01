"""Serveur MCP (Streamable HTTP) publiant l'outil distant `RAG_multimodal`."""

from mcp.server.fastmcp import FastMCP

from src.config import MCP_SERVER_HOST, MCP_SERVER_PORT
from src.rag_multimodal import query_multimodal_rag

mcp = FastMCP(
    name="sav-rag-mcp-server",
    host=MCP_SERVER_HOST,
    port=MCP_SERVER_PORT,
    stateless_http=True,
)


@mcp.tool()
def RAG_multimodal(question: str, photo_ref: str = "") -> str:
    """Recherche des passages et des figures dans les manuels techniques (ChromaDB)
    pour répondre à une question de dépannage avec une réponse sourcée.

    Args:
        question: La question technique ou description de la panne posée par le client.
        photo_ref: Référence optionnelle de la photo jointe par le client (ex: 'img_px200_01').

    Returns:
        Une réponse technique sourcée (manuel, pages, figures) basée sur le RAG multimodal.
    """
    print(f"[MCP Server] Appel de RAG_multimodal(question={question!r}, photo_ref={photo_ref!r})")
    return query_multimodal_rag(question=question, photo_ref=photo_ref or None)


if __name__ == "__main__":
    print(f"Démarrage du serveur MCP sur http://{MCP_SERVER_HOST}:{MCP_SERVER_PORT}/mcp ...")
    mcp.run(transport="streamable-http")
