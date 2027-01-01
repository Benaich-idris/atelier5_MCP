"""Système multi-agents LangGraph pour le SAV (Atelier 5) :
START -> agent_orchestrateur
      -> agent_documentaire <-> tools_documentaire (MCP: RAG_multimodal) -> agent_orchestrateur -> END
      -> agent_garantie     <-> tools_garantie     (Local: consulter_garantie) -> agent_orchestrateur -> END
"""

import asyncio
from typing import Annotated, Literal, Optional, Sequence, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from src.config import MCP_SERVER_URL
from src.llm_factory import extract_text, get_chat_llm
from src.warranty_tool import consulter_garantie


class RoutingDecision(BaseModel):
    """Décision de routage prise par l'agent orchestrateur (une seule catégorie par demande)."""

    categorie: Literal["documentation", "garantie"] = Field(
        description=(
            "'documentation' pour le dépannage technique, voyants, pictogrammes, pannes ou manuels ; "
            "'garantie' pour la vérification de garantie à partir d'un numéro de série."
        )
    )
    justification: str = Field(
        description="Brève justification du choix de la catégorie."
    )


class SAVState(TypedDict):
    """État partagé du graphe LangGraph SAV."""

    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    photo_ref: Optional[str]
    categorie: Optional[Literal["documentation", "garantie"]]
    agent_selectionne: Optional[str]
    final_response: Optional[str]


async def load_mcp_tools(mcp_url: str = MCP_SERVER_URL) -> list[BaseTool]:
    """Charge les outils exposés par le serveur MCP (streamable-http)."""
    client = MultiServerMCPClient(
        {
            "sav_rag_server": {
                "transport": "streamable_http",
                "url": mcp_url,
            }
        }
    )
    return await client.get_tools()


def compile_sav_graph(
    mcp_tools: Sequence[BaseTool],
    model_name: Optional[str] = None,
    with_memory: bool = False,
):
    """Construit et compile le graphe LangGraph multi-agents SAV."""
    base_llm = get_chat_llm(model_name=model_name, temperature=0)
    router_llm = base_llm.with_structured_output(RoutingDecision)

    doc_tools = list(mcp_tools)
    warranty_tools = [consulter_garantie]

    llm_doc = base_llm.bind_tools(doc_tools) if doc_tools else base_llm
    llm_garantie = base_llm.bind_tools(warranty_tools)

    # --- Nœud 1 : Agent orchestrateur ---
    def agent_orchestrateur(state: SAVState) -> dict:
        # Si un agent spécialisé a déjà produit une réponse finale, l'orchestrateur termine le flux.
        if state.get("final_response"):
            return {}

        question = state["question"]
        photo_ref = state.get("photo_ref")
        prompt_text = (
            f"Question client : {question}\n"
            f"Photo jointe : {photo_ref if photo_ref else 'Aucune'}"
        )
        decision: RoutingDecision = router_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Tu es l'agent orchestrateur du service après-vente d'un distributeur "
                        "d'appareils électroniques. Chaque demande relève d'une seule catégorie :\n"
                        "- 'documentation' : dépannage, voyant, pictogramme, panne, utilisation, manuel.\n"
                        "- 'garantie' : vérification de garantie à partir d'un numéro de série."
                    )
                ),
                HumanMessage(content=prompt_text),
            ]
        )
        selected = (
            "agent_documentaire"
            if decision.categorie == "documentation"
            else "agent_garantie"
        )
        return {
            "categorie": decision.categorie,
            "agent_selectionne": selected,
        }

    def route_from_orchestrateur(
        state: SAVState,
    ) -> Literal["agent_documentaire", "agent_garantie", "__end__"]:
        if state.get("final_response"):
            return "__end__"
        if state.get("categorie") == "garantie":
            return "agent_garantie"
        return "agent_documentaire"

    # --- Nœud 2 : Agent documentaire (dépanneur) ---
    async def agent_documentaire(state: SAVState) -> dict:
        photo_info = (
            f" Une photo est jointe sous la référence exacte '{state['photo_ref']}'. "
            "Passe impérativement cette référence au paramètre `photo_ref` de l'outil `RAG_multimodal`."
            if state.get("photo_ref")
            else ""
        )
        system_msg = SystemMessage(
            content=(
                "Tu es l'agent documentaire (dépanneur) du SAV.\n"
                "Utilise l'outil distant `RAG_multimodal` (fourni via MCP) pour consulter les manuels "
                "techniques et les figures avant de répondre.\n"
                "Produis une réponse claire, structurée en français et explicitement sourcée "
                "(nom du manuel, pages, figures)." + photo_info
            )
        )
        response = await llm_doc.ainvoke([system_msg] + state["messages"])
        update: dict = {"messages": [response]}
        if isinstance(response, AIMessage) and not response.tool_calls:
            update["final_response"] = extract_text(response.content)
        return update

    def route_documentaire(
        state: SAVState,
    ) -> Literal["tools_documentaire", "agent_orchestrateur"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools_documentaire"
        return "agent_orchestrateur"

    # --- Nœud 3 : Agent vérificateur de garantie ---
    async def agent_garantie(state: SAVState) -> dict:
        system_msg = SystemMessage(
            content=(
                "Tu es l'agent vérificateur de garantie du SAV.\n"
                "Utilise l'outil local `consulter_garantie` avec le numéro de série fourni par le client "
                "pour vérifier l'état de garantie dans le registre.\n"
                "Réponds clairement en français en indiquant le modèle, le statut de garantie, "
                "les dates clés (achat et fin de garantie) et la couverture."
            )
        )
        response = await llm_garantie.ainvoke([system_msg] + state["messages"])
        update: dict = {"messages": [response]}
        if isinstance(response, AIMessage) and not response.tool_calls:
            update["final_response"] = extract_text(response.content)
        return update

    def route_garantie(
        state: SAVState,
    ) -> Literal["tools_garantie", "agent_orchestrateur"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools_garantie"
        return "agent_orchestrateur"

    # --- Construction du graphe LangGraph ---
    workflow = StateGraph(SAVState)
    workflow.add_node("agent_orchestrateur", agent_orchestrateur)
    workflow.add_node("agent_documentaire", agent_documentaire)
    workflow.add_node("tools_documentaire", ToolNode(doc_tools))
    workflow.add_node("agent_garantie", agent_garantie)
    workflow.add_node("tools_garantie", ToolNode(warranty_tools))

    workflow.add_edge(START, "agent_orchestrateur")
    workflow.add_conditional_edges(
        "agent_orchestrateur",
        route_from_orchestrateur,
        {
            "agent_documentaire": "agent_documentaire",
            "agent_garantie": "agent_garantie",
            "__end__": END,
        },
    )

    workflow.add_conditional_edges(
        "agent_documentaire",
        route_documentaire,
        {
            "tools_documentaire": "tools_documentaire",
            "agent_orchestrateur": "agent_orchestrateur",
        },
    )
    workflow.add_edge("tools_documentaire", "agent_documentaire")

    workflow.add_conditional_edges(
        "agent_garantie",
        route_garantie,
        {
            "tools_garantie": "tools_garantie",
            "agent_orchestrateur": "agent_orchestrateur",
        },
    )
    workflow.add_edge("tools_garantie", "agent_garantie")

    checkpointer = InMemorySaver() if with_memory else None
    return workflow.compile(checkpointer=checkpointer)


async def build_sav_graph(
    mcp_url: str = MCP_SERVER_URL,
    model_name: Optional[str] = None,
    with_memory: bool = False,
):
    """Charge les outils MCP distants puis compile le graphe LangGraph SAV."""
    mcp_tools = await load_mcp_tools(mcp_url=mcp_url)
    return compile_sav_graph(
        mcp_tools=mcp_tools,
        model_name=model_name,
        with_memory=with_memory,
    )


async def run_sav_request(
    graph,
    question: str,
    photo_ref: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> dict:
    """Exécute une demande SAV complète et retourne l'état final."""
    user_text = question
    if photo_ref:
        user_text = f"{question}\n[Référence photo jointe : {photo_ref}]"

    initial_state: SAVState = {
        "messages": [HumanMessage(content=user_text)],
        "question": question,
        "photo_ref": photo_ref,
        "categorie": None,
        "agent_selectionne": None,
        "final_response": None,
    }
    config = {"configurable": {"thread_id": thread_id}} if thread_id else None
    return await graph.ainvoke(initial_state, config=config)


async def _cli_demo() -> None:
    graph = await build_sav_graph()
    print("=== Exemple 1 — Assistance documentaire ===")
    res1 = await run_sav_request(
        graph,
        question="Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?",
        photo_ref="img_px200_01",
    )
    print(f"Catégorie : {res1['categorie']} | Agent : {res1['agent_selectionne']}")
    print(res1["final_response"])

    print("\n=== Exemple 2 — Vérification de garantie ===")
    res2 = await run_sav_request(
        graph,
        question="Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.",
    )
    print(f"Catégorie : {res2['categorie']} | Agent : {res2['agent_selectionne']}")
    print(res2["final_response"])


if __name__ == "__main__":
    asyncio.run(_cli_demo())
