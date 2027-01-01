# Atelier 5 — Service Après-Vente Multi-Agents (LangChain, LangGraph, RAG Multimodal & MCP)

Implémentation complète de l'**Activité Pratique n° 5** : automatisation du service après-vente d'un distributeur d'appareils électroniques avec :
- **Agent orchestrateur (LangGraph)** qui classe chaque demande dans une seule catégorie (`documentation` ou `garantie`), délègue à l'agent spécialisé, puis termine le flux dès réception de la réponse finale.
- **Agent documentaire (dépanneur)** doté d'un `ToolNode` connecté en **MCP Streamable HTTP** à l'outil distant `RAG_multimodal` adossé à **ChromaDB** (texte + figures extraites des manuels PDF).
- **Agent vérificateur de garantie** doté d'un `ToolNode` appelant l'outil local `consulter_garantie` sur un registre en lecture seule (`data/warranties.json`).

## Architecture

```
START ──► agent_orchestrateur ──► END (réponse finale)
             ▲          ▲
             │          │
             ▼          ▼
  agent_documentaire   agent_garantie
         ▲                 ▲
         ▼                 ▼
  tools_documentaire   tools_garantie
         │                 │
   MCP Streamable HTTP     ▼
         ▼         consulter_garantie (@tool)
    Serveur MCP            │
         ▼         data/warranties.json
  RAG_multimodal (@tool)
         ▼
      ChromaDB ◄── Embeddings (Texte + Images extraites des PDF)
```

## Démarrage rapide

### 1. Configurer la clé API (Google Gemini gratuit par défaut, ou OpenAI)
Copiez `.env.example` vers `.env` et renseignez votre clé `GOOGLE_API_KEY` (gratuite sur https://aistudio.google.com/apikey) :
```powershell
Copy-Item .env.example .env
```
*(Pour utiliser OpenAI à la place, définissez `LLM_PROVIDER=openai` et `OPENAI_API_KEY=...` dans `.env`.)*

### 2. Installer les dépendances (Poetry)
```powershell
poetry install
```

### 3. Générer les données d'exemple (déjà générées)
```powershell
poetry run python -m src.generate_sample_data
```

### 4. Indexer les manuels PDF (texte + figures) dans ChromaDB
```powershell
poetry run python -m src.ingest
```

### 5. Démarrer le serveur MCP (Terminal 1)
```powershell
poetry run python -m src.mcp_server
```
Le serveur écoute par défaut sur `http://127.0.0.1:24000/mcp` (transport `streamable-http`).

*(Optionnel)* Tester le serveur avec **MCP Inspector** :
```powershell
npx @modelcontextprotocol/inspector
```
Puis sélectionnez **Streamable HTTP** et l'URL `http://127.0.0.1:24000/mcp`.

### 6. Exécuter le système multi-agents (Terminal 2 ou Notebook)
- **En ligne de commande :**
  ```powershell
  poetry run python -m src.graph
  ```
- **En Notebook Jupyter :** ouvrez `atelier5_demo.ipynb` et sélectionnez l'interpréteur Poetry du projet.
