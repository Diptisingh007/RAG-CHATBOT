<div align="center">

# 🤖 RAG Chatbot

**A Retrieval-Augmented Generation (RAG) chatbot powered by FastAPI, Cohere embeddings, Pinecone, and Google Gemini**

Answers user questions strictly grounded in your Markdown documentation with built-in prompt-injection resistance.

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LangChain-Orchestration-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/Pinecone-Vector%20DB-000000?style=for-the-badge" alt="Pinecone" />
  <img src="https://img.shields.io/badge/Cohere-Embeddings-39594D?style=for-the-badge" alt="Cohere" />
  <img src="https://img.shields.io/badge/Gemini-2.5%20Flash%20Lite-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini" />
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
</p>

<p>
  <a href="#-chat-preview">Preview</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-configuration">Configuration</a> •
  <a href="#-deployment">Deployment</a>
</p>

</div>

---

## 🖼️ Chat Preview

<table>
  <tr>
    <td><img src="imgs/ragchat1.jpg" alt="Chat Example 1" width="100%" /></td>
    <td><img src="imgs/ragchat2.jpg" alt="Chat Example 2" width="100%" /></td>
    <td><img src="imgs/ragchat3.jpg" alt="Chat Example 3" width="100%" /></td>
    <td><img src="imgs/ragchat4.jpg" alt="Chat Example 4" width="100%" /></td>
  </tr>
</table>

---

## 🏗️ Architecture

### Document Ingestion (Startup)

```mermaid
flowchart LR
    A["docs/*.md"] --> B["app/loader.py<br/>TextLoader"]
    B --> C["app/splitter.py<br/>Markdown Header +<br/>Recursive Splitter"]
    C --> D["Cohere Embeddings<br/>embed-english-v3.0 (1024d)"]
    D --> E["Pinecone Vector Store<br/>namespace: md-rag"]
```

### Question Answering (`POST /chat`)

```mermaid
flowchart LR
    U["User<br/>static/index.html"] -->|"POST /chat"| R["app/routes.py<br/>FastAPI Validation"]
    R --> C["app/chat.py<br/>RAG Chain"]
    C --> V["app/vectorstore.py<br/>Top-4 Similarity Search"]
    V --> P["Pinecone Index"]
    P --> C
    C --> G["Gemini 2.5 Flash Lite<br/>Grounded Prompt"]
    G --> U
```

---

## 📂 Project Structure

<details open>
<summary><strong>Click to expand / collapse</strong></summary>

```text
.
├── app/
│   ├── __init__.py
│   ├── chat.py          # Retrieval + Gemini generation chain (lazy init & safe parsing)
│   ├── config.py        # Environment variables & tunable constants
│   ├── loader.py        # Loads .md files from docs/ with source metadata
│   ├── routes.py        # FastAPI POST /chat endpoint with input validation
│   ├── splitter.py      # Two-pass Markdown-aware chunking
│   └── vectorstore.py   # Cohere embeddings + Pinecone upsert/query
├── docs/                # Markdown knowledge base
├── imgs/                # Chat UI screenshots
├── static/
│   └── index.html       # Minimal dark-mode chat frontend
├── .env.example         # Environment variable template
├── main.py              # FastAPI entry point & startup lifespan
├── dockerfile           # Slim Python 3.12 container
├── pyproject.toml
├── requirements.txt
├── uv.lock
├── .python-version
└── .dockerignore
```

</details>

---

## 🔑 Environment Variables

Copy `.env.example` to `.env` and fill in your keys:

```env
COHERE_API_KEY=your_cohere_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_index_name
GOOGLE_API_KEY=your_google_ai_studio_key

# Optional
PINECONE_NAMESPACE=md-rag
DOCS_FOLDER=./docs
```

| Service | Setup Link | Note |
|---|---|---|
| **Cohere** | [dashboard.cohere.com/api-keys](https://dashboard.cohere.com/api-keys) | Embedding model: `embed-english-v3.0` |
| **Pinecone** | [app.pinecone.io](https://app.pinecone.io/) | Serverless index: `dimensions=1024`, `metric=cosine` |
| **Google AI** | [aistudio.google.com/app/api-keys](https://aistudio.google.com/app/api-keys) | Generation model: `gemini-2.5-flash-lite` |

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/Diptisingh007/RAG-CHATBOT.git
cd RAG-CHATBOT

# 2. Install dependencies
uv sync

# 3. Configure environment variables
cp .env.example .env
# Edit .env with your API keys

# 4. Run the server
uv run uvicorn main:app --reload --port 8000
```

Live demo **[https://rag-chatbot-1-5uuz.onrender.com]** — startup logs confirm indexing:

```text
[loader] loaded 3 file(s) from ./docs
[splitter] header chunks: 42
[splitter] final chunks : 61
[vectorstore] cleared namespace 'md-rag'
[vectorstore] upserted 61 vectors
```

---

## ⚙️ Configuration

All tunable constants live in `app/config.py`:

| Constant | Default | Purpose |
|---|---|---|
| `COHERE_EMBED_MODEL` | `embed-english-v3.0` | Embedding model (1024-dim vectors) |
| `GEMINI_MODEL` | `gemini-2.5-flash-lite` | LLM for grounded answer generation |
| `LLM_TEMPERATURE` | `0` | Fully deterministic output |
| `CHUNK_SIZE` | `1000` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks |
| `TOP_K` | `4` | Chunks retrieved per query |
| `MAX_HISTORY_TURNS` | `10` | Reserved for future multi-turn memory |
| `PINECONE_NAMESPACE` | `md-rag` | Isolates vectors inside the index |

<details>
<summary><strong>How Two-Pass Chunking & Prompt Guardrails Work</strong></summary>

1. **Pass 1 — `MarkdownHeaderTextSplitter`:** Splits on `#`, `##`, `###` and retains headers in both content and metadata so sections stay intact.
2. **Pass 2 — `RecursiveCharacterTextSplitter`:** Caps chunks at `1000` chars (`150` overlap) using `["\n## ", "\n### ", "\n\n", "\n", " ", ""]` and drops noise chunks under 20 characters.
3. **System Prompt Guardrails:** Instructs Gemini to answer strictly from retrieved docs, say *"I don't know"* when missing, keep answers concise, and treat retrieved context as raw data to resist prompt injection.

</details>

---

## 🐳 Deployment

```bash
docker build -f dockerfile -t rag-chatbot .
docker run -p 8000:8000 --env-file .env rag-chatbot
```

- Uses `${PORT:-8000}`, so it works out of the box on platforms like Render or Railway
- Set `COHERE_API_KEY`, `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, and `GOOGLE_API_KEY` in your platform's environment settings
- Because the app re-indexes `docs/` on startup, consider a higher startup-probe timeout on cold starts

---

## ⚠️ Known Limitations

- **No conversation memory:** Each question is handled independently to keep token usage low
- **Re-indexes on every restart:** Convenient in development; worth gating behind a flag in production
- **Markdown only:** Currently supports `.md` files (extend `app/loader.py` for `.pdf`, `.txt`, or `.docx`)
