# Advanced RAG Chatbot

> **This project has a successor.** New work happens in
> [DocAnswer](https://github.com/mirzaasadijaz/Agentic-RAG-with-LangGraph-Hybrid-Search-Reranking),
> which includes the useful parts of this repository. Use DocAnswer for anything new.

A document chatbot with a FastAPI backend and a small web chat page. It answers
from files you upload, from web pages you add, or from a live web search, using
a LangGraph pipeline that grades its sources and checks its own answers.

## Original purpose

This was a reference implementation of "advanced RAG" techniques: how far
adaptive routing, hybrid search, reranking and self-checking improve on a plain
"search, then generate" chatbot, while staying small enough to read in one
sitting.

## What it does

- **Routing**: decides if a question needs the knowledge base at all.
- **Hybrid search**: Chroma vectors and BM25 keywords, fused by rank.
- **Reranking**: a local cross-encoder keeps the best passages.
- **Corrective retrieval**: grades each passage and falls back to a Tavily web
  search when none is relevant (needs a Tavily key).
- **Self-check**: tests the answer against its sources and rewrites it up to
  `MAX_SELF_CORRECT_RETRIES` times.
- **Follow-up questions**: rewritten into standalone questions using the chat history.
- **Ingestion**: PDF, TXT, MD and DOCX uploads, plus public web pages with an
  optional crawl of the same site.
- **Chat page**: answers appear word by word, with source tags.

## Architecture

```
frontend/                 static chat page, served by FastAPI
backend/app/
  main.py                 API endpoints and streaming
  graph/                  LangGraph state, nodes and wiring
  retrieval/store.py      Chroma + a JSONL copy of all chunks for BM25
  retrieval/reranker.py   cross-encoder/ms-marco-MiniLM-L-6-v2
  ingestion/              file loaders, web scraper, safe page fetching
  tools/web_search.py     Tavily
  llm.py, config.py       Gemini model and settings
backend/tests/            offline tests
```

```
question -> resolve follow-up -> route -> retrieve + rerank -> grade passages
         -> (web search if none is relevant) -> generate -> self-check -> answer
                                                   ^------ retry ------'
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status, model, web search availability |
| GET | `/api/sources` | Ingested sources and chunk counts |
| POST | `/api/ingest/documents` | Multipart upload (`files`) |
| POST | `/api/ingest/url` | `{url, crawl, max_pages}` |
| POST | `/api/chat` | `{message, thread_id}`; `thread_id` is required |
| GET | `/api/chat/stream` | Server-Sent Events: `token`, `reset`, `sources`, `done`, `stream_error` |

## Installation

Python 3.12, a [Gemini API key](https://aistudio.google.com/app/apikey), and
optionally a [Tavily key](https://tavily.com).

```bash
cd backend
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                               # add GOOGLE_API_KEY
uvicorn app.main:app --port 8000                   # run from backend/
```

Open http://localhost:8000. The embedding model (`all-MiniLM-L6-v2`) and the
reranker download from Hugging Face on first use.

Run the tests (no keys or downloads needed):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Limitations

- **No login or API key.** Anyone who can reach the port can chat, add documents
  and spend your Gemini quota. Run it on your own machine only.
- Conversations live in memory, are lost on restart and are never trimmed.
- When the sources don't cover a question, the model may answer from general
  knowledge. DocAnswer says that it couldn't find the answer instead.
- Uploading the same file twice stores it twice, and documents can't be removed
  without deleting `backend/data`.
- Each question makes several model calls, so free-tier limits are easy to hit.
- No Docker setup and no retrieval benchmark.

## Relationship to DocAnswer

| Here | In DocAnswer |
|---|---|
| FastAPI endpoints | Adapted, with an API key, rate limits and size limits |
| Web page ingestion and crawl | Adapted, with stricter address checks and citations that link to the page |
| Source list | Adapted |
| Conversation memory by `thread_id` | Replaced: the client sends the recent turns |
| Word-by-word answers | Not carried over: DocAnswer shows live steps, then the checked answer |
| HTML chat page | Not carried over: DocAnswer has a Streamlit interface |
| Hybrid search, reranking, grading, self-check | DocAnswer already had its own benchmarked version |

## License

No license file has been added, so all rights are reserved by default.

## Author

**Asad Ijaz**, GitHub: [@mirzaasadijaz](https://github.com/mirzaasadijaz)
