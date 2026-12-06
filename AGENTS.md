# AGENTS.md

This repository is a Python + Flask + LangChain RAG document processor for customer complaint documents (`.txt`, `.pdf`, `.docx`).

See [GEMINI.md](./GEMINI.md) and [README.md](./README.md) for full architecture, module responsibilities, and setup details.

## Quick Verification

```bash
.venv/bin/pytest -v
.venv/bin/python batch_process.py --data-dir data
```

## Core Rules

1. Use LangChain abstractions (`langchain_community.document_loaders`, `RecursiveCharacterTextSplitter`, `langchain_chroma.Chroma`, `ChatPromptTemplate`, `.with_structured_output()`, `RunnableParallel`) wherever applicable.
2. Preserve Pydantic v2 schemas in `app/schemas.py` and SQLAlchemy models in `app/database.py`.
3. Ensure zero-config local execution works without external API keys via `local_fallback` and `HashingNGramEmbeddings`.
4. Never commit `.env` files, API keys, or secrets.
