---
description: Coding and verification conventions for the RAG Document Processor repository
---

# Repository Rules

- **Framework & Patterns**: Use Flask app factory (`create_app` in `app/api.py`), Pydantic v2 (`app/schemas.py`), SQLAlchemy 2.x (`app/database.py`), and LangChain LCEL (`app/llm_client.py`, `app/workflow.py`).
- **Offline & Zero-Cost Compatibility**: Any changes to embeddings or LLM calls must preserve the offline `HashingNGramEmbeddings` and `local_fallback` paths so `.venv/bin/pytest -v` passes without API keys or network access.
- **Grounded Generation**: Prompts and fallback logic for `CustomerEmail` and `CaseSummary` must never invent facts outside the retrieved document context.
- **Testing**: Run `.venv/bin/pytest -v` after any modification to `app/`.
