"""Vector database management using ChromaDB with local and cloud embedding support."""

import hashlib
import logging
import math
import re
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from app.config import Settings
from app.ingestion import TextChunk

logger = logging.getLogger(__name__)


class HashingNGramEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic, zero-network local embedding fallback using hashed character/word n-grams."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "hashing_ngram_local"

    def __call__(self, input: Documents) -> Embeddings:
        embeddings: Embeddings = []
        for doc in input:
            vec = [0.0] * self.dim
            tokens = re.findall(r"[a-z0-9@._+-]+", doc.lower())
            # Word unigrams + character trigrams for robust semantic/keyword matching
            features = list(tokens)
            for token in tokens:
                if len(token) >= 3:
                    features.extend(token[i : i + 3] for i in range(len(token) - 2))
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[bucket] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            embeddings.append([v / norm for v in vec])
        return embeddings


class OpenAIEmbeddingWrapper(EmbeddingFunction[Documents]):
    """ChromaDB embedding function backed by OpenAI Embeddings API."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    @staticmethod
    def name() -> str:
        return "openai_embedding_wrapper"

    def __call__(self, input: Documents) -> Embeddings:
        resp = self.client.embeddings.create(model=self.model, input=list(input))
        return [item.embedding for item in resp.data]


class GeminiEmbeddingWrapper(EmbeddingFunction[Documents]):
    """ChromaDB embedding function backed by Google Gemini Embeddings API."""

    def __init__(self, api_key: str, model: str = "text-embedding-004") -> None:
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model

    @staticmethod
    def name() -> str:
        return "gemini_embedding_wrapper"

    def __call__(self, input: Documents) -> Embeddings:
        resp = self.client.models.embed_content(model=self.model, contents=list(input))
        return [list(e.values) for e in resp.embeddings]


def build_embedding_function(settings: Settings) -> EmbeddingFunction[Documents]:
    """Select the best available embedding function based on configuration."""
    provider = settings.embedding_provider
    if provider == "openai" and settings.openai_api_key:
        logger.info("Using OpenAI embeddings")
        return OpenAIEmbeddingWrapper(settings.openai_api_key)
    if provider == "gemini" and settings.gemini_api_key:
        logger.info("Using Gemini embeddings")
        return GeminiEmbeddingWrapper(settings.gemini_api_key)

    # Default: try ChromaDB's local ONNX all-MiniLM-L6-v2, fall back to deterministic hashing if offline
    try:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        ef = DefaultEmbeddingFunction()
        ef(["healthcheck"])
        logger.info("Using ChromaDB local ONNX all-MiniLM-L6-v2 embeddings")
        return ef
    except Exception as exc:
        logger.warning(
            "ONNX default embedding unavailable (%s); using local HashingNGramEmbeddingFunction.",
            exc,
        )
        return HashingNGramEmbeddingFunction()


class VectorStoreManager:
    """Manages document chunk embeddings and vector search in ChromaDB."""

    def __init__(self, settings: Settings, in_memory: bool = False) -> None:
        self.settings = settings
        self.embedding_fn = build_embedding_function(settings)
        if in_memory:
            self.client = chromadb.EphemeralClient()
        else:
            settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))

        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[TextChunk]) -> int:
        """Store text chunks and their vector embeddings in ChromaDB."""
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "document_id": c.document_id,
                "filename": c.filename,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info("Stored %d chunks in vector DB for document_id=%s", len(chunks), chunks[0].document_id)
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Perform semantic vector search, optionally scoped to a single document_id."""
        total = self.collection.count()
        if total == 0:
            return []

        where_filter = {"document_id": document_id} if document_id else None
        n_results = min(top_k, total)

        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict[str, Any]] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc_text, meta, dist in zip(docs, metas, dists):
            hits.append(
                {
                    "text": doc_text,
                    "metadata": meta,
                    "distance": round(float(dist), 4),
                    "score": round(1.0 - float(dist), 4),
                }
            )
        return hits

    def retrieve_context_for_document(self, document_id: str, top_k: Optional[int] = None) -> str:
        """Run targeted vector queries for complaint fields and return deduplicated context."""
        k = top_k or self.settings.vector_top_k
        targeted_queries = [
            "Customer Name, Email, Phone Number, Contact Information",
            "Complaint Category, Issue Description, Product or Service problem",
            "Resolution Provided, Action Taken, Escalation Required, Supporting Document, Case Status",
        ]

        seen_texts = set()
        ordered_chunks: List[tuple[int, str]] = []

        for q in targeted_queries:
            hits = self.search(query=q, top_k=k, document_id=document_id)
            for hit in hits:
                txt = hit["text"]
                if txt not in seen_texts:
                    seen_texts.add(txt)
                    idx = int(hit["metadata"].get("chunk_index", 0))
                    ordered_chunks.append((idx, txt))

        ordered_chunks.sort(key=lambda x: x[0])
        return "\n\n".join(txt for _, txt in ordered_chunks)
