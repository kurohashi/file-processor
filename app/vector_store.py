"""Vector database management using LangChain Chroma and LangChain Embeddings."""

import hashlib
import logging
import math
import re
from typing import Any, Dict, List, Optional

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import Settings

logger = logging.getLogger(__name__)


class HashingNGramEmbeddings(Embeddings):
    """Zero-network local LangChain Embeddings fallback using hashed word/char n-grams."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9@._+-]+", text.lower())
        features = list(tokens) + [
            t[i : i + 3] for t in tokens if len(t) >= 3 for i in range(len(t) - 2)
        ]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            vec[bucket] += 1.0 if (digest[4] & 1) == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class ChromaDefaultEmbeddings(Embeddings):
    """LangChain Embeddings wrapper around ChromaDB's local ONNX all-MiniLM-L6-v2 model."""

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()
        self._fn(["healthcheck"])

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [list(map(float, v)) for v in self._fn(texts)]

    def embed_query(self, text: str) -> List[float]:
        return list(map(float, self._fn([text])[0]))


def build_embeddings(settings: Settings) -> Embeddings:
    """Select the configured LangChain Embeddings provider with offline fallback."""
    if settings.embedding_provider == "openai" and settings.openai_api_key:
        from langchain_openai import OpenAIEmbeddings

        logger.info("Using LangChain OpenAIEmbeddings")
        return OpenAIEmbeddings(api_key=settings.openai_api_key)

    if settings.embedding_provider == "gemini" and settings.gemini_api_key:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        logger.info("Using LangChain GoogleGenerativeAIEmbeddings")
        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model, google_api_key=settings.gemini_api_key
        )

    try:
        emb = ChromaDefaultEmbeddings()
        logger.info("Using local ONNX all-MiniLM-L6-v2 embeddings")
        return emb
    except Exception as exc:
        logger.warning("ONNX embeddings unavailable (%s); using HashingNGramEmbeddings.", exc)
        return HashingNGramEmbeddings()


class VectorStoreManager:
    """Manages document chunk embeddings and vector search via LangChain Chroma."""

    def __init__(self, settings: Settings, in_memory: bool = False) -> None:
        self.settings = settings
        embeddings = build_embeddings(settings)
        # Scope collection name by embedding provider to prevent dimension mismatch
        # when switching between local (384-dim), Gemini (3072-dim), and OpenAI (1536-dim).
        if isinstance(embeddings, ChromaDefaultEmbeddings):
            emb_tag = "onnx"
        elif isinstance(embeddings, HashingNGramEmbeddings):
            emb_tag = "local"
        else:
            emb_tag = settings.embedding_provider
        collection_name = f"{settings.chroma_collection_name}_{emb_tag}"

        if in_memory:
            self.store = Chroma(
                collection_name=collection_name,
                embedding_function=embeddings,
                client=chromadb.EphemeralClient(),
            )
        else:
            settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
            self.store = Chroma(
                collection_name=collection_name,
                embedding_function=embeddings,
                persist_directory=str(settings.chroma_persist_dir),
            )

    def count(self) -> int:
        """Return total number of stored vector chunks."""
        return len(self.store.get(include=[])["ids"])

    def add_documents(self, chunks: List[Document]) -> int:
        """Store LangChain Document chunks in Chroma."""
        if not chunks:
            return 0
        ids = [c.metadata["chunk_id"] for c in chunks]
        self.store.add_documents(documents=chunks, ids=ids)
        logger.info(
            "Stored %d chunks in Chroma for document_id=%s",
            len(chunks),
            chunks[0].metadata.get("document_id"),
        )
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Perform semantic vector search, optionally scoped to a single document_id."""
        total = self.count()
        if total == 0:
            return []

        where_filter = {"document_id": document_id} if document_id else None
        results = self.store.similarity_search_with_score(
            query=query,
            k=min(top_k, total),
            filter=where_filter,
        )
        return [
            {
                "text": doc.page_content,
                "metadata": doc.metadata,
                "distance": round(float(score), 4),
            }
            for doc, score in results
        ]

    def retrieve_context_for_document(self, document_id: str, top_k: Optional[int] = None) -> str:
        """Run targeted vector queries for complaint fields and return deduplicated context."""
        k = top_k or self.settings.vector_top_k
        queries = [
            "Customer Name, Email, Phone Number, Contact Information",
            "Complaint Category, Issue Description, Product or Service problem",
            "Resolution Provided, Action Taken, Escalation Required, Supporting Document, Case Status",
        ]
        seen = set()
        ordered: List[tuple[int, str]] = []

        for q in queries:
            for hit in self.search(query=q, top_k=k, document_id=document_id):
                txt = hit["text"]
                if txt not in seen:
                    seen.add(txt)
                    ordered.append((int(hit["metadata"].get("chunk_index", 0)), txt))

        ordered.sort(key=lambda x: x[0])
        return "\n\n".join(txt for _, txt in ordered)

    @staticmethod
    def build_complaint_fingerprint(
        name: str, email: str, phone_number: str, complaint: str
    ) -> str:
        """Build canonical text for duplicate detection on name, email, mobile, and complaint."""
        return (
            f"Name: {name}\n"
            f"Email: {email}\n"
            f"Mobile: {phone_number}\n"
            f"Complaint: {complaint}"
        )

    @staticmethod
    def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        """Compute cosine similarity between two equal-length vectors."""
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def add_complaint_fingerprint(
        self, document_id: str, filename: str, fingerprint_text: str
    ) -> None:
        """Store a dedicated fingerprint vector for future duplicate-complaint checks."""
        doc = Document(
            page_content=fingerprint_text,
            metadata={
                "document_id": document_id,
                "filename": filename,
                "chunk_index": -1,
                "chunk_id": f"{document_id}_fingerprint",
                "record_type": "complaint_fingerprint",
            },
        )
        self.add_documents([doc])

    def find_similar_complaints(
        self,
        fingerprint_text: str,
        exclude_document_id: str,
        threshold: Optional[float] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Find previously stored complaint fingerprints above the cosine similarity threshold."""
        min_sim = threshold if threshold is not None else self.settings.duplicate_similarity_threshold
        stored = self.store.get(
            where={
                "$and": [
                    {"record_type": "complaint_fingerprint"},
                    {"document_id": {"$ne": exclude_document_id}},
                ]
            },
            include=["documents", "metadatas", "embeddings"],
        )
        ids = stored.get("ids") or []
        if not ids:
            return []

        docs = stored.get("documents") or []
        metas = stored.get("metadatas") or []
        embs = stored.get("embeddings")
        if embs is None or len(embs) == 0:
            return []

        query_vec = self.store._embedding_function.embed_query(fingerprint_text)
        matches: List[Dict[str, Any]] = []
        for doc_text, meta, vec in zip(docs, metas, embs):
            sim = self._cosine_similarity(query_vec, list(vec))
            if sim >= min_sim:
                matches.append(
                    {
                        "document_id": meta.get("document_id"),
                        "filename": meta.get("filename"),
                        "similarity": round(float(sim), 4),
                        "text": doc_text,
                    }
                )

        matches.sort(key=lambda m: m["similarity"], reverse=True)
        return matches[:top_k]
