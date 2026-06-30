"""End-to-end RAG pipeline: encode → retrieve → generate."""

import time

from .embedder import Embedder
from .retriever import Retriever
from .generator import Generator
from .config import TOP_K


class RAGPipeline:
    def __init__(self, embedder: Embedder, retriever: Retriever, generator: Generator):
        self.embedder = embedder
        self.retriever = retriever
        self.generator = generator

    def query(self, question: str, top_k: int = TOP_K) -> dict:
        """Full RAG query with timing breakdown."""
        t_start = time.perf_counter()

        q_emb = self.embedder.encode_query(question)
        t_enc = time.perf_counter()
        encode_ms = (t_enc - t_start) * 1000

        chunks = self.retriever.retrieve(q_emb, top_k=top_k)
        t_ret = time.perf_counter()
        retrieval_ms = (t_ret - t_enc) * 1000

        gen_result = self.generator.generate(question, chunks)
        t_gen = time.perf_counter()

        return {
            "question": question,
            "answer": gen_result["answer"],
            "sources": gen_result["sources"],
            "retrieved_chunks": [
                {
                    "text": c["text"][:200] + "..." if len(c["text"]) > 200 else c["text"],
                    "score": c["score"],
                    "source": c["source_file"],
                }
                for c in chunks
            ],
            "encode_time_ms": round(encode_ms, 1),
            "retrieval_time_ms": round(retrieval_ms, 1),
            "generation_time_ms": gen_result["generation_time_ms"],
            "total_time_ms": round((t_gen - t_start) * 1000, 1),
        }
