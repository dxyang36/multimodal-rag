"""LLM answer generator using the DeepSeek Chat API."""

import time

from openai import OpenAI


class Generator:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def build_prompt(self, query: str, chunks: list[dict]) -> str:
        """Construct a prompt with numbered reference chunks and citation instructions."""
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("source_file", "unknown")
            context_parts.append(f"[{i}] (来源: {source})\n{chunk['text']}")

        context = "\n\n---\n\n".join(context_parts)

        return f"""你是一个知识助手。请仅根据下面的参考资料回答用户问题。
如果资料中找不到答案，请明确回答“当前知识库中未找到相关信息”。

参考资料：
{context}

用户问题：{query}

请给出简洁、准确的回答，并在答案中使用 [1][3] 这样的编号标注引用来源。"""

    def generate(self, query: str, chunks: list[dict]) -> dict:
        """Generate an answer from retrieved chunks."""
        if not chunks:
            return {
                "answer": "当前知识库中未找到相关信息。",
                "sources": [],
                "generation_time_ms": 0,
            }

        prompt = self.build_prompt(query, chunks)
        t0 = time.perf_counter()

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=600,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000

        sources = list(
            dict.fromkeys(
                (c["source_file"], c.get("heading_path", ""), round(c.get("score", 0), 4))
                for c in chunks
            )
        )
        sources = [{"file": s[0], "heading": s[1], "score": s[2]} for s in sources]

        return {
            "answer": response.choices[0].message.content.strip(),
            "sources": sources,
            "generation_time_ms": round(elapsed_ms, 1),
        }
