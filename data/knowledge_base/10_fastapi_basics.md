# FastAPI 服务开发

## 简介

FastAPI 是一个现代 Python Web 框架，基于 ASGI 标准，天然支持异步处理。它的主要优势包括自动生成 OpenAPI 文档、请求/响应模型验证、极高性能。

## 基本路由

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Multimodal RAG API")

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    total_time_ms: float

@app.get("/api/health")
async def health():
    return {"status": "ok", "index_size": 42}

@app.post("/api/query")
async def query(req: QueryRequest):
    # 调用 RAG pipeline
    result = pipeline.query(req.query, req.top_k)
    return result
```

## Pydantic 模型

FastAPI 使用 Pydantic 进行数据验证。通过定义请求和响应的 Pydantic 模型，可以自动完成类型检查、数据转换和 API 文档生成。

## 异步支持

FastAPI 的端点可以用 `async def` 定义为异步函数。对于 I/O 密集型操作（如调用外部 API、读取文件），异步能大幅提升并发能力。但要注意：CPU 密集型操作（如模型推理）需要在线程池中执行以避免阻塞事件循环。

## 自动文档

启动服务后访问 `/docs` 即可获得 Swagger UI 交互式 API 文档，访问 `/redoc` 获得 ReDoc 风格文档。

## 启动命令

```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
```

`--reload` 参数启用热重载，开发时使用，生产环境应去掉。
