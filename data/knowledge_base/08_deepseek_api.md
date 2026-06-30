# DeepSeek API 使用指南

## 简介

DeepSeek 提供了与 OpenAI API 完全兼容的接口，可以直接使用 `openai` Python SDK 调用。DeepSeek 的模型在中文理解和生成方面表现出色，且 API 定价远低于 OpenAI。

## 模型选择

- **deepseek-chat**：通用对话模型，适合问答、总结、翻译等任务
- **deepseek-reasoner**：推理增强模型，适合需要逻辑推理的复杂任务

对于 RAG 问答场景，推荐使用 `deepseek-chat`。

## 调用方式

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-xxxxxxxx",
    base_url="https://api.deepseek.com",
)

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "user", "content": "你好，请介绍一下Transformer架构。"}
    ],
    temperature=0.3,
    max_tokens=600,
)
```

## 关键参数

- **temperature**：控制输出的随机性。RAG 场景建议 0.1-0.3（更确定性）
- **max_tokens**：生成的最大 token 数，与费用直接相关
- **top_p**：核采样阈值，通常与 temperature 二选一调整

## Prompt 设计技巧

在 RAG 场景下，prompt 应遵循以下原则：

1. **明确角色**：告诉模型它是知识助手，需基于提供的资料回答
2. **指定行为边界**：资料中找不到答案时应直接说明，而非编造
3. **要求引用**：让模型标注答案的来源编号
4. **提供优质上下文**：检索到的文本块应清晰标注来源

## 费用估算

DeepSeek 的定价非常低廉，大约每百万 token 仅需人民币 1-2 元。以每次问答 1000 token 计算，10 万次问答仅需约 100 元人民币。

## 注意事项

- API Key 不要硬编码在代码中，使用环境变量管理
- 建议在 `.env` 文件中存储并加入 `.gitignore`
- 调用可能偶发超时或限流，生产环境应加入重试逻辑
