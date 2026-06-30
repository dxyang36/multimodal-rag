# 嵌入模型选型

## 什么是嵌入模型

嵌入模型（Embedding Model）将文本、图像等非结构化数据映射为固定维度的稠密向量，使得语义相似的输入在向量空间中距离更近。在 RAG 系统中，嵌入模型决定了检索质量的上限。

## 常用文本嵌入模型

### all-MiniLM-L6-v2

- 维度：384
- 大小：约 5MB
- 特点：速度快，CPU 可用，英文为主
- 适合：原型验证、小规模知识库

### BGE 系列（BAAI）

- BGE-small-zh：中文优化，384 维
- BGE-large-zh：中文优化，1024 维
- 特点：中文评测第一梯队，有专门的中文训练数据

### text2vec 系列

- shibing624/text2vec-base-chinese：中文专用，768 维
- 基于 CoSENT 损失训练，中文语义相似度表现优异

### M3E 系列

- moka-ai/m3e-base：中文专用，768 维
- 在中文社区广泛使用，与 LangChain 等框架集成良好

## 选型考量

| 维度 | 小模型 (MiniLM) | 大模型 (BGE-large) |
|------|----------------|-------------------|
| 速度 | 极快 | 较慢 |
| 内存 | ~20MB | ~1.3GB |
| 精度 | 良好 | 优秀 |
| 中文 | 兼容但不专精 | 专门优化 |

## 多模态嵌入

对于图文混合检索，需要使用多模态嵌入模型：

- **CLIP**：OpenAI，图像和文本使用独立编码器但共享嵌入空间
- **SigLIP**：Google，改进的 CLIP，使用 sigmoid 损失
- **Chinese-CLIP**：中文 CLIP，专门针对中文图文数据训练

## 推荐策略

- 快速原型：all-MiniLM-L6-v2
- 中文生产：BGE-large-zh 或 text2vec-base-chinese
- 多模态：openai/clip-vit-base-patch32
