# FAISS 向量检索库

## 简介

FAISS（Facebook AI Similarity Search）是 Meta 开源的向量相似度检索库，专门针对大规模向量搜索场景进行了高度优化。它支持在数十亿级别的向量中进行毫秒级的近似最近邻搜索。

## 核心概念

### 索引类型

- **IndexFlatIP / IndexFlatL2**：精确暴力搜索。对于 N 个 d 维向量，每次查询遍历所有向量计算内积或 L2 距离。适用于数据量小（<10 万）的场景，不损失精度。

- **IndexIVFFlat**：倒排文件索引。先用 K-means 聚类将向量空间划分为多个区域，查询时只搜索最近的几个簇，大幅减少计算量。需要训练阶段。

- **IndexIVFPQ**：在 IVF 基础上加入乘积量化（Product Quantization），将向量压缩存储，进一步降低内存和计算开销。

### 相似度度量

- **内积（IP）**：对于已 L2 归一化的向量，内积等价于余弦相似度
- **L2 距离**：欧几里得距离，越小越相似
- **余弦相似度**：通过归一化 + 内积实现

## 使用模式

### 构建索引

```python
import faiss
import numpy as np

dim = 384  # 向量维度
index = faiss.IndexFlatIP(dim)  # 内积相似度
vectors = np.random.randn(1000, dim).astype(np.float32)
index.add(vectors)  # 添加向量
```

### 检索

```python
query = np.random.randn(1, dim).astype(np.float32)
scores, indices = index.search(query, k=5)  # top-5
```

### 持久化

```python
faiss.write_index(index, "index.faiss")
index = faiss.read_index("index.faiss")
```

## 选型建议

- 数据量 < 10 万 → IndexFlatIP（无精度损失）
- 数据量 10 万 - 1000 万 → IndexIVFFlat
- 数据量 > 1000 万 → IndexIVFPQ
