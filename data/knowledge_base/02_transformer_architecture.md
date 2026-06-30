# Transformer 架构详解

## 自注意力机制

Transformer 的核心是自注意力机制（Self-Attention）。对于输入序列中的每个位置，模型计算它与其他所有位置的相关性，从而动态地聚合全局信息。

### Scaled Dot-Product Attention

给定输入 X，首先通过三个线性变换得到查询（Query）、键（Key）、值（Value）矩阵：

```
Q = X · W_Q
K = X · W_K
V = X · W_V
```

然后计算注意力分数：

```
Attention(Q, K, V) = softmax(Q · K^T / sqrt(d_k)) · V
```

除以 `sqrt(d_k)` 是为了防止点积过大导致 softmax 梯度消失。

### 多头注意力

为了捕捉不同类型的依赖关系，多头注意力将 Q、K、V 投影到多个子空间，在各子空间内分别计算注意力，最后拼接所有头的结果：

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O
head_i = Attention(Q · W_Q_i, K · W_K_i, V · W_V_i)
```

## 编码器架构

每个 Transformer 编码器层采用 Pre-LN（LayerNorm 在子层之前）结构：

1. **Self-Attention 子层**：x → LayerNorm(x) → MultiHeadAttention → 残差连接（+x）
2. **FFN 子层**：x → LayerNorm(x) → Linear → GELU → Linear → 残差连接

前馈网络（FFN）通常使用 4 倍的隐藏维度扩展，例如 768 → 3072 → 768。

## 残差连接与 LayerNorm

残差连接保证了深层网络的梯度流动，LayerNorm 对每个样本的特征维度进行归一化，稳定训练过程。
