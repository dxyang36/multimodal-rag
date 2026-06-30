# Vision Transformer (ViT) 概述

## 背景

Vision Transformer (ViT) 是 Google 在 2020 年提出的将 Transformer 架构直接应用于图像分类的模型。在此之前，卷积神经网络（CNN）一直是计算机视觉领域的主导架构。ViT 的核心理念是：将图像视为一系列 patch（图像块），用与处理文本完全相同的方式处理图像。

## 核心结构

ViT 的处理流程分为以下步骤：

1. **Patch Embedding**：将输入图像（如 224×224×3）分割成固定大小的 patch（如 16×16），每个 patch 展平后通过一个可学习的线性投影映射到固定维度（如 768 维）。

2. **CLS Token + Position Embedding**：在 patch 序列前添加一个可学习的 `[CLS]` token，并为所有 token 加上位置编码（positional encoding）。CLS token 最终用于分类，其经过编码器后的输出代表整张图像的全局表示。

3. **Transformer Encoder**：由多层 Transformer 编码器堆叠而成。每层包含：
   - Pre-LayerNorm → Multi-Head Self-Attention → 残差连接
   - Pre-LayerNorm → MLP（两层全连接 + GELU 激活）→ 残差连接

4. **Classifier Head**：取 CLS token 的输出，经过 Tanh 激活后送入线性分类层，输出各类别的 logits。

## 与 CNN 的对比

CNN 通过卷积核的局部感受野和层级结构天然具有局部性和平移等变性。ViT 则通过自注意力机制全局建模，每个 patch 可以直接关注到任意其他 patch，因此能捕捉长距离依赖关系。

缺点：ViT 缺少 CNN 内置的归纳偏置（局部性、平移等变性），因此需要更大规模的数据集（如 ImageNet-21K 或 JFT-300M）进行预训练才能达到 CNN 同等的性能。

## 关键参数

- Patch Size：常见 16×16 或 32×32
- Hidden Dim：通常 768（ViT-Base）或 1024（ViT-Large）
- Encoder 层数：12（Base）或 24（Large）
- Attention Heads：12（Base）或 16（Large）
