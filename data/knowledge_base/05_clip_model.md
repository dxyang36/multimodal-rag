# CLIP 多模态模型

## 对比语言-图像预训练

CLIP（Contrastive Language-Image Pre-training）是 OpenAI 提出的多模态模型，它通过对比学习同时训练图像编码器和文本编码器，使匹配的图文对在共享嵌入空间中靠近，不匹配的远离。

## 模型架构

### 图像编码器（Vision Encoder）

CLIP 的图像编码器有两种选择：
- **ViT 架构**：与标准 ViT 结构完全一致——patch embedding、positional encoding、多层 Transformer Encoder、LayerNorm，最后将 CLS token 输出通过线性投影映射到 512 维共享空间。
- **ResNet 架构**：修改的 ResNet，将最后的池化输出通过线性投影映射到 512 维。

### 文本编码器（Text Encoder）

使用标准的 Transformer 文本模型，将文本 token 序列编码后，取最后一个位置的输出通过线性投影映射到 512 维。

### 对比学习目标

给定一个批次内的 N 对（图像，文本），计算所有 N×N 个可能的图文对之间的余弦相似度。训练目标是最大化正确的 N 对对角线的相似度，同时最小化其他 N² - N 个不匹配对的相似度。

## Zero-shot 能力

CLIP 最具价值的特性是 zero-shot 分类：将类别名称作为文本输入，与待分类图像比较相似度，无需针对特定任务微调即可完成分类。

## CLIP 与手写 ViT 的关联

CLIP 的图像分支就是标准 ViT。如果你已经理解 ViT 的 patch embedding、多头注意力、LayerNorm 结构，那么 CLIP 的图像编码部分对你来说是完全透明的。唯一的区别在于训练目标：ViT 用交叉熵做分类，CLIP 用对比损失做图文对齐。
