# 知识蒸馏

## 原理

知识蒸馏（Knowledge Distillation）是一种模型压缩技术，用一个大型预训练模型（Teacher）的软输出训练一个小型模型（Student），使小模型在不显著损失精度的情况下获得大模型的泛化能力。

## Teacher-Student 框架

1. **训练 Teacher 模型**：在完整数据集上训练一个参数量大、精度高的模型
2. **生成软标签**：用 Teacher 对训练数据做推理，得到每个样本在各个类别上的概率分布（soft targets）
3. **训练 Student 模型**：Student 同时优化两个目标：
   - **硬标签损失**：与真实标签的交叉熵
   - **软标签损失**：与 Teacher 输出的 KL 散度

## 温度参数

温度参数 T 控制 softmax 输出的平滑程度：

```
q_i = exp(z_i / T) / sum(exp(z_j / T))
```

- T=1 时退化为标准 softmax
- T 越大，输出分布越平滑，类别间的相似关系信息越多
- 蒸馏时通常使用 T>1，推理时恢复 T=1

## 损失函数

总损失 = α × KL(student_logits/T, teacher_logits/T) + (1-α) × CrossEntropy(student_logits, labels)

其中 α 控制软标签和硬标签的权重比例（通常 0.5-0.9）。

## 在 ViT 上的应用

在 ViT 实验中，可以用更大的 ViT-Large 作为 Teacher，训练 ViT-Tiny 或 ViT-Small 作为 Student。这在小数据集上尤为有效——Student 可以借助 Teacher 的泛化能力，避免过拟合。
