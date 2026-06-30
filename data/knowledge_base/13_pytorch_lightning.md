# PyTorch Lightning 框架

## 简介

PyTorch Lightning 是 PyTorch 的高级封装框架，它将模型代码与工程代码（训练循环、日志、设备管理）解耦，让研究者专注于模型本身。

## 核心组件

### LightningModule

继承 `LightningModule`，将模型、优化器、训练/验证/测试步骤整合在一起：

- `__init__()` — 定义模型层
- `forward()` — 前向传播
- `training_step()` — 单个训练步骤
- `validation_step()` — 单个验证步骤
- `configure_optimizers()` — 定义优化器和学习率调度器

### Trainer

Trainer 接管所有工程细节：

```python
trainer = Trainer(
    max_epochs=50,
    accelerator="gpu",
    devices=1,
    precision="16-mixed",  # 混合精度训练
    callbacks=[EarlyStopping(monitor="val_loss")],
    logger=WandbLogger(),
)
trainer.fit(model, train_loader, val_loader)
```

## Callback 机制

Callback 可以在训练的关键节点插入自定义逻辑：
- `EarlyStopping` — 验证指标不再提升时提前停止
- `ModelCheckpoint` — 自动保存最佳模型
- `LearningRateMonitor` — 记录学习率变化

## 与纯 PyTorch 对比

纯 PyTorch 需要手写训练循环、设备管理、梯度清零、日志记录等代码。Lightning 通过约定优于配置的方式自动处理这些，同时保留了完全的灵活性。

## 适用场景

适合需要快速实验迭代的项目，尤其是需要多种 logger、checkpoint、早停等功能的训练任务。对于只需要简单推理或 demo 的项目，纯 PyTorch 更轻量。
