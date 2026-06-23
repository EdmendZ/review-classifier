"""
模型训练模块

使用预处理后的数据集对 BERT 中文情感分类模型进行微调训练。

训练流程中的数据转换：

  每个 batch 的输入:
    DataLoader 输出 → {
      'input_ids':      [batch_size, seq_len]   # token ID 序列
      'attention_mask': [batch_size, seq_len]   # 注意力掩码
      'token_type_ids': [batch_size, seq_len]   # 句子类型 ID
      'labels':         [batch_size]            # 真实标签 (0/1)
    }
    ↓ {k: v.to(device) for k, v in batch.items()}
    所有张量从 CPU 移到 GPU/CPU 设备
    ↓ model(**inputs)
    模型前向传播 → outputs.logits: [batch_size, 2]
    （logits 是两个类别的原始分数，未归一化）
    ↓ outputs.loss
    模型内部自动计算交叉熵损失（CrossEntropyLoss）:
      loss = CrossEntropyLoss(logits, labels)
      转换: logits [batch_size, 2] + labels [batch_size] → loss (标量)
    ↓ loss.backward() + optimizer.step()
    反向传播计算梯度 → 更新模型参数

  日志记录:
    每 SAVE_STEPS 步，计算这段时间内的平均 loss:
      total_loss / SAVE_STEPS → 写入 TensorBoard
    如果平均 loss 低于历史最佳，保存当前模型权重到 models/
"""

import time

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification

from src.config import LR, LOGS_DIR, EPOCHS, SAVE_STEPS, MODELS_DIR
from src.dataloader import get_dataloader

# 全局训练状态变量
current_step = 1       # 当前训练步数（跨 epoch 累计）
total_loss = 0         # 当前统计区间内的累计 loss
best_loss = float('inf')  # 历史最佳（最低）平均 loss，初始为正无穷


def train_one_epoch(model, dataloader, optimizer, device, writer):
    """
    训练一个 epoch。

    参数:
        model:      BERT 序列分类模型
        dataloader: 训练数据加载器
        optimizer:  Adam 优化器
        device:     'cuda' 或 'cpu'
        writer:     TensorBoard SummaryWriter

    数据转换流程（每个 batch）:
        batch (CPU 张量) → 移到 device → 模型前向传播 → logits + loss
        → 反向传播 → 参数更新 → 累计 loss → 定期记录/保存
    """
    model.to(device)
    model.train()

    global current_step, total_loss, best_loss

    for batch in tqdm(dataloader, desc='Training'):
        # ── 数据转移：将 batch 中所有张量从 CPU 移到 GPU/CPU ──
        inputs = {k: v.to(device) for k, v in batch.items()}

        # ── 前向传播 ──
        # model(**inputs) 内部流程:
        #   input_ids → Embedding → Transformer Encoder (12层) → Pooler → Classifier
        # 返回 outputs.logits: [batch_size, 2]（两个类别的原始分数）
        # 返回 outputs.loss: 标量（CrossEntropyLoss(logits, labels)）
        outputs = model(**inputs)
        loss = outputs.loss

        # ── 反向传播与参数更新 ──
        loss.backward()       # 计算梯度
        optimizer.step()      # 更新参数
        optimizer.zero_grad() # 清空梯度，防止累积

        # ── 累计 loss ──
        # loss.item(): 将标量 Tensor 转为 Python float
        total_loss += loss.item()

        # ── 定期记录和保存 ──
        if current_step % SAVE_STEPS == 0:
            # 计算 SAVE_STEPS 步内的平均 loss
            # 转换: 累计的 total_loss (float) → 平均 loss (float)
            writer.add_scalar('loss', total_loss / SAVE_STEPS, current_step)

            # 如果当前平均 loss 优于历史最佳，保存模型
            if total_loss < best_loss:
                model.save_pretrained(MODELS_DIR)
                best_loss = total_loss

            total_loss = 0  # 重置累计 loss

        current_step += 1


def train():
    """
    执行完整的训练流程。

    流程:
        1. 检测并选择设备（GPU 优先）
        2. 加载预训练 BERT 中文模型（含分类头）
        3. 加载训练数据 DataLoader
        4. 创建 Adam 优化器
        5. 创建 TensorBoard 日志记录器
        6. 循环训练多个 epoch
    """
    # ── 设备选择 ──
    # 有 NVIDIA GPU 则用 cuda，否则用 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 模型加载 ──
    # AutoModelForSequenceClassification 自动在 BERT 基础上添加分类头:
    #   BERT Encoder → Dropout → Linear(768, 2)
    # 输出 2 个 logits，对应负面/正面两个类别
    model = AutoModelForSequenceClassification.from_pretrained('google-bert/bert-base-chinese')

    # ── 数据加载 ──
    dataloader = get_dataloader()

    # ── 优化器 ──
    # Adam 优化器，学习率来自 config.LR (1e-5)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # ── TensorBoard 日志 ──
    # 日志目录以当前时间命名，如 logs/2026-06-23_11-42-41/
    writer = SummaryWriter(log_dir=str(LOGS_DIR / time.strftime('%Y-%m-%d_%H-%M-%S')))

    # ── 训练循环 ──
    for epoch in range(1, EPOCHS + 1):
        print(f'==========Epoch {epoch}/{EPOCHS}==========')
        train_one_epoch(model, dataloader, optimizer, device, writer)


if __name__ == '__main__':
    train()
