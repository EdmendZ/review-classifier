"""
模型评估模块

在测试集上评估训练好的模型，计算准确率（Accuracy）和 F1 分数。

评估流程中的数据转换：

  每个 batch:
    DataLoader 输出 → {
      'input_ids':      [batch_size, seq_len]
      'attention_mask': [batch_size, seq_len]
      'token_type_ids': [batch_size, seq_len]
      'labels':         [batch_size]          # 真实标签 (0 或 1)
    }
    ↓ {k: v.to(device)}
    张量移到 GPU/CPU
    ↓ inputs.pop('labels')
    从 inputs 中取出 labels，此时 inputs 只剩模型需要的三个字段
    labels: [batch_size] 的 Tensor，每个元素是 0 或 1
    ↓ model(**inputs) → outputs.logits
    logits: [batch_size, 2] 的 Tensor
      例: [[2.3, -1.5],   ← 第1条：类别0分数2.3 > 类别1分数-1.5 → 预测为0
           [-0.8, 3.1]]   ← 第2条：类别1分数3.1 > 类别0分数-0.8 → 预测为1
    ↓ torch.argmax(logits, dim=-1)
    取每行最大值的索引作为预测类别
    logits [batch_size, 2] → predictions [batch_size]
      例: [2.3, -1.5] → argmax → 0
          [-0.8, 3.1] → argmax → 1
    ↓ .tolist()
    Tensor → Python list，累积到 all_labels 和 all_predictions

  所有 batch 处理完毕后:
    all_labels:      [n_samples]  如 [0, 1, 1, 0, ...]
    all_predictions: [n_samples]  如 [0, 1, 0, 0, ...]
    ↓ accuracy_score() / f1_score()
    {'acc': 0.923, 'f1': 0.915}
"""

import torch
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import MODELS_DIR
from src.dataloader import get_dataloader


def evaluate(model, dataloader, device):
    """
    在给定数据集上评估模型性能。

    参数:
        model:      已训练的 BERT 序列分类模型
        dataloader: 测试数据 DataLoader
        device:     'cuda' 或 'cpu'

    返回:
        dict: {'acc': float, 'f1': float}
              acc: 准确率 = 预测正确的样本数 / 总样本数
              f1:  F1 分数 = 精确率和召回率的调和平均

    数据转换流程:
        batch → 移设备 → 分离 labels → 模型推理 → logits → argmax → 预测标签
        → 收集所有标签和预测 → 计算 acc/f1
    """
    model.to(device)
    model.eval()  # 切换到评估模式（关闭 Dropout 等）

    all_labels = []       # 累积所有真实标签
    all_predictions = []  # 累积所有预测标签

    with torch.no_grad():  # 关闭梯度计算，节省显存和计算
        for batch in tqdm(dataloader, desc='Evaluating'):
            # ── 数据转移 ──
            inputs = {k: v.to(device) for k, v in batch.items()}

            # ── 分离标签 ──
            # labels: [batch_size] 的 Tensor，值为 0（负面）或 1（正面）
            # pop 会从 inputs 中移除 'labels' 键，避免传入模型
            labels = inputs.pop('labels')

            # ── 模型推理 ──
            # outputs.logits: [batch_size, 2]
            # 每行两个值分别是类别 0 和类别 1 的原始分数（未归一化）
            result = model(**inputs)
            logits = result.logits

            # ── logits → 预测标签 ──
            # argmax(dim=-1): 沿最后一个维度（类别维度）取最大值的索引
            # 转换: [batch_size, 2] → [batch_size]
            # 例: [[2.3, -1.5], [-0.8, 3.1]] → [0, 1]
            result = torch.argmax(logits, dim=-1)

            # ── 累积结果 ──
            # .tolist(): 将 GPU/CPU Tensor 转为 Python list
            all_labels.extend(labels.tolist())
            all_predictions.extend(result.tolist())

    # ── 计算指标 ──
    # accuracy_score: 直接比较两个列表，计算正确预测的比例
    # f1_score: 二分类 F1，默认使用 positive label=1
    acc = accuracy_score(all_labels, all_predictions)
    f1 = f1_score(all_labels, all_predictions)

    return {'acc': acc, 'f1': f1}


if __name__ == '__main__':
    # 加载已训练的模型和分词器
    model = AutoModelForSequenceClassification.from_pretrained(str(MODELS_DIR))
    tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')

    # 设备选择
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载测试集 DataLoader
    dataloader = get_dataloader(train=False)

    # 评估并打印结果
    print(evaluate(model, dataloader, device))
