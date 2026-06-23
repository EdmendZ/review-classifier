"""
模型推理（预测）模块

使用训练好的模型对新输入的评论文本进行情感分类。

推理流程中的数据转换：

  输入: 中文文本字符串（或字符串列表）
    例: "写的太好了"
    ↓ tokenizer(text, padding=True, truncation=True, return_tensors='pt')
    {
      'input_ids':      [1, seq_len]    # token ID 序列
      'token_type_ids': [1, seq_len]    # 句子类型 ID
      'attention_mask': [1, seq_len]    # 注意力掩码
    }
    ↓ {k: v.to(device)}
    张量移到 GPU/CPU
    ↓ model(**inputs) → outputs.logits
    logits: [batch_size, 2]
      例: [[-1.2, 2.8]]  ← 类别0分数-1.2，类别1分数2.8
    ↓ torch.softmax(logits, dim=-1)
    将原始 logits 转为概率分布（所有类别概率之和=1）:
      softmax([-1.2, 2.8]) = [0.018, 0.982]
      转换: 原始分数 → 概率（0~1之间）
    ↓ torch.max(scores, dim=-1)
    取最大概率及其索引:
      indices: [1]      ← 预测类别: 1（正面）
      values:  [0.982]  ← 置信度: 98.2%
    ↓ .tolist() + zip()
    [(label_index, confidence), ...]
      例: [(1, 0.982)]  ← 类别1（正面），置信度 98.2%

  输出: (label_index, confidence) 或 [(label_index, confidence), ...]
    - 单条输入 → 返回单个元组
    - 多条输入 → 返回元组列表
"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import MODELS_DIR


def predict(text: str | list[str], model, tokenizer, device):
    """
    对输入文本进行情感分类预测。

    参数:
        text:      单个中文字符串或字符串列表
        model:     已训练的 BERT 序列分类模型
        tokenizer: BERT 中文分词器
        device:    'cuda' 或 'cpu'

    返回:
        单条输入:  (label_index: int, confidence: float)
                    label_index: 0=负面, 1=正面
                    confidence:  预测置信度（0~1 之间的概率值）

        多条输入:  [(label_index: int, confidence: float), ...]

    数据转换流程:
        文本 → tokenizer 编码 → 模型推理 → logits → softmax 概率
        → max 取最可能类别 → (类别索引, 置信度)
    """
    # ── 统一为列表处理 ──
    # 如果输入是单个字符串，先包装为列表，最后再解包返回
    is_str = isinstance(text, str)
    if is_str:
        text = [text]

    # ── 文本编码 ──
    # tokenizer 将中文文本转为模型输入格式:
    #   - padding=True: 将同一 batch 内的文本填充到等长
    #   - truncation=True: 超过 512 token 的文本截断
    #   - return_tensors='pt': 返回 PyTorch 张量
    # 转换: ["写的太好了"] → {input_ids: [[101, 1399, ...]], attention_mask: [[1, 1, ...]], ...}
    inputs = tokenizer(text, padding=True, truncation=True, return_tensors='pt')
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # ── 模型推理 ──
    model.to(device)
    model.eval()
    with torch.no_grad():  # 关闭梯度计算
        outputs = model(**inputs)

    # ── logits → 概率 → 预测结果 ──
    # logits: [batch_size, 2]，两个类别的原始分数（可为任意实数）
    # 例: [[-1.2, 2.8], [3.5, -0.7]]
    logits = outputs.logits

    # softmax 将 logits 转为概率分布:
    #   softmax([-1.2, 2.8]) = [e^(-1.2)/(e^(-1.2)+e^(2.8)), e^(2.8)/(e^(-1.2)+e^(2.8))]
    #                         ≈ [0.018, 0.982]
    # 转换: 任意实数 logits → 0~1 之间的概率值（各类别概率之和=1）
    scores = torch.softmax(logits, dim=-1)

    # max(dim=-1) 沿类别维度取最大值:
    #   result.indices: [batch_size] — 最大概率对应的类别索引
    #   result.values:  [batch_size] — 最大概率值（即置信度）
    # 例: scores=[[0.018, 0.982], [0.971, 0.029]]
    #     → indices=[1, 0], values=[0.982, 0.971]
    result = torch.max(scores, dim=-1)

    # ── 组装返回结果 ──
    # zip 将类别索引和置信度配对: [(1, 0.982), (0, 0.971)]
    result_list = [(index, value) for index, value in zip(result.indices.tolist(), result.values.tolist())]

    # 单条输入 → 返回单个元组；多条输入 → 返回列表
    if is_str:
        return result_list[0]
    else:
        return result_list


if __name__ == '__main__':
    # 测试用例：正面、负面、讽刺（实际为负面）
    text = ['写的太好了', '什么玩意儿', '这本书写的不错，下次别写了']

    # 加载已训练的模型和分词器
    model = AutoModelForSequenceClassification.from_pretrained(str(MODELS_DIR))
    tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 预测并打印结果
    # 输出格式: [(label, confidence), ...]
    #   label: 0=负面, 1=正面
    print(predict(text, model, tokenizer, device))
