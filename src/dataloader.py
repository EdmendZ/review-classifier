"""
数据加载模块

负责从磁盘加载已预处理的数据集，并封装为 PyTorch DataLoader，
供训练和评估使用。

数据转换流程：
  1. 从磁盘加载 Arrow 格式的 HuggingFace Dataset
     ↓ load_from_disk()
  2. 将数据集格式设为 PyTorch 张量（'torch'），
     此时每条样本的 input_ids / attention_mask / labels 自动转为 torch.Tensor
     ↓ set_format(type='torch')
  3. 通过 DataCollatorWithPadding 动态填充：
     每个 batch 内的样本会被填充到该 batch 的最大长度，
     而非整个数据集的固定长度，减少无效计算
     ↓ DataLoader + collate_fn
  4. 输出：一个可迭代的 DataLoader，每个 batch 是一个 dict：
     {
       'input_ids':      torch.Tensor  shape: [batch_size, max_seq_len_in_batch]
       'attention_mask': torch.Tensor  shape: [batch_size, max_seq_len_in_batch]
       'token_type_ids': torch.Tensor  shape: [batch_size, max_seq_len_in_batch]
       'labels':         torch.Tensor  shape: [batch_size]
     }
"""

from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding, AutoTokenizer

from src.config import DATA_DIR, BATCH_SIZE


def get_dataset(data_path):
    """
    从磁盘加载已预处理的数据集。

    参数:
        data_path: 数据集路径（如 data/processed/train）

    返回:
        HuggingFace Dataset 对象，格式已设为 'torch'（字段自动转为张量）

    数据转换:
        Arrow 文件 → HuggingFace Dataset（字段为 torch.Tensor）
    """
    dataset = load_from_disk(data_path)
    dataset.set_format(type='torch')
    return dataset


# 全局 tokenizer：使用谷歌中文 BERT 的分词器，将中文文本切分为字级别的 token
# 例如："写得太好了" → [CLS] 写 得 太 好 了 [SEP] → [101, 1399, 2523, 1922, 1962, 749, 102]
tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')

# 动态填充器：将同一 batch 内的样本填充到该 batch 的最长长度
# padding=True: 自动填充到 batch 内最长序列
# return_tensors='pt': 返回 PyTorch 张量
collate_fn = DataCollatorWithPadding(tokenizer, padding=True, return_tensors='pt')


def get_dataloader(train: bool = True):
    """
    获取训练或测试数据的 DataLoader。

    参数:
        train: True 返回训练集 DataLoader，False 返回测试集 DataLoader

    返回:
        torch.utils.data.DataLoader 对象

    数据转换:
        磁盘 Arrow 文件 → Dataset (torch 格式) → DataLoader（动态填充 batch）
    """
    data_path = DATA_DIR / "processed" / ("train" if train else "test")
    dataset = get_dataset(data_path)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)


if __name__ == '__main__':
    # 测试：打印第一个 batch 中各字段的 shape
    train_dataloader = get_dataloader()
    for batch in train_dataloader:
        for k, v in batch.items():
            print(k, v.shape)
        break
