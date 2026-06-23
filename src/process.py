"""
数据预处理模块

将原始 CSV 购物评论数据转换为可供 BERT 模型训练的 HuggingFace Dataset 格式。

完整数据转换流程：

  步骤1: 读取原始 CSV 文件
    online_shopping_10_cats.csv（包含 review, label, cat 三列）
    ↓ load_dataset('csv', ...)
    HuggingFace Dataset（原始格式，字段为 Python 原生类型）

  步骤2: 过滤和清理
    - 过滤掉 review 为 None 的空样本
    - 删除 cat（商品类别）列，因为本任务只做情感二分类，不需要类别信息
    ↓ .filter() + .remove_columns()
    Dataset（仅含 review, label 两列）

  步骤3: 标签类型转换
    label 列从整数转为 ClassLabel 类型（num_classes=2），
    便于后续 train_test_split 做分层抽样
    ↓ .cast_column('label', ClassLabel(2))
    Dataset（label 列类型: int → ClassLabel）

  步骤4: 划分训练集和测试集
    按 80/20 比例分层划分，保证训练集和测试集中正负样本比例一致
    ↓ .train_test_split(stratify_by_column='label')
    DatasetDict { 'train': Dataset, 'test': Dataset }

  步骤5: 文本分词编码（Tokenization）
    将中文评论文本转换为 BERT 模型可接受的数字序列：
      原始文本: "写的太好了"
      ↓ tokenizer()
      {
        'input_ids':      [101, 1399, 2523, 1922, 1962, 749, 102],  # 每个字对应的词表ID
        'token_type_ids': [0, 0, 0, 0, 0, 0, 0],                    # 句子类型（单句全为0）
        'attention_mask': [1, 1, 1, 1, 1, 1, 1]                     # 注意力掩码（1=有效，0=填充）
      }
    padding=False: 暂不填充，由 DataLoader 的 collate_fn 动态填充
    truncation=True: 超过模型最大长度（512）的文本将被截断
    ↓ .map(map_func, batched=True)
    DatasetDict { 'train': Dataset, 'test': Dataset }
    （每条样本新增 input_ids, token_type_ids, attention_mask, labels 字段，
      原 review 和 label 字段被移除）

  步骤6: 保存到磁盘
    以 Arrow 格式保存，后续可直接用 load_from_disk() 加载
    ↓ .save_to_disk()
    data/processed/ 目录（Arrow 文件）
"""

from datasets import load_dataset, ClassLabel
from transformers import AutoTokenizer

from src.config import DATA_DIR


def process():
    """
    执行完整的数据预处理流程。

    输入:  data/raw/online_shopping_10_cats.csv
    输出:  data/processed/ 目录（包含 train/ 和 test/ 子目录的 Arrow 数据集）
    """
    # ── 步骤1: 读取原始 CSV 文件 ──
    # load_dataset('csv', ...) 返回 DatasetDict，其中 'train' 键包含全部数据
    # 原始 CSV 列: review（评论文本）, label（0=负面/1=正面）, cat（商品类别）
    dataset = load_dataset('csv', data_files=str(DATA_DIR / 'raw' / 'online_shopping_10_cats.csv'))['train']

    # ── 步骤2: 过滤空评论并移除无关列 ──
    # 过滤：去掉 review 字段为 None 的无效样本
    dataset = dataset.filter(lambda x: x['review'] is not None)
    # 移除 cat 列：本任务只做情感二分类，商品类别信息不参与训练
    dataset = dataset.remove_columns(['cat'])

    # ── 步骤3: 标签类型转换 ──
    # 将 label 列从 Python int 转为 HuggingFace ClassLabel(num_classes=2)
    # 转换目的：train_test_split 的 stratify_by_column 需要 ClassLabel 类型才能做分层抽样
    dataset = dataset.cast_column('label', ClassLabel(2))

    # ── 步骤4: 划分训练集/测试集 ──
    # 80% 训练，20% 测试，按 label 分层抽样保证正负样本比例一致
    # 转换: Dataset → DatasetDict { 'train': Dataset(80%), 'test': Dataset(20%) }
    dataset_dict = dataset.train_test_split(test_size=0.2, stratify_by_column='label')

    # ── 步骤5: 文本分词编码 ──
    # 使用谷歌中文 BERT 分词器，将中文文本转为模型可接受的数字序列
    tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')

    def map_func(batch):
        """
        批量分词函数。

        输入 batch: { 'review': [str, ...], 'label': [int, ...] }
        输出: { 'input_ids': [[int, ...], ...], 'token_type_ids': [[int, ...], ...],
                 'attention_mask': [[int, ...], ...], 'labels': [int, ...] }

        数据转换说明:
          - review (中文文本) → tokenizer() → input_ids + token_type_ids + attention_mask
          - label (int) → 直接复制为 labels（保持原值不变）
          - padding=False: 暂不填充到固定长度，留给 DataLoader 的 collate_fn 动态处理
          - truncation=True: 超过 512 token 的文本自动截断
        """
        inputs = tokenizer(batch['review'], padding=False, truncation=True)
        inputs['labels'] = batch['label']
        return inputs

    # batched=True: 批量处理，比逐条处理效率更高
    # remove_columns: 编码后删除原始文本列，只保留模型需要的数字字段
    dataset_dict = dataset_dict.map(map_func, batched=True, remove_columns=['review', 'label'])

    # ── 步骤6: 保存处理后的数据集 ──
    # 以 Arrow 格式保存到 data/processed/，后续训练和评估可直接加载
    dataset_dict.save_to_disk(str(DATA_DIR / 'processed'))


if __name__ == '__main__':
    process()
