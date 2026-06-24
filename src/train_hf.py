"""
Hugging Face Transformers 模型训练脚本

使用 BERT-base-chinese 模型进行文本分类任务的训练。
支持早停机制、混合精度训练、TensorBoard 日志记录等功能。

数据流：
    原始文本 → Tokenizer → input_ids [batch, seq_len] → BERT → logits [batch, num_labels] → 预测类别
"""

from datasets import load_from_disk
from sklearn.metrics import accuracy_score
from transformers import TrainingArguments, Trainer, AutoModelForSequenceClassification, AutoTokenizer, EvalPrediction, \
    EarlyStoppingCallback

from src.config import CHECKPOINTS_DIR, DATA_DIR

# ==================== 训练参数配置 ====================
# TrainingArguments: Hugging Face 训练器配置类
# 参数说明：
#   - output_dir: 模型检查点保存目录
#   - per_device_train_batch_size: 每个设备（GPU/CPU）的训练批次大小
#   - num_train_epochs: 训练总轮数（1轮会遍历整个训练集一次）
#   - learning_rate: 优化器学习率，控制梯度更新步长
#   - warmup_ratio: 预热比例，前10%的步数学习率从0线性增长到设定值
#   - gradient_accumulation_steps: 梯度累积步数，有效批次大小 = batch_size * gradient_accumulation_steps
#                                  (实际批次=4*2=8，适合显存较小的GPU)
#   - bf16: 是否使用 BFloat16 混合精度训练（加速训练，减少显存占用）
#   - bf16_full_eval: 评估时是否使用 BFloat16
#   - report_to: 日志报告工具，"tensorboard" 表示使用 TensorBoard 可视化
#   - logging_strategy: 日志记录策略，'steps' 表示按步数记录
#   - logging_steps: 每隔多少步记录一次训练日志
#   - eval_strategy: 评估策略，'steps' 表示按步数评估
#   - eval_steps: 每隔多少步在验证集上评估一次
#   - per_device_eval_batch_size: 评估时的批次大小（通常可以比训练批次大）
#   - save_strategy: 模型保存策略，'steps' 表示按步数保存
#   - save_steps: 每隔多少步保存一次模型检查点
#   - save_total_limit: 最多保留的检查点数量，超出后删除最旧的
#   - load_best_model_at_end: 训练结束后是否加载最佳模型
#   - metric_for_best_model: 用于判断最佳模型的指标名称
#   - greater_is_better: 指标是否越大越好（accuracy 越大越好）
args = TrainingArguments(
    output_dir=str(CHECKPOINTS_DIR),
    per_device_train_batch_size=4,
    num_train_epochs=1,
    learning_rate=1e-5,
    warmup_ratio=0.1,
    gradient_accumulation_steps=2,
    bf16=True,
    bf16_full_eval=True,
    report_to="tensorboard",
    logging_strategy='steps',
    logging_steps=100,
    eval_strategy='steps',
    eval_steps=100,
    per_device_eval_batch_size=8,
    save_strategy='steps',
    save_steps=100,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model='eval_accuracy',
    greater_is_better=True
)

# ==================== 模型和数据加载 ====================
# AutoModelForSequenceClassification: 自动加载预训练模型用于序列分类任务
# 参数：
#   - pretrained_model_name_or_path: 预训练模型名称或路径
# 返回：
#   - model: BERT 模型实例，输出维度为 [batch_size, num_labels]
#            默认 num_labels=2（二分类），会自动在 BERT 输出层添加分类头
model = AutoModelForSequenceClassification.from_pretrained('google-bert/bert-base-chinese')

# AutoTokenizer: 自动加载对应的分词器
# 参数：
#   - pretrained_model_name_or_path: 预训练模型对应的分词器名称
# 功能：
#   - 将原始文本转换为模型输入格式
#   - 输入: str 或 List[str]
#   - 输出: Dict[str, torch.Tensor]
#     - input_ids: [batch_size, seq_len] 词元ID序列
#     - attention_mask: [batch_size, seq_len] 注意力掩码（1表示真实token，0表示padding）
#     - token_type_ids: [batch_size, seq_len] 句子分段标识（单句任务全为0）
tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')

# load_from_disk: 从磁盘加载预处理好的数据集
# 参数：
#   - dataset_path: 数据集保存路径
# 返回：
#   - dataset_dict: DatasetDict 对象
#     - 结构: {'train': Dataset, 'test': Dataset, ...}
#     - 每个 Dataset 包含:
#       - input_ids: List[List[int]] 词元ID序列
#       - attention_mask: List[List[int]] 注意力掩码
#       - labels: List[int] 标签值
#     - 数据维度示例（单个样本）:
#       - input_ids: [seq_len] (如 [101, 2023, 2003, ..., 102])
#       - attention_mask: [seq_len] (如 [1, 1, 1, ..., 1, 0, 0])
#       - labels: scalar (如 0 或 1)
dataset_dict = load_from_disk(str(DATA_DIR / 'processed'))


# ==================== 评估指标计算 ====================
def compute_metrics(pred: EvalPrediction) -> dict[str, float]:
    """
    计算评估指标（准确率）

    参数：
        pred: EvalPrediction 对象，包含模型预测结果和真实标签
            - predictions: np.ndarray, shape [batch_size, num_labels]
                          模型输出的原始 logits（未经过 softmax）
            - label_ids: np.ndarray, shape [batch_size]
                         真实标签，每个元素是类别索引（0, 1, ...）

    处理流程：
        1. logits [batch_size, num_labels] → argmax(axis=-1) → preds [batch_size]
           将每个样本的 logits 向量转换为预测类别（取最大值索引）
        2. 使用 accuracy_score 计算预测准确率

    返回：
        dict[str, float]: 包含准确率的字典，如 {'accuracy': 0.95}
    """
    logits = pred.predictions  # shape: [batch_size, num_labels]
    labels = pred.label_ids    # shape: [batch_size]
    preds = logits.argmax(axis=-1)  # shape: [batch_size], 取每个样本 logits 最大值的索引作为预测类别
    accuracy = accuracy_score(labels, preds)  # 计算准确率: (正确预测数 / 总样本数)
    return {'accuracy': accuracy}


# ==================== 训练器初始化 ====================
# Trainer: Hugging Face 训练器，封装了训练循环
# 参数说明：
#   - model: 要训练的模型（BERT 分类模型）
#   - args: 训练参数配置
#   - train_dataset: 训练数据集
#       - 数据类型: Dataset
#       - 数据量: 如 10000 条训练样本
#       - 批次处理: Trainer 会自动将数据打包成批次
#         输入: Dataset → DataLoader → batch
#         维度: {'input_ids': [batch_size, seq_len], 'attention_mask': [batch_size, seq_len], 'labels': [batch_size]}
#   - eval_dataset: 验证数据集
#       - 数据类型: Dataset
#       - 用于训练过程中评估模型性能
#   - processing_class: 数据预处理类（tokenizer）
#       - 用于对原始文本进行编码（如果数据集未预处理）
#   - compute_metrics: 评估指标计算函数
#       - 接收 EvalPrediction，返回指标字典
#   - callbacks: 回调函数列表
#       - EarlyStoppingCallback: 早停回调，当验证指标连续 N 次未提升时停止训练
#         - early_stopping_patience=3: 容忍3次评估无提升
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset_dict['train'],
    eval_dataset=dataset_dict['test'],
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

# ==================== 开始训练 ====================
# trainer.train() 执行训练过程
# 训练流程：
#   for epoch in range(num_train_epochs):
#       for batch in train_dataloader:
#           1. 前向传播: input_ids [batch, seq_len] → model → logits [batch, num_labels]
#           2. 计算损失: logits 和 labels 计算交叉熵损失 loss (scalar)
#           3. 反向传播: loss.backward() 计算梯度
#           4. 梯度累积: 累积 gradient_accumulation_steps 步
#           5. 参数更新: optimizer.step() 更新模型参数
#           6. 每 eval_steps 步: 在验证集上评估，计算 accuracy
#           7. 每 save_steps 步: 保存模型检查点
#   训练结束后加载最佳模型（如果 load_best_model_at_end=True）
trainer.train()

# ==================== 保存最佳模型 ====================
# trainer.save_model(): 保存训练好的模型
# 参数：
#   - output_dir: 模型保存路径
# 保存内容：
#   - pytorch_model.bin: 模型权重
#   - config.json: 模型配置
#   - tokenizer.json, vocab.txt: 分词器文件
#   - training_args.bin: 训练参数
trainer.save_model(str(CHECKPOINTS_DIR / 'best'))
