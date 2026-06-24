# 从一条评论到情感判断：BERT 中文情感分类实战

> 一条"写的太好了"，模型怎么知道它是好评？本文跟踪一条评论从原始文本到最终预测的完整旅程，拆解 BERT 微调做情感分类的每一步。

---

## 这个项目在做什么

电商平台上每天产生海量商品评论，人工逐条判断正面负面不现实。这个项目做的事很简单：**把一条中文评论喂给模型，模型告诉你它是好评还是差评，顺便给出置信度**。

```
"写的太好了"      →  正面，置信度 98.2%
"什么玩意儿"      →  负面，置信度 97.4%
"下次别买了"      →  负面，置信度 91.7%
```

本质是一个**文本二分类**任务：输入一段中文，输出正面（1）或负面（0）。选择的武器是 **BERT**——先在大规模中文语料上预训练，再在标注评论上微调，让它学会"读懂"情感。

---

## 全局地图：一条评论的旅程

在深入每个阶段之前，先看一条评论从输入到输出经过哪些站点：

```mermaid
%%{init: {'flowchart': {'htmlLabels': true, 'nodeSpacing': 50, 'rankSpacing': 40}}}%%
flowchart TD
    A["原始评论"] --> B["数据预处理"]
    B --> C["数据加载"]
    C --> D["模型训练"]
    D --> E["模型评估"]
    D --> F["模型推理"]
```

后面每个章节，我们就沿着这条链路走一遍。

---

## 项目结构一览

```
review-classifier/
├── data/
│   ├── raw/online_shopping_10_cats.csv   # 62,775 条原始评论
│   └── processed/                        # 预处理后的 Arrow 数据集
│       ├── train/
│       └── test/
├── models/                               # 训练好的模型权重
├── logs/                                 # TensorBoard 日志
├── checkpoints/                          # 训练检查点
└── src/
    ├── config.py      # 全局配置
    ├── process.py     # 数据预处理
    ├── dataloader.py  # 数据加载
    ├── train.py       # 手动训练循环
    ├── train_hf.py    # HuggingFace Trainer 训练
    ├── evaluate.py    # 模型评估
    └── predict.py     # 模型推理
```

---

## 第一步：数据预处理——把文字变成模型能吃的数字

模型不认识汉字，只认识数字。预处理就是完成这个翻译。

### 整体流程

```mermaid
%%{init: {'flowchart': {'htmlLabels': true, 'nodeSpacing': 40, 'rankSpacing': 30}}}%%
flowchart TD
    A["CSV 文件"] --> B["数据清洗"]
    B --> C["标签转换"]
    C --> D["分层划分"]
    D --> E["分词编码"]
    E --> F["Arrow 存储"]
    style A min-width: 90px
    style B min-width: 90px
    style C min-width: 90px
    style D min-width: 90px
    style E min-width: 90px
    style F min-width: 90px
```

### 为什么每一步都要做

| 步骤 | 操作 | 为什么要做 |
|------|------|------------|
| 清洗 | 过滤 `review` 为 `None` 的行，移除 `cat` 列 | 空文本无法分词；`cat`（商品类别）与情感分类无关，留着会干扰模型 |
| 标签转换 | `int` → `ClassLabel(num_classes=2)` | HuggingFace 的 `train_test_split` 要求 `ClassLabel` 类型才能做**分层抽样** |
| 分层划分 | `stratify_by_column='label'` | 保证训练集和测试集中正负样本比例一致，避免"训练集全是好评、测试集全是差评" |
| 分词编码 | `tokenizer()` | BERT 只接受数字输入，必须先把中文字符转成词表中的 ID |
| 保存 Arrow | `save_to_disk()` | Arrow 是列式存储格式，加载快、占用小，预处理只做一次 |

### 分词到底发生了什么

以"写的太好了"为例，BERT 中文分词器是**字级别**的——每个汉字（加上特殊标记）各占一个 token：

```
原始文本:    写 的 太 好 了
          ↓   ↓   ↓   ↓   ↓
token:    [CLS] 写  的  太  好  了  [SEP]
          ↓     ↓   ↓   ↓   ↓   ↓   ↓
input_ids: 101  1399 2523 1922 1962 749  102
```

分词器同时输出三个张量：

| 字段 | 含义 | 示例 |
|------|------|------|
| `input_ids` | 每个 token 在词表中的编号 | `[101, 1399, 2523, 1922, 1962, 749, 102]` |
| `token_type_ids` | 句子编号（单句任务全为 0） | `[0, 0, 0, 0, 0, 0, 0]` |
| `attention_mask` | 1 = 真实 token，0 = 填充 | `[1, 1, 1, 1, 1, 1, 1]` |

> **注意**：预处理阶段 `padding=False`，暂不填充。填充交给 DataLoader 的 `DataCollatorWithPadding` **动态**完成——每个 batch 只填充到该 batch 内最长序列的长度，而不是整个数据集的最大长度。这样短评论不会被无意义地填充到 512，省计算量。

### 关键代码

```python
def process():
    # ---- 步骤1: 从 CSV 文件读取原始数据 ----
    # load_dataset 返回 DatasetDict，['train'] 取出全部数据
    dataset = load_dataset('csv', data_files=str(DATA_DIR / 'raw' / 'online_shopping_10_cats.csv'))['train']

    # ---- 步骤2: 过滤空评论 + 移除无关列 ----
    # filter: 去掉 review 为 None 的行（空文本无法分词）
    dataset = dataset.filter(lambda x: x['review'] is not None)
    # remove_columns: 删除 cat（商品类别），情感分类不需要它
    dataset = dataset.remove_columns(['cat'])

    # ---- 步骤3: 标签从 int 转为 ClassLabel 类型 ----
    # 转换目的：train_test_split 的 stratify_by_column 要求 ClassLabel 类型才能分层抽样
    dataset = dataset.cast_column('label', ClassLabel(2))

    # ---- 步骤4: 80% 训练 / 20% 测试，按 label 分层抽样 ----
    # 分层抽样保证训练集和测试集中正负样本比例一致
    dataset_dict = dataset.train_test_split(test_size=0.2, stratify_by_column='label')

    # ---- 步骤5: 用 BERT 中文分词器对文本编码 ----
    # padding=False: 先不填充，留给 DataLoader 动态填充（省计算量）
    # truncation=True: 超过 512 token 的文本自动截断
    # batched=True: 批量处理，比逐条更高效
    # remove_columns: 编码后删除原始文本列，只保留模型需要的数字字段
    tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')
    dataset_dict = dataset_dict.map(map_func, batched=True, remove_columns=['review', 'label'])

    # ---- 步骤6: 以 Arrow 格式保存到磁盘 ----
    # Arrow 是列式存储格式，加载速度快、占用空间小，预处理只做一次
    dataset_dict.save_to_disk(str(DATA_DIR / 'processed'))
```

---

## 第二步：数据加载——把磁盘上的数字装进 DataLoader

预处理后的 Arrow 数据集不能直接喂给模型，需要封装成 PyTorch DataLoader。

```mermaid
%%{init: {'flowchart': {'htmlLabels': true, 'nodeSpacing': 40, 'rankSpacing': 30}}}%%
flowchart TD
    A["Arrow 文件"] --> B["HuggingFace Dataset"]
    B --> C["Torch 张量"]
    C --> D["DataLoader"]
    style A min-width: 110px
    style B min-width: 110px
    style C min-width: 110px
    style D min-width: 110px
```

DataLoader 每次产出一个 batch，结构如下：

```python
{
    'input_ids':      Tensor [batch_size, max_seq_len_in_batch],
    'attention_mask': Tensor [batch_size, max_seq_len_in_batch],
    'token_type_ids': Tensor [batch_size, max_seq_len_in_batch],
    'labels':         Tensor [batch_size],
}
```

这里的关键设计是 **`DataCollatorWithPadding`**：它会在组装 batch 时自动把短序列填充（pad）到当前 batch 内最长序列的长度。比预处理阶段直接 pad 到固定长度更高效——评论长度差异很大，大部分只有几十个字，固定 pad 到 512 会浪费大量计算。

---

## 第三步：模型架构——BERT 如何判断情感

### 直觉：BERT 做分类的三板斧

把 BERT 想象成一个"阅读理解器"：

1. **Embedding**：把每个 token ID 翻译成一个 768 维的语义向量
2. **Encoder**：12 层自注意力机制，让每个字"看到"上下文，理解"好"在"太好了"里是正面，在"好无聊"里就不是
3. **分类头**：取 `[CLS]` token 的输出（相当于整句话的摘要），过一层线性映射，得到两个分数——一个代表"负面"，一个代表"正面"

```mermaid
%%{init: {'flowchart': {'htmlLabels': true, 'nodeSpacing': 50, 'rankSpacing': 40}}}%%
flowchart TD
    A["input_ids<br/>[batch, seq_len]"] --> B["Embedding Layer<br/>token ID -> 768d 向量"]
    B --> C["BERT Encoder x12<br/>self-attention + FFN<br/>hidden=768, heads=12"]
    C --> D["Pooler<br/>取 [CLS] 输出"]
    D --> E["Dropout + Linear<br/>768 -> 2"]
    E --> F["logits<br/>[batch, 2]"]
```

### 模型参数速查

| 参数 | 值 | 说明 |
|------|------|------|
| 基础模型 | bert-base-chinese | Google 发布的中文 BERT |
| 层数 | 12 | Transformer Encoder 层数 |
| 隐层维度 | 768 | 每层的隐藏表示维度 |
| 注意力头数 | 12 | 多头注意力的头数 |
| 词表大小 | 21,128 | 覆盖常用汉字 |
| 最大序列长度 | 512 tokens | 超出则截断 |
| 分类头 | Dropout → Linear(768, 2) | 微调时新增，预训练时没有 |

### logits 到预测：softmax 和交叉熵

模型输出的 `logits` 是原始分数，可正可负，没有概率含义。要得到"置信度"，需要经过 softmax：

$$P(y = k \mid x) = \frac{e^{z_k}}{\sum_{j=0}^{1} e^{z_j}}$$

| 符号 | 含义 |
|------|------|
| $z_k$ | 第 $k$ 个类别的 logit 值（模型原始输出） |
| $P(y = k \mid x)$ | 给定输入 $x$，预测为类别 $k$ 的概率 |
| $k \in \{0, 1\}$ | 0 = 负面，1 = 正面 |

训练时用的损失函数是交叉熵：

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \log P(y = y_i \mid x_i)$$

| 符号 | 含义 |
|------|------|
| $N$ | 一个 batch 中的样本数 |
| $y_i$ | 第 $i$ 个样本的真实标签（0 或 1） |
| $x_i$ | 第 $i$ 个样本的输入 |

直觉上：如果模型对正确类别给出高概率，$\log P$ 接近 0，损失小；如果给出低概率，$\log P$ 是个大负数，损失大。训练目标就是**让模型对正确类别的预测概率尽可能高**。

> **常见误区**：推理时 softmax 不是必须的——argmax 在 logits 上和概率上结果一样。但 softmax 提供了可解释的置信度，所以 `predict.py` 里还是做了。

---

## 第四步：训练——两种方式，怎么选

项目提供了两种训练脚本，核心区别在于**控制粒度**和**工程便利性**的权衡。

### 方式一：手动训练循环 (`train.py`)

自己写 `for batch in dataloader` 循环，每一步都显式控制：

```python
for epoch in range(EPOCHS):                     # 外层循环：每轮遍历整个训练集
    for batch in dataloader:                    # 内层循环：每次取一个 batch
        # 步骤1: 将 batch 中的所有张量从 CPU 移到 GPU（或 CPU）
        # 输入: CPU 上的 Tensor -> 输出: GPU 上的 Tensor
        inputs = {k: v.to(device) for k, v in batch.items()}

        # 步骤2: 前向传播——将数据送入模型，计算预测结果和损失
        # model(**inputs) 内部流程:
        #   input_ids -> Embedding -> Transformer Encoder x12 -> Pooler -> Linear
        # 输出: logits [batch, 2] + loss (标量)
        outputs = model(**inputs)
        loss = outputs.loss                     # 交叉熵损失，衡量预测与真实标签的差距

        # 步骤3: 反向传播——计算损失对每个参数的梯度
        loss.backward()

        # 步骤4: 参数更新——用梯度下降法调整模型参数
        optimizer.step()

        # 步骤5: 清空梯度——防止上一步的梯度累积
        optimizer.zero_grad()

        # 步骤6: 每 SAVE_STEPS(400) 步，记录 loss 到 TensorBoard
        # 若平均 loss 低于历史最佳，保存模型权重到 models/
```

特点：代码透明，调试方便，但缺少混合精度、早停等现代训练技巧。

### 方式二：HuggingFace Trainer (`train_hf.py`)

用 Transformers 库封装好的 Trainer，一行 `trainer.train()` 启动，内置大量工程优化：

```python
# Trainer 是 HuggingFace 封装好的训练器，一行启动完整训练流程
trainer = Trainer(
    model=model,                               # 要训练的 BERT 模型
    args=args,                                 # TrainingArguments 配置（学习率、批次大小、混合精度等）
    train_dataset=dataset_dict['train'],        # 训练集（已分词好的 Arrow 数据集）
    eval_dataset=dataset_dict['test'],          # 测试集（每 100 步自动评估 accuracy）
    compute_metrics=compute_metrics,            # 自定义评估函数：接收 logits，返回 accuracy
    callbacks=[EarlyStoppingCallback(           # 早停回调：连续 3 次评估 accuracy 不提升则停止
        early_stopping_patience=3
    )]
)

# 执行训练（等价于手动循环，但 Trainer 自动处理了混合精度、梯度累积等）
# 训练流程: 前向 -> 计算 loss -> 反向 -> 累积梯度 -> 更新参数 -> 定期评估/保存
trainer.train()
```

### 两种方式对比

| 对比项 | 手动训练 (`train.py`) | HF Trainer (`train_hf.py`) |
|--------|------------------------|------------------------------|
| 批次大小 | 10 | 4（梯度累积 ×2，等效 8） |
| 训练轮数 | 3 | 1 |
| 学习率 | 1e-5 | 1e-5 + 10% warmup |
| 混合精度 | ❌ | ✅ BFloat16 |
| 早停 | ❌ | ✅ patience=3 |
| 梯度累积 | ❌ | ✅ 2 步 |
| 定期评估 | ❌ | ✅ 每 100 步 |
| TensorBoard | ✅ 手动写入 | ✅ 自动记录 |
| 代码量 | ~50 行训练逻辑 | ~10 行配置 |
| 适合场景 | 学习训练原理、自定义逻辑 | 实际项目、快速迭代 |

> **怎么选**：如果是为了理解"训练循环到底做了什么"，读 `train.py`；如果是要跑实验出结果，用 `train_hf.py`。

### 梯度累积是怎么回事

`train_hf.py` 中 `batch_size=4, gradient_accumulation_steps=2`，等效于 `batch_size=8`，但显存占用只有 batch=4 的水平。原理：

```mermaid
%%{init: {'flowchart': {'htmlLabels': true, 'nodeSpacing': 40, 'rankSpacing': 30}}}%%
flowchart TD
    A["Step 1: batch=4<br/>前向 + 反向"] --> B["Step 2: batch=4<br/>前向 + 反向"]
    B --> C["梯度累积: g = g1 + g2"]
    C --> D["optimizer.step()"]
```

相当于把一个大 batch 拆成两步算，效果接近，但不需要一次性装下 8 条样本的中间激活值。在显存不够时非常有用。

---

## 第五步：评估——模型到底行不行

训练完成后，在测试集上评估，输出两个指标：

```python
def evaluate(model, dataloader, device):
    # 切换到评估模式（关闭 Dropout、BatchNorm 等训练专用机制）
    model.eval()

    all_labels = []        # 累积所有 batch 的真实标签
    all_predictions = []   # 累积所有 batch 的预测标签

    # 关闭梯度计算——评估不需要反向传播，能节省显存和计算
    with torch.no_grad():
        for batch in dataloader:                        # 遍历测试集的每个 batch
            # 将所有张量移到 GPU/CPU
            inputs = {k: v.to(device) for k, v in batch.items()}

            # 从输入中取出 labels，避免传入模型（模型推理时不接受 labels）
            # pop 会同时从 inputs 字典中移除 'labels' 键
            labels = inputs.pop('labels')               # shape: [batch_size]

            # 模型推理：输入 -> BERT -> logits
            # logits 是未归一化的分数，shape: [batch_size, 2]
            logits = model(**inputs).logits

            # 取 logits 每行最大值的索引作为预测类别
            # argmax(dim=-1) 沿最后一个维度取最大值索引
            # 例: [[2.3, -1.5], [-0.8, 3.1]] -> [0, 1]
            preds = torch.argmax(logits, dim=-1)

            # 将 Tensor 转为 Python list，累积到总结果中
            all_labels.extend(labels.tolist())
            all_predictions.extend(preds.tolist())

    # 遍历完所有 batch 后，计算两个评估指标
    acc = accuracy_score(all_labels, all_predictions)    # 准确率 = 正确预测数 / 总样本数
    f1 = f1_score(all_labels, all_predictions)           # F1 = 精确率和召回率的调和平均

    return {'acc': acc, 'f1': f1}
```

### Accuracy vs F1，为什么要看两个

| 指标 | 公式 | 什么时候不够用 |
|------|------|----------------|
| Accuracy | 正确预测数 / 总样本数 | 数据不平衡时，全猜正类也能有高 accuracy |
| F1 | 精确率和召回率的调和平均 | 对少数类更敏感，弥补 accuracy 的盲区 |

$$F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

| 符号 | 含义 |
|------|------|
| $P$ | 精确率（Precision）：模型预测为正的样本中，真正为正的比例 |
| $R$ | 召回率（Recall）：真正为正的样本中，被模型正确找出的比例 |

> 本项目虽然用了分层抽样来保证正负比例一致，但养成同时看两个指标的习惯是好的。

---

## 第六步：推理——让模型判断新评论

训练好的模型终于可以上岗了。推理流程就是：**编码 → 前向 → softmax → 取最大概率**。

```python
def predict(text, model, tokenizer, device):
    # 步骤1: 将中文文本编码为 BERT 可接受的数字张量
    # “写的太好了” -> { input_ids: [[101, 1399, ...]], attention_mask: [[1, 1, ...]] }
    # padding=True: 多条文本时填充到等长（单条不影响）
    # truncation=True: 超过 512 token 自动截断
    # return_tensors='pt': 返回 PyTorch 张量
    inputs = tokenizer(text, padding=True, truncation=True, return_tensors='pt')

    # 将张量从 CPU 移到模型所在的设备（GPU 或 CPU）
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 步骤2: 切换到评估模式，关闭梯度计算
    model.eval()
    with torch.no_grad():
        # 前向传播：编码后的 input_ids -> BERT -> 分类头 -> logits
        # logits shape: [batch_size, 2]
        # 例: [[-1.2, 2.8]] 表示“负面”得分 -1.2，“正面”得分 2.8
        logits = model(**inputs).logits

    # 步骤3: 将 logits 转为概率分布（softmax 使各概率之和为 1）
    # 公式: P(y=k) = e^(z_k) / (e^(z_0) + e^(z_1))
    # 例: softmax([-1.2, 2.8]) = [0.018, 0.982]
    scores = torch.softmax(logits, dim=-1)

    # 步骤4: 取概率最大的类别作为预测结果
    # indices: 最大概率对应的类别索引（0=负面，1=正面）
    # values:  最大概率值（即置信度）
    # 例: indices=[1], values=[0.982]
    result = torch.max(scores, dim=-1)

    # 步骤5: 返回 (类别索引, 置信度)
    # .item() 将单元素 Tensor 转为 Python 数值
    return (result.indices.item(), result.values.item())
    # -> (1, 0.982)  正面评价，置信度 98.2%
```
### 试试看

```python
from src.predict import predict    # 导入推理函数

# 准备几条测试文本：正面、负面、讽刺句
texts = ['写的太好了', '什么玩意儿', '这本书写的不错，下次别写了']

for text in texts:
    # predict() 返回 (label_index, confidence)
    # label=0 负面, label=1 正面
    label, conf = predict(text, model, tokenizer, device)
    sentiment = "正面" if label == 1 else "负面"
    print(f"{text} -> {sentiment}（置信度 {conf:.1%}）")
```
输出类似：

```
写的太好了 → 正面（置信度 98.2%）
什么玩意儿 → 负面（置信度 97.4%）
这本书写的不错，下次别写了 → 负面（置信度 85.3%）
```

第三条是讽刺句——模型能捕捉到"下次别写了"的负面语义，说明 BERT 的上下文理解能力确实在工作。不过置信度降到了 85%，说明讽刺句对模型来说还是有挑战的。

---

## 快速上手

```bash
# 1. 预处理（首次运行或数据更新时执行一次）
python src/process.py

# 2. 训练（二选一）
python src/train.py        # 手动训练循环
python src/train_hf.py     # HuggingFace Trainer（推荐）

# 3. 评估
python src/evaluate.py

# 4. 推理（Python 中调用）
from src.predict import predict
result = predict("这件商品很不错", model, tokenizer, device)
# → (1, 0.95)

# 查看训练曲线
tensorboard --logdir logs/
```

---

## 附录：最便捷实战流程

> 如果你想最快跑通模型加载 → 训练 → 推理全流程，这一节就够了。所有代码可以写在一个文件里，30 行完成训练，3 行完成推理。

### 一键训练脚本

```python
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

# ── 1. 加载数据和模型（3 行搞定） ──
# load_dataset: 自动从 HuggingFace Hub 下载或从本地 CSV 加载
# 这里直接从我们预处理好的 Arrow 数据加载
dataset_dict = load_dataset("arrow", split=["train", "test"], data_dir="data/processed/")
tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-chinese")
model = AutoModelForSequenceClassification.from_pretrained("google-bert/bert-base-chinese")

# ── 2. 配置训练参数（5 行，开箱即用） ──
args = TrainingArguments(
    output_dir="./checkpoints",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=1e-5,
    bf16=True,                     # 混合精度，加速训练
    eval_strategy="steps",
    eval_steps=100,
    save_total_limit=2,
    load_best_model_at_end=True,
    logging_steps=50,
)

# ── 3. 启动训练（1 行） ──
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset_dict["train"],
    eval_dataset=dataset_dict["test"],
    tokenizer=tokenizer,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)
trainer.train()

# ── 4. 保存模型（1 行） ──
trainer.save_model("./models/best_model")
```

### 一键推理——封装为可复用的分类器

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class SentimentClassifier:
    """最便捷的中文情感分类器——加载一次，反复调用。"""

    def __init__(self, model_dir: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-chinese")
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()

    def predict(self, text: str | list[str]) -> list[dict]:
        """
        输入一条或多条评论，返回情感判断结果。

        参数:
            text: 单条评论 (str) 或多条评论 (list[str])
        返回:
            [{"text": "写的太好了", "label": "正面", "confidence": 0.982}, ...]
        """
        if isinstance(text, str):
            text = [text]

        inputs = self.tokenizer(text, padding=True, truncation=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

        results = []
        for i, t in enumerate(text):
            label = "正面" if preds[i].item() == 1 else "负面"
            results.append({
                "text": t,
                "label": label,
                "confidence": round(probs[i][preds[i]].item(), 4),
            })
        return results


# ── 使用示例：3 行代码完成推理 ──
classifier = SentimentClassifier("./models/best_model")
result = classifier.predict("这家店的东西质量真不错")
print(result)
# -> [{"text": "这家店的东西质量真不错", "label": "正面", "confidence": 0.965}]

# 批量推理
results = classifier.predict([
    "写的太好了",
    "什么玩意儿",
    "这本书写的不错，下次别写了",
])
for r in results:
    print(f"{r['text']} -> {r['label']}（置信度 {r['confidence']:.1%}）")
```

### 与传统方式对比

| 环节 | 传统方式（分模块） | 便捷方式（本节） |
|------|-------------------|------------------|
| 数据加载 | 先 `process.py` 再 `dataloader.py` | `load_dataset("arrow")` 一步到位 |
| 模型加载 | 分别写 tokenizer 和 model 加载 | 同上 |
| 训练配置 | 手动写 for 循环 + batch/优化器 | `TrainingArguments` 声明式配置 |
| 训练执行 | 管理 multi-epoch、梯度、保存逻辑 | `Trainer.train()` 自动处理全部 |
| 模型保存 | 手动保存到 models/ | 自动保存最佳 + 从检查点恢复 |
| 推理调用 | 手动 tokenizer → device → eval → softmax | `classifier.predict(text)` 一行搞定 |
| 批量推理 | 需自己写 for 循环 | 自动支持列表输入 |

### 什么场景该用哪种

| 你的目标 | 推荐方式 |
|----------|----------|
| 快速出结果、验证想法 | **便捷流程**（本节） |
| 理解训练原理、学习深度学习 | **手写训练循环**（`train.py`） |
| 生产部署、反复调用 | **封装为 `SentimentClassifier` 类** |
| 调参、对比实验 | **便捷流程 + 改几个 TrainingArguments 参数** |

### 从预处理开始的完整 pipeline

如果你需要从原始 CSV 一步跑到推理结果，完整的便捷流程就是：

```
python src/process.py          # 预处理（CSV → Arrow，只需一次）
       ↓
用本节的 "一键训练脚本"       # 训练（约 30 行代码）
       ↓
用 SentimentClassifier 推理    # 预测（3 行代码）
```

本质上，项目中的 `train_hf.py` 就是"便捷流程"的具体实现——它把数据加载、模型配置、训练执行全部封装在了一个脚本里。你只需要改改 `TrainingArguments` 里的参数就能做实验。

---

## 复习要点

| 主题 | 关键结论 |
|------|----------|
| 任务本质 | 中文文本 → 二分类（正面/负面），本质是序列分类 |
| 预处理核心 | 清洗 → 分层划分 → 字级别分词 → 动态填充，Arrow 存储 |
| 分词方式 | BERT 中文分词器是字级别的，每个汉字一个 token |
| 动态填充 | 预处理时不 pad，DataLoader 组 batch 时再 pad 到 batch 内最大长度，省计算 |
| 模型结构 | BERT Encoder + Dropout + Linear(768→2)，微调只训练分类头和 BERT 参数 |
| 损失函数 | 交叉熵损失，目标是让模型对正确类别的预测概率最大化 |
| 两种训练 | 手动循环适合学习原理；Trainer 适合实战（混合精度、早停、梯度累积） |
| 梯度累积 | 多步累积梯度再更新，等效大 batch 但省显存 |
| 评估指标 | 同时看 Accuracy 和 F1，F1 对类别不平衡更鲁棒 |
| 推理流程 | 编码 → 前向 → softmax → 取最大概率；讽刺句是难点 |
