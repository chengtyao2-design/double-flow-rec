# 大规模电商数据下双列流场景精排优化

## 项目简介

这是一个推荐算法实验项目，面向淘宝广告推荐场景，目标是根据用户画像、广告商品信息、历史行为序列和商品向量特征，同时预测用户是否会点击广告以及是否会购买商品。

项目围绕 CTR/CVR 预估展开：

- CTR 任务：预测用户是否点击，标签为 `clk_label`。
- CVR 任务：预测用户是否购买/支付，标签为 `pay_label`。

我在项目中实现了一个基础 DIN 模型，并在此基础上设计了三种多模态特征融合方式，用于比较商品 embedding 信息对点击和购买预测的帮助。

## 业务背景

在广告推荐系统中，点击和购买是两个非常核心但不完全相同的目标：

- 点击反映用户对广告或商品是否感兴趣。
- 购买反映用户是否进一步产生转化行为。

只看点击容易优化出“吸引点击但不转化”的结果，只看购买又会面临正样本稀疏的问题。因此，本项目将点击和购买建模为两个相关任务，通过共享用户、商品和历史行为表示，同时输出点击概率和购买概率。

## 技术方案

项目的核心思路是使用 DIN（Deep Interest Network）建模用户兴趣。DIN 的关键点是：用户历史行为中并不是所有商品都和当前目标商品同等相关，模型需要根据“当前要推荐的商品”动态关注历史序列中的相关商品。

整体流程如下：

1. 对用户、商品、广告、类目、品牌等离散特征做 ID 编码并输入 embedding 层。
2. 对 `price` 等连续特征做标准化处理。
3. 将 `hist_item_1` 到 `hist_item_5` 构造成固定长度用户历史行为序列。
4. 使用 DIN attention 计算目标商品与历史商品之间的相关性。
5. 得到用户对当前商品的兴趣向量。
6. 拼接用户特征、商品特征、广告特征、价格特征、兴趣向量和多模态特征。
7. 使用两个 MLP 预测头分别输出点击概率和购买概率。

## 模型实现

### 1. 基础 DIN 模型

文件：`CVAR-main/base_din.py`

基础模型实现了标准的 DIN 兴趣建模流程：

- 目标商品和历史商品共享同一套 `item_id` embedding。
- 使用 attention 计算目标商品与历史商品序列的匹配程度。
- 对历史商品 embedding 加权求和，得到用户兴趣向量。
- 通过两个独立预测头分别完成点击预测和购买预测。

### 2. 多模态 Attention 融合

该版本在基础 DIN 外，引入商品 embedding 特征：

- 解析目标商品的 `item_embedding`。
- 解析历史商品的 `hist_item_*_embedding`。
- 在商品向量空间中再做一套 attention。
- 将得到的多模态兴趣向量拼接到最终输入中。

这个版本的目标是让模型不仅学习商品 ID 层面的兴趣，也学习商品内容向量层面的相似性。

### 3. Cosine 相似度融合

该版本不直接对 embedding 做 attention，而是显式计算目标商品与历史商品 embedding 的 cosine similarity：

- 每个样本得到 5 个相似度值。
- 这 5 个值表示目标商品与用户历史 5 个商品的内容相似程度。
- 相似度向量作为额外特征输入模型。

这个版本更偏特征工程，优点是简单、可解释。

### 4. 相似度分桶融合

该版本继续基于 cosine similarity，但不直接使用 5 个原始相似度，而是将相似度落入 `[-1, 1]` 区间的 20 个桶中，形成一个 20 维分布特征。

这种做法希望表达“历史商品与目标商品整体相似度分布”，而不只依赖单个位置的相似度值。

说明：当前文件名包含 `deepset`，但实现更接近“相似度分桶特征工程”，不是严格意义上的 DeepSets 网络。

## 数据集

项目训练使用的是 `TAOBAO-MM` 数据集。`TAOBAO-MM` 是面向淘宝推荐场景的多模态数据集，除用户行为交互信息外，还包含商品侧的多模态内容信息，适合用于研究“用户历史行为 + 商品内容表示”的联合建模。


本项目围绕 `TAOBAO-MM` 构造点击/转化预测任务，预处理后的数据需要包含以下几类信息：

| 信息类型 | 作用 |
| --- | --- |
| 用户行为序列 | 表示用户近期交互过的商品，用于 DIN attention 建模兴趣 |
| 目标商品信息 | 表示当前候选商品，是点击/转化预测的对象 |
| 商品多模态特征 | 来自 TAOBAO-MM 的商品内容表示，用于补充 ID 特征无法表达的语义信息 |
| 点击/转化标签 | 用于训练 CTR 和 CVR 两个预测任务 |


## 项目结构

```text
.
|-- README.md
|-- .gitignore
|-- .idea/                         # IDE 配置，运行不需要
|-- zb_env/                        # 旧虚拟环境，运行不需要
`-- CVAR-main/
    |-- base_din.py                # 基础 DIN
    |-- multimodal_din.py          # DIN + 商品 embedding attention
    |-- multimodal_cos.py          # DIN + cosine 相似度特征
    |-- multimodal_deepset.py      # DIN + 相似度分桶特征
    |-- utils.py                   # EarlyStopper 工具类
    `-- datahub/taobaoAd/process/  # 本地数据目录，真实 TAOBAO-MM 数据不提交
```

真正的项目代码和数据都在 `CVAR-main` 下。`.idea` 和 `zb_env` 不影响项目运行。

## 运行方式

建议新建 Python 虚拟环境，并安装以下依赖：

```text
torch
pandas
numpy
scikit-learn
```

进入源码目录后运行：

```bash
cd CVAR-main
python base_din.py --epoch 1 --bsz 4096 --device cpu
python multimodal_din.py --epoch 1 --bsz 4096 --device cpu
python multimodal_cos.py --epoch 1 --bsz 4096 --device cpu
python multimodal_deepset.py --epoch 1 --bsz 4096 --device cpu
```

常用参数：

- `--epoch`：训练轮数。
- `--bsz`：batch size。
- `--lr`：学习率。
- `--weight_decay`：L2 正则强度。
- `--device`：运行设备，可选 `cpu` 或 `cuda`。

## 当前验证情况

当前项目已在 GPU 环境下验证过四个主脚本，均可以完成：

```text
加载数据 -> 构建模型 -> 训练 -> 测试集 AUC 评估
```

验证环境：

- Python 3.13.7
- PyTorch 2.9.1+cuda
- pandas 2.3.2
- NumPy 2.2.6
- scikit-learn 1.7.2

## 可改进方向

后续可以继续完善：

- 增加 `requirements.txt`，固定依赖版本。
- 将数据处理、模型、训练、评估拆成更清晰的模块。
- 增加日志、checkpoint、早停和实验记录。
- 加入更多评估指标，例如 LogLoss、GAUC、Recall、Precision。
- 增加配置文件，统一管理模型参数和数据路径。
- 封装推理脚本或 API，支持线上预测。
