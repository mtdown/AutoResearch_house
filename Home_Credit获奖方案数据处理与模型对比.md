# Home Credit Default Risk 获奖方案数据处理与模型对比

> 说明：Kaggle 页面在当前环境中有些只能打开页面壳，正文不稳定可见。因此本整理结合了你给出的 Kaggle 链接、公开 GitHub 代码、SpeakerDeck、Kaggle Solutions 索引、中文复盘和相关补充资料交叉归纳。表中尽量区分“可确认内容”和“公开资料归纳”。

## 总览

| 名次/队伍 | 主要网址 | 代码/下载线索 |
|---|---|---|
| 1st - Home Aloan | <https://www.kaggle.com/c/home-credit-default-risk/discussion/64480>；相关 1st writeup：<https://www.kaggle.com/c/home-credit-default-risk/discussion/64821> | 当前未抓到明确公开 GitHub；主要依据 Kaggle discussion 与复盘资料 |
| 2nd - ikiri_DS | <https://www.kaggle.com/competitions/home-credit-default-risk/writeups/ikiri-ds-2nd-place-solution-team-ikiri-ds> | GitHub：<https://github.com/KazukiOnodera/Home-Credit-Default-Risk>；Slides：<https://speakerdeck.com/hoxomaxwell/home-credit-default-risk-2nd-place-solutions> |
| 3rd - alijs & Evgeny | <https://www.kaggle.com/competitions/home-credit-default-risk/writeups/alijs-evgeny-3rd-place-solution> | 当前未找到明确官方 GitHub；旧讨论索引：<https://www.kaggle.com/c/home-credit-default-risk/discussion/64830> |
| 4th - Quad Machine | <https://www.kaggle.com/competitions/home-credit-default-risk/writeups/quad-machine-4th-place-sharing-and-tips-about-havi> | GitHub：<https://github.com/Cirice/4th-place-Home-Credit-Default-Risk> |
| 5th - Krakow, Lublin i Zhabinka | <https://www.kaggle.com/competitions/home-credit-default-risk/writeups/krak-w-lublin-i-zhabinka-overview-of-the-5th-solut> | 当前未找到明确 GitHub；主要依据 Kaggle writeup 与复盘资料 |

---

## 1st - Home Aloan

### 1. 问题理解与探索性数据分析方式

把任务理解为贷款申请人违约概率预测，指标为 ROC-AUC。重点关注主表与历史表之间的时序关系、Public/Private 不一致、CV 稳定性。

公开资料中提到，近期历史申请比全量历史更有信息；另有一个很有代表性的思路是寻找与当前申请相近的约 500 个申请，用这些邻近样本的 `TARGET` 均值构造特征。

### 2. 数据清洗与预处理

围绕多表数据构建统一申请人级样本。处理类别变量、缺失值，并根据不同模型使用不同预处理。

树模型主要依赖类别编码和缺失处理；DAE/神经网络相关模型需要数值归一化、类别展开或编码。

### 3. 特征工程

公开整理中提到最终约 700 个特征。主要包括：

- `previous_application` 最近 3 次、5 次申请聚合特征
- 常规统计聚合特征
- 比例、差值、交互特征
- 邻近申请人的 `TARGET` 均值特征
- 公开 kernel 特征
- DAE 表示学习特征

### 4. 模型选择与验证策略

核心单模型包括：

- XGBoost
- LightGBM
- CatBoost
- FastRGF
- DAE + NN
- Linear Regression

公开资料强调 base model 本身质量非常重要。Top 3 单模型在 Private LB 上都很强，说明最后成绩不是只靠 ensemble，而是强模型和强特征共同作用。

### 5. 超参数调优思路

未找到完整公开参数表。可确认方向是围绕强单模型做树模型和神经网络分别调参，并结合特征筛选。整体更重视特征质量和稳定 CV，而不是只靠单纯调参。

### 6. 模型集成

使用三层 ensemble：两层 stacking 再 blending。

公开摘要提到，简单平均 Top 3 模型也足以取得很高排名，说明最终提升来自强且多样的 base models。

---

## 2nd - ikiri_DS

### 1. 问题理解与探索性数据分析方式

明确认为 train/test 差异非常重要。Slides 提到官方确认 train/test 是按时间和项目切分，因此 Public LB、Private LB 和本地 CV 可能存在明显差异。

他们通过 adversarial validation 和 Public/CV 差异理解分布偏移。还发现：

- `POS_CASH_balance` 数据较脏
- 可能存在同一用户多次申请
- 利率、贷款期限是强信贷信号

### 2. 数据清洗与预处理

清理 `POS_CASH_balance` 后有提升。对时序表按月份或决策日期排序。

DAE 部分使用：

- RankGauss
- One-hot encoding
- Swap noise

由于存在 time split 风险，target encoding 比较保守。例如他们倾向对 `EXT_SOURCE` 做 encoding，而不是直接对 `TARGET` 做容易泄漏或过拟合的编码。

### 3. 特征工程

团队多成员并行构造特征，覆盖非常广：

- 当前申请表的简单比例、差值特征
- `previous_application`
- `POS_CASH_balance`
- `installments_payments`
- `credit_card_balance`
- `bureau`
- `bureau_balance`

聚合方式包括：

- 全量历史聚合
- 最近 1 年、2 年、3 年窗口聚合
- last application / first application 特征
- 利率特征
- 当前贷款期限预测
- PCA / UMAP 降维特征
- GP kernel 特征
- DAE hidden layer 特征
- CNN / RNN 从一对多表中学习时序特征

公开资料中提到 Takuoko 部分有 10000+ 特征。

### 4. 模型选择与验证策略

模型族包括：

- LightGBM，尤其 DART
- CatBoost
- CNN
- RNN
- DAE + MLP
- 普通 NN

使用 5-fold、多 seed、OOF 等训练方式。特别注意 CV、Public、Private 之间的偏移。

### 5. 超参数调优思路

LightGBM 侧强调防过拟合：

- 使用 DART
- 较强正则
- 较小 `colsample`
- 较大 `cat_smooth`
- 控制 `num_leaves` 和 `max_depth`

集成权重使用 Scipy Nelder-Mead 优化。团队还构造了三类 blend：

- balanced CV/Public
- slightly overfitting
- slightly underfitting

### 6. 模型集成

采用 stochastic adversarial blending：

1. 用 adversarial validation 判断样本更像 train 还是 test。
2. 根据 adversarial 权重抽样。
3. 在抽样数据上优化 blend 权重。
4. 重复多次并稳定融合结果。

此外还包括：

- 成员模型融合
- OOF / stacking 式融合
- 用 NN 残差再训练 LightGBM

---

## 3rd - alijs & Evgeny

### 1. 问题理解与探索性数据分析方式

Evgeny 有银行业务背景，特征构造偏业务逻辑。重点探索每张子表和主申请之间的关系，以及 `EXT_SOURCE` 类变量的重要性。

一个重要思路是比较两种处理方式：

- 先对子表聚合到 `SK_ID_CURR`，再建模
- 不先聚合，在记录级建弱模型，再把预测按 `SK_ID_CURR` 汇总

后一种思路为后续 nested / record-level 模型提供了启发。

### 2. 数据清洗与预处理

以人工筛选后的特征为主。对子表数据可以在记录级建模，再按 `SK_ID_CURR` 汇总预测。

类别和缺失处理细节没有完全公开，整体目标是服务快速 CV 迭代。

### 3. 特征工程

总共约 1000 个特征，手动和 CV 选择约 250 个。

Evgeny 主要构建业务特征，包括：

- `EXT_SOURCE` 预测模型
- 将 `EXT_SOURCE` 的预测值和残差作为特征
- 尝试预测收入，但最终未采用

alijs 主要构建统计聚合特征。

### 4. 模型选择与验证策略

在不同数据表和特征集合上建立多个模型。高分模型以 tree-based 为主，尤其 LightGBM。

公开资料提到 alijs 训练约 50 个模型。最终不是简单选择 CV 最高的模型，而是选择 7 个互相关最小的模型进入集成。

### 5. 超参数调优思路

公开信息更强调特征选择和模型多样性。因为训练速度快，可以用 CV 快速人工筛选特征和模型。

参数细节不是这个方案公开内容的核心。

### 6. 模型集成

使用四层 stacking。

模型包括：

- LightGBM
- Random Forest
- ExtraTrees
- Linear Regression

模型选择依据不仅是单模型分数，也包括相关性和互补性。

---

## 4th - Quad Machine

### 1. 问题理解与探索性数据分析方式

把团队协作和 OOF 生产线作为核心。每个成员持续产出特征和 OOF，再合并筛选。

关注点包括：

- Public/CV 差异
- 模型多样性
- 某些贷款类型在 train/test 分布中的差异

### 2. 数据清洗与预处理

在 stacking 前进行特征选择。用 LightGBM 重要性、Olivier 方法等筛掉过多特征和 OOF。

不同成员的特征和公开 kernel 特征会统一合并。

### 3. 特征工程

主要特征方向包括：

- 趋势特征
- `installments_payments` 最近 1 / 3 / 5 / 10 条记录特征
- `POS_CASH_balance` 最近 1 / 3 / 5 / 10 条记录特征
- `bureau` 相关统计特征
- 特征工程 dashboard
- 调参过程中保存的 OOF 作为二层特征

GitHub README 称创建了 150+ OOF；中文整理称训练约 200 个模型。

### 4. 模型选择与验证策略

在不同特征子集上训练大量模型，再做一层 stacking、调参和 blending。

通过 OOF 评估和筛选，重视团队成员模型之间的差异性。

### 5. 超参数调优思路

贝叶斯优化调参时，保留每一次预测作为 OOF 候选。随后对 OOF 和特征做选择。

这个思路不是只寻找一个最优参数，而是把调参路径转化为模型多样性来源。

### 6. 模型集成

采用：

- 大量 OOF 池
- 一层 stacking
- blending

还使用过后处理：`revolving loan` 若预测值超过 0.4，则乘以 0.8。作者也认为这是比较比赛特定的技巧。

---

## 5th - Krakow, Lublin i Zhabinka

### 1. 问题理解与探索性数据分析方式

大量参考金融和评分卡相关文献。把每个表视为独立数据源，强调跨表交互和时序行为。

也注意到 `credit_card_balance` 等表在训练/测试贷款类型分布上有差异，容易过拟合。

### 2. 数据清洗与预处理

主要处理包括：

- 分类变量数值化 / LabelEncoding
- 构建用户月度向量时按最大值归一化
- 大规模特征后用 Olivier 方法做特征筛选

公开资料提到，从约 8000 个特征筛到约 3000 个。

### 3. 特征工程

主要包括：

- 大量 groupby 统计
- 时间窗特征
- NN 用户画像
- Nested 模型特征
- 利率预测
- 当前贷款期限预测
- 银行系统评分式 logit / probit 特征

NN 用户画像的思路是：除 `application` 外，每张表构造按月向量，输入约 96 个月向量，经 Conv1D + BiLSTM 提取交互。

Nested 模型的思路是：在记录级预测 `TARGET`，再按 `SK_ID_CURR` 聚合 OOF 预测作为申请人级特征。

### 4. 模型选择与验证策略

LightGBM 为主，辅以：

- NN
- Nested LGBM
- logit / probit 模型

NN 单独 CV 不高，但加入 stacking 有增益。Nested 模型可解释为“某类历史行为对目标的影响”。

### 5. 超参数调优思路

公开摘要更强调模型结构和特征筛选，而非具体参数。

主要思路是用文献和业务假设提出新模型，再通过 CV / Private 增益决定是否保留。对容易过拟合的表特征谨慎使用或剔除。

### 6. 模型集成

将以下内容作为 stacking 或特征输入：

- NN 用户画像
- Nested OOF
- 评分卡模型
- LightGBM

writeup 标题称这部分可为模型带来约 +0.004 CV / Private LB 提升。

---

## 横向总结

### 数据处理共同点

五个方案都不是只用 `application_train.csv` 主表，而是充分使用所有辅助表。共同模式是：

- 以 `SK_ID_CURR` 为主键聚合
- 对历史表做 groupby 统计
- 强调最近历史记录或时间窗
- 构造比例、差值、趋势、计数、最大最小均值等特征
- 通过 OOF 或二阶段模型把子表信息压缩成申请人级特征

### 模型共同点

LightGBM 是绝对核心。其他模型主要用于制造多样性：

- CatBoost
- XGBoost
- Random Forest / ExtraTrees
- NN / DAE
- CNN / RNN / BiLSTM
- Linear / logit / probit

### 验证与集成共同点

高排名方案都非常重视：

- 稳定 CV
- OOF 预测
- 模型相关性
- Public/Private 分布偏移
- stacking / blending

一个关键结论是：单模型分数不是唯一标准，模型之间的互补性对最终排名非常重要。

### 对 Autoresearch 的启发

如果要做 Home Credit 的 Autoresearch，`prepare.py` 不应只固定主表，而应逐步固定更完整的数据裁判层：

1. 主表 baseline
2. 加入所有辅助表的标准聚合
3. 加入时间窗聚合
4. 固定 OOF-safe 的二阶段特征接口
5. 固定 CV 和 AUC 指标

而 `train.py` 可以让 agent 探索：

- LightGBM / CatBoost / PyTorch MLP 的模型选择
- class imbalance 处理
- 特征选择
- OOF stacking
- 多模型融合
- 轻量二阶段模型

## 参考来源

- Kaggle discussion 1st / winner thread: <https://www.kaggle.com/c/home-credit-default-risk/discussion/64480>
- 1st related writeup: <https://www.kaggle.com/c/home-credit-default-risk/discussion/64821>
- 2nd Kaggle writeup: <https://www.kaggle.com/competitions/home-credit-default-risk/writeups/ikiri-ds-2nd-place-solution-team-ikiri-ds>
- 2nd GitHub: <https://github.com/KazukiOnodera/Home-Credit-Default-Risk>
- 2nd SpeakerDeck: <https://speakerdeck.com/hoxomaxwell/home-credit-default-risk-2nd-place-solutions>
- 3rd Kaggle writeup: <https://www.kaggle.com/competitions/home-credit-default-risk/writeups/alijs-evgeny-3rd-place-solution>
- 4th Kaggle writeup: <https://www.kaggle.com/competitions/home-credit-default-risk/writeups/quad-machine-4th-place-sharing-and-tips-about-havi>
- 4th GitHub: <https://github.com/Cirice/4th-place-Home-Credit-Default-Risk>
- 5th Kaggle writeup: <https://www.kaggle.com/competitions/home-credit-default-risk/writeups/krak-w-lublin-i-zhabinka-overview-of-the-5th-solut>
- Kaggle Solutions 索引: <https://kaggle.farid.one/>
- 中文综合复盘: <https://lonepatient.top/2018/09/09/kaggle-home-credit-default-risk.html>
- Adversarial blending 补充: <https://upura.hatenablog.com/entry/2018/09/02/210639>
