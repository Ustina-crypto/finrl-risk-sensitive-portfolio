# 基于风险敏感强化学习的动态投资组合优化

金融科技课程项目。在 FinRL-Meta 的投资组合配置任务上复现 A2C 基线，并比较两项改动的效果。一是把奖励从资产总值换成对数收益，二是用过去 252 个交易日的协方差估计组合风险，在奖励中扣除风险惩罚。

**主要观察**　在 2017 年验证集的四个风险系数候选值中，λ = 0.001 的平均夏普比率最高。2018 年测试时，这组模型的平均累计收益为 **3.15%**，原始 A2C 为 **2.17%**，每日等权为 **2.48%**。风险惩罚组的实际年化波动率与原始 A2C 接近。这次实验没有扣除交易成本，也没有验证跨年份的稳定性。

[基线复现](docs/baseline.md) · [风险敏感实验与局限](docs/risk-sensitive.md) · [完整结果表](results/improved/stage3_comparison.md) · [课程汇报 PPT](docs/presentation.pptx)

## 实验设计

采用固定的 Dow 30 候选股票池。DOW、WBA 未返回可用数据，实际使用 28 只股票。2009 年用于构造历史特征，2010–2016 年训练，2017 年验证，2018 年测试。初始资金 100 万，全仓做多，权重非负且总和为 1。状态包括历史协方差矩阵与 8 个技术指标。

原始 A2C 以当期资产总值为奖励。其余四组采用以下奖励，其中 $r_{p,t+1}$ 为本次配置实现的下一期收益，$w_t$ 为组合权重，$\Sigma_t$ 为决策时可用的历史日收益协方差。

$$R_{t+1}=1000\left[\log(1+r_{p,t+1})-\lambda\sqrt{252\,w_t^\top\Sigma_t w_t}\right]$$

每个模型在 CPU 上训练 50,000 步，使用种子 42、123、2024。下表为测试集三次训练的均值，累计收益另列样本标准差。等权策略不需要训练。

| 策略 | 累计收益 | 年化波动率 | 夏普比率 | 最大回撤 |
|---|---:|---:|---:|---:|
| 每日等权 | 2.48% | 17.29% | 0.2286 | −15.46% |
| 原始 A2C | 2.17% ± 0.45% | 17.33% | 0.2106 | −15.25% |
| 对数收益，λ = 0 | 2.56% ± 0.97% | 17.29% | 0.2332 | −15.11% |
| **风险敏感，λ = 0.001** | **3.15% ± 0.73%** | 17.33% | **0.2664** | **−15.00%** |
| 风险敏感，λ = 0.003 | 2.45% ± 1.71% | 17.43% | 0.2254 | −15.48% |
| 风险敏感，λ = 0.005 | 1.50% ± 0.35% | 17.32% | 0.1731 | −15.65% |

单独复现时只使用种子 42，累计收益为 1.83%，与多种子实验中同一种子的原始 A2C 一致。请区分该单次结果与表中的三次均值。

![2018 年各策略的测试集曲线](figures/stage3_cumulative_return.png)

## 快速核对归档

在仓库根目录运行。第一条命令只依赖 Python 标准库，检查 17 份模型归档、每日权重和收益，重算指标及验证集选参结果。第二条可在 Linux 上检查文件完整性，macOS 可改用 `shasum -a 256 -c SHA256SUMS`。

```bash
python3 scripts/verify_results.py
sha256sum -c SHA256SUMS
```

## 离线复现与模型回放

原实验使用 Linux、Python 3.10.22、PyTorch 2.14.1、Stable-Baselines3 2.3.2，训练和回放都使用 CPU。安装依赖后，默认流程不再访问行情服务。只在信任模型和本地缓存来源时加载它们。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/prepare_snapshot.py
python -m pytest -q
python scripts/replay_models.py
```

- [快照](snapshot/dataset_meta.json) 含原实验的 70,448 行处理后行情与特征，覆盖 2,516 个交易日。准备脚本重建本地缓存与协方差，已有缓存时会退出。若要在线重新取数，请在没有 `data/` 缓存的独立副本里改用 `python -m experiments.common`。行情修订和可用标的变化会影响结果。
- 回放脚本依次加载 5,000 步试跑、50,000 步基线和 15 个多种子模型，逐日比对两段留出期的权重及收益，并复核等权基准。不同平台可能存在浮点误差。
- 训练与评估源码保留实验时版本。风险敏感脚本的 `--lambdas` 参数在此版本中不会改变实验列表。复现实验请使用下面的命令，修改候选值需调整 [EXPERIMENTS](experiments/risk_sensitive.py) 字典。

## 从头训练

以下命令会重新生成同名结果、权重和图，建议在独立克隆中运行。先按上节准备数据。内存有限时可将并行数降为 1。

```bash
python -m experiments.baseline --run-name smoke --timesteps 5000 --seed 42
python -m experiments.baseline --run-name baseline --timesteps 50000 --seed 42
python -m experiments.risk_sensitive --timesteps 50000 --seeds 42,123,2024 --workers 5
python scripts/verify_results.py
```

## 目录与资料

| 目录 | 内容 |
|---|---|
| [experiments](experiments/) | 数据处理、Gymnasium 环境、基线、多种子实验、评估和绘图 |
| [tests](tests/) | 51 项数据、环境、指标、选参与命令行测试 |
| [snapshot](snapshot/) | 压缩 CSV 特征面板及股票池、分割日期、数据维度 |
| [results](results/) | 单次配置、逐日权重、收益、净值、各随机种子的验证和测试指标 |
| [trained_models](trained_models/) | 可回放的 17 份 SB3 模型 |
| [figures](figures/) | 收益、回撤和风险系数敏感性图 |
| [docs](docs/) | 两份实验报告、课程模板和含实验结果的汇报文件 |

如需从原模板重新生成实验页，安装 `python-pptx==1.0.2` 与 `Pillow==11.3.0`，再运行 `python scripts/insert_experiment_slides.py`。输出为 `runs/presentation_rebuilt.pptx`，生成版含 22 页。仓库中的课程汇报文件为原来保存的 20 页编辑版，实验页在第 17–19 页。

## 来源与版本

实验代码对应原工作区提交 `bafea4b`，归档增加了离线准备、校验和回放工具。基线与试跑模型中的日志路径已改成相对路径，训练权重保持原样。数据通过 yfinance 从 Yahoo Finance 获取，快照供课程内部复核。参考实现为 [FinRL-Meta](https://github.com/AI4Finance-Foundation/FinRL-Meta/tree/fabd0077c1b6cb07d52d6de04315859705884696) 和 [FinRL-Tutorials](https://github.com/AI4Finance-Foundation/FinRL-Tutorials/tree/116beb7273be1495489c326dbd8c187bbb1f58d7)。仓库只包含本项目的实验实现，未打包第三方仓库、运行环境或机器配置。
