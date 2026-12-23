# 最优化技术课程大作业（选题二）— PG、TRPO 与 PPO-Clip 完整实现与实验复现仓库

本项目基于 **Tianshou 2.1.0 + Gymnasium 1.4.0 + MuJoCo 4.1.0 + PyTorch 2.7.0**，完整实现了《2026 秋-最优化课程大作业任务书》**选题二（强化学习策略梯度优化：PG、TRPO 与 PPO）**的全部理论推导、代码实质性重写/修正、公式-代码核对、**51 组多随机种子与四维度消融实验**及论文级图表生成。

项目同时支持**本地多进程并行运行**与 **Google Colab 一键复现**（见 [`colab_run_ppo.ipynb`](colab_run_ppo.ipynb)）。

---

## 1. 目录结构与核心模块位置

```text
ppo_project/
├── algorithms/
│   ├── __init__.py
│   ├── custom_ppo.py                  # 【实质性重写】基于 ActorCriticOnPolicyAlgorithm 重写 PPO-Clip，
│   │                                  # 缓存旧分布参数，监控精确解析 KL、k3/k1 KL、clip_frac 与批内 KL 轨迹
│   ├── custom_pg.py                   # 【统一实现】CustomVPG（价值基线+GAE）与 CustomReinforce（无基线 MC），
│   │                                  # 均内置同口径精确解析 KL 监测
│   └── custom_trpo.py                 # 【增强与修正】继承并修正 Tianshou TRPO（补齐数值防护、修复线搜索
│                                      # 失败回滚后错误记录被拒 KL 的 Bug，统一 mini-batch Critic 拟合）
├── utils/
│   ├── networks.py                    # 独立 Actor/Critic [64,64] Tanh 网络 + 正交初始化（三算法共用）
│   ├── envs.py                        # Tianshou DummyVectorEnv + VectorEnvNormObs（评估期冻结统计量）
│   └── eval_utils.py                  # 独立多回合评估器（固定种子，支持确定性与随机两种动作规则）
├── configs/
│   └── mujoco_default.yaml            # 统一超参数配置
├── tests/
│   ├── test_ppo_math.py               # PPO 分段截断损失/梯度屏蔽、闭式高斯 KL、KL 越界单元测试
│   └── test_pg_trpo_math.py           # TRPO 严格 KL 约束执行与 VPG/REINFORCE 单元测试
├── scripts/
│   ├── run_experiments.py             # PPO 24 组主实验与 (ε, K) 双因素消融调度器
│   ├── run_pg_trpo_experiments.py     # PG / REINFORCE / TRPO 27 组主实验与消融调度器
│   ├── plot_results.py                # 生成 PPO 专项 4 张图表与 summary_table.csv (figures/)
│   └── plot_all_comparison.py         # 汇总全部 51 组实验生成三算法联合 5 张图表与总表 (figures_all/)
├── train_algo.py                      # 统一训练与评估入口（--algo pg|reinforce|trpo|ppo）
├── train_ppo.py                       # PPO 专项训练入口（含批内逐轮 KL 轨迹记录）
├── evaluate_ppo.py                    # 独立加载保存权重（含 obs_rms）复现评估入口
├── colab_run_ppo.ipynb                # Google Colab 复现 Notebook
├── requirements.txt                   # 依赖清单
├── docs/
│   ├── 选题二_PG_TRPO_PPO统一理论推导.md  # 【完整整合版】任务 1–4 统一 MDP、PG/TRPO/PPO 推导、三算法对比与代码核对
│   ├── 选题二_完整实验分析报告.md         # 【完整整合版】全部 51 组 PG/TRPO/PPO 联合对比与四维度消融总报告
│   ├── 选题二_PG与TRPO理论推导.md         # 分篇存档：PG 与 TRPO 理论推导
│   ├── PPO_理论推导与代码核对.md          # 分篇存档：PPO 理论推导与代码核对
│   └── PPO_实验报告与结果分析.md          # 分篇存档：PPO 专项 24 组实验与双因素 KL 消融分析
├── results/                           # 全部 51 组原始日志（config.yaml, train_metrics.csv, eval_curve.csv, final_eval.json, 模型权重）
├── figures/                           # PPO 专项 4 张 300 DPI PNG + 矢量 PDF 图表及 summary_table.csv
└── figures_all/                       # 三算法联合 5 张 300 DPI PNG + 矢量 PDF 图表及 all_algorithms_summary.csv
```

---

## 2. 实验环境、硬件与随机种子

- **硬件**：Windows 11 (AMD64)，16 核 AMD CPU（`AMD64 Family 25 Model 80 Stepping 0`），无独立 GPU
- **核心版本**：Python `3.13.11`、PyTorch `2.7.0`、Tianshou `2.1.0`、Gymnasium `1.4.0`、MuJoCo `4.1.0`、NumPy `2.4.1`、Pandas `2.3.3`、Matplotlib `3.10.8`
- **随机种子**：全部 17 组配置均使用 3 个独立种子 `seeds = [0, 1, 2]`（共 51 组实验）；训练期周期评估固定种子 `10000..10009`（10 回合），最终独立评估固定种子 `15000..15019`（20 回合确定性 + 20 回合随机采样）

---

## 3. 快速复现命令与预计耗时

### 3.1 安装依赖与数学一致性单元测试（约 30 秒）

```bash
pip install -r requirements.txt
python tests/test_ppo_math.py
python tests/test_pg_trpo_math.py
```

### 3.2 单次运行任意算法（单种子 300k 步约 8–12 分钟 CPU）

```bash
# PG (VPG with Value Baseline + GAE)
python train_algo.py --algo pg --env Hopper-v5 --seed 0 --lr 0.003 --total-steps 300000

# REINFORCE (Monte-Carlo PG without Critic Baseline)
python train_algo.py --algo reinforce --env Hopper-v5 --seed 0 --lr 0.003 --total-steps 300000

# TRPO (Explicit KL Trust Region + CG + Backtracking Line Search)
python train_algo.py --algo trpo --env Hopper-v5 --seed 0 --max-kl 0.01 --total-steps 300000

# PPO-Clip (Substantially Rewritten Module)
python train_ppo.py --config configs/mujoco_default.yaml --env Hopper-v5 --seed 0
```

### 3.3 一键复现全部 51 组实验与全部图表

```bash
# 1) PPO 24 组（8 进程并行实测耗时 36 分钟，支持断点续跑）
python scripts/run_experiments.py --total-steps 300000 --seeds 0 1 2 --workers 8 --num-threads 1

# 2) PG / REINFORCE / TRPO 27 组（8 进程并行实测耗时 37 分钟，支持断点续跑）
python scripts/run_pg_trpo_experiments.py --total-steps 300000 --seeds 0 1 2 --workers 8 --num-threads 1

# 3) 生成全部论文图表与汇总表（约 15 秒）
python scripts/plot_results.py --results-dir results --output-dir figures --seeds 0 1 2
python scripts/plot_all_comparison.py --results-dir results --output-dir figures_all --seeds 0 1 2
```

---

## 4. 学术规范与引用说明

- 复用了开源强化学习库 **Tianshou 2.1.0**（Weng et al., JMLR 2022）的环境封装、`Collector`、`VectorReplayBuffer`、`compute_episodic_return`（GAE）与基础网络组件。
- **本组实质性代码工作**：
  1. 在 `algorithms/custom_ppo.py` 中从 `ActorCriticOnPolicyAlgorithm` 完整重写了 PPO-Clip 的预处理、截断代理目标、价值损失、熵正则、精确解析 KL 与 Schulman k3/k1 近似 KL 及批内逐轮 KL 轨迹监测；
  2. 在 `algorithms/custom_trpo.py` 中增强并修正了 Tianshou 原生 TRPO 的数值除零隐患与线搜索失败回滚后错误记录被拒 KL 的 Bug；
  3. 在 `algorithms/custom_pg.py` 中实现了统一的 `CustomVPG` 与 `CustomReinforce` 并加入同口径精确 KL 监测；
  4. 独立编写了双套数学公式核验单测、51 组多进程调度器、冻结统计量独立评估器与全部论文级可视化脚本。
