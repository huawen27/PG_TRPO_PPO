# 选题二（PG 与 TRPO 部分）：问题定义、理论推导与代码核对

> 本文档对应《2026 秋-最优化课程大作业任务书》选题二中的 **任务 1（定义问题）**、**任务 2（推导 PG）**、**任务 3（推导 TRPO）** 以及共同要求第 1–2 条，与 [PPO_理论推导与代码核对.md](PPO_理论推导与代码核对.md) 共用完全一致的 MDP 符号体系，合起来构成选题二完整的理论章节。

---

## 1. 研究背景、待验证问题与统一优化建模（任务 1）

### 1.1 研究背景与拟验证的核心问题

连续控制强化学习（如 MuJoCo 机器人运动控制）需要直接优化高维连续动作空间中的参数化策略 $\pi_\theta(a \mid s)$。与监督学习不同，强化学习中训练样本的分布随当前策略 $\pi_\theta$ 动态变化，若单步更新幅度过大，容易导致策略分布剧烈偏移、采样质量恶化甚至训练崩溃。围绕“**如何控制策略更新幅度以兼顾样本效率、稳定性与计算成本**”这一核心优化矛盾，本大作业在同一 MDP 框架下对比三代代表性策略梯度方法——**普通策略梯度（PG）**、**信赖域策略优化（TRPO）**与**近端策略优化（PPO-Clip）**，重点验证以下三个核心问题：
1. **问题 Q1（基线与步长控制机制的作用）**：在 PG 中引入价值基线与 GAE 能否显著降低梯度方差并提升性能？缺乏显式/隐式步长保护的 PG 在学习率变化时会呈现怎样的 KL 波动与失稳现象？
2. **问题 Q2（显式二阶信赖域 vs 一阶截断代理的机制差异）**：TRPO 能否通过自然梯度、共轭梯度与回溯线搜索严格控制实际采样 KL 散度不超过阈值 $\delta$？PPO-Clip 的截断机制在实际训练中是否会突破 KL 阈值，其 $\epsilon$ 与更新轮数 $K$ 如何影响更新幅度与稳定性？
3. **问题 Q3（三算法统一预算下的综合权衡）**：在完全相同的环境、交互预算、网络规模与独立评估协议下，PG、TRPO、PPO 在最终评估回报、样本效率、跨种子稳定性、实际 KL 变化与训练耗时上各有何优劣与适用边界？

### 1.2 MDP 数学符号与优化模型

考虑无限时域折扣马尔可夫决策过程 $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, r, \gamma, \rho_0)$：
- **状态空间** $\mathcal{S} \subseteq \mathbb{R}^{d_s}$ 与**动作空间** $\mathcal{A} \subseteq \mathbb{R}^{d_a}$（在 MuJoCo 连续控制任务中 $\mathcal{A} = [-1, 1]^{d_a}$）；
- **状态转移核** $P(s_{t+1} \mid s_t, a_t)$、**初始状态分布** $\rho_0(s_0)$、**即时奖励** $r_t = r(s_t, a_t) \in \mathbb{R}$、**折扣因子** $\gamma \in [0, 1)$；
- **参数化随机策略** $\pi_\theta(a \mid s)$（优化变量 $\theta \in \mathbb{R}^{p_\theta}$；连续控制下取对角高斯分布 $\mathcal{N}(\mu_\theta(s), \operatorname{diag}(\sigma_\theta^2))$）与**状态价值函数** $V_\phi(s)$（辅助参数 $\phi \in \mathbb{R}^{p_\phi}$）。

一条轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, \dots)$ 的概率密度为 $p_\theta(\tau) = \rho_0(s_0)\prod_{t=0}^{\infty}\pi_\theta(a_t \mid s_t)P(s_{t+1} \mid s_t, a_t)$，折扣累积回报为 $G(\tau) = \sum_{t=0}^{\infty}\gamma^t r_t$。优化目标为：
$$\max_{\theta \in \mathbb{R}^{p_\theta}} \; J(\theta) = \mathbb{E}_{\tau \sim p_\theta}[G(\tau)] = \mathbb{E}_{s_0 \sim \rho_0}[V^{\pi_\theta}(s_0)]$$
其中状态价值 $V^\pi(s) = \mathbb{E}_\pi[\sum_{k=0}^\infty \gamma^k r_{t+k} \mid s_t = s]$，动作价值 $Q^\pi(s, a) = \mathbb{E}_\pi[\sum_{k=0}^\infty \gamma^k r_{t+k} \mid s_t = s, a_t = a]$，优势函数 $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$。

### 1.3 轨迹采样、策略评估与策略改进的区分

三类算法均遵循广义策略迭代（GPI）的外层结构，但在策略评估与策略改进上存在本质差异：
- **轨迹采样（Trajectory Sampling）**：用当前策略 $\pi_{\theta_k}$ 与环境交互收集一批 on-policy 轨迹 $\mathcal{D}_k$（本实验统一为 $N_{\text{collect}} = 2048$ 步）；
- **策略评估（Policy Evaluation）**：利用 $\mathcal{D}_k$ 估计动作优劣——纯 REINFORCE 直接计算蒙特卡洛折扣回报 $G_t$；VPG、TRPO 与 PPO 额外拟合价值网络 $V_\phi(s)$ 并计算 $\text{GAE}(\gamma, \lambda)$ 优势 $\hat{A}_t$；
- **策略改进（Policy Improvement）**：固定该批估计值更新 $\theta_k \to \theta_{k+1}$——PG 做单步一阶梯度上升；TRPO 求解二阶 KL 信赖域子问题并回溯线搜索；PPO-Clip 在截断代理目标上做 $K$ 轮小批量一阶 Adam 更新。

---

## 2. 普通策略梯度（PG）的理论推导（任务 2）

### 2.1 对数导数技巧与策略梯度定理

由于期望下标 $p_\theta(\tau)$ 依赖于 $\theta$，无法直接把梯度算子移入期望内部。利用**对数导数技巧（Log-Derivative Trick / Score Function Estimator）**：
$$\nabla_\theta p_\theta(\tau) = p_\theta(\tau)\,\nabla_\theta \log p_\theta(\tau)$$
且转移概率 $P(s_{t+1} \mid s_t, a_t)$ 与初始分布 $\rho_0(s_0)$ 均与 $\theta$ 无关，故 $\nabla_\theta \log p_\theta(\tau) = \sum_{t=0}^{\infty}\nabla_\theta \log \pi_\theta(a_t \mid s_t)$。由此得期望回报的精确梯度：
$$\nabla_\theta J(\theta) = \int \nabla_\theta p_\theta(\tau)\, G(\tau)\,\mathrm{d}\tau = \mathbb{E}_{\tau \sim p_\theta}\!\left[\left(\sum_{t=0}^{\infty} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right)\left(\sum_{t'=0}^{\infty}\gamma^{t'} r_{t'}\right)\right]$$
利用因果性（未来动作不影响过去奖励，$\mathbb{E}[\nabla_\theta \log \pi_\theta(a_t|s_t) \cdot r_{t'}] = 0$ 对任意 $t' < t$），将整条轨迹回报替换为从时刻 $t$ 起的**未来折扣回报（reward-to-go）** $G_t = \sum_{k=0}^{\infty}\gamma^k r_{t+k}$：
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\!\left[\sum_{t=0}^{\infty} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \gamma^t G_t\right]$$
在有限步采样实践中，通常采用无折扣因子 $\gamma^t$ 加权的稳态访问近似形式（与策略梯度定理一致，对应对数似然加权期望）：
$$\hat{g}_{\text{MC}} = \frac{1}{N}\sum_{t=1}^{N} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t \tag{Eq. PG-REINFORCE}$$

### 2.2 基线（Baseline）的无偏性与方差缩减原理

将回报 $G_t$ 减去任意仅依赖于状态 $s_t$（不依赖动作 $a_t$）的**基线函数** $b(s_t)$，梯度期望严格保持**无偏**，因为：
$$\mathbb{E}_{a_t \sim \pi_\theta(\cdot|s_t)}\!\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, b(s_t)\big] = b(s_t) \int \pi_\theta(a_t \mid s_t)\frac{\nabla_\theta \pi_\theta(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}\,\mathrm{d}a_t = b(s_t)\,\nabla_\theta \underbrace{\int \pi_\theta(a_t \mid s_t)\,\mathrm{d}a_t}_{=1} = 0$$
虽然期望不变，但梯度估计的方差
$$\operatorname{Var}\!\big(\nabla_\theta \log \pi_\theta(a_t \mid s_t)\,(G_t - b(s_t))\big) = \mathbb{E}\!\Big[\|\nabla_\theta \log \pi_\theta\|^2 (G_t - b(s_t))^2\Big] - \|\nabla_\theta J(\theta)\|^2$$
会因 $(G_t - b(s_t))^2$ 的缩小而大幅降低。取状态价值函数 $b(s_t) = V^{\pi_\theta}(s_t)$ 作为近最优基线，可得基于**优势函数** $A^{\pi_\theta}(s_t, a_t) = Q^{\pi_\theta}(s_t, a_t) - V^{\pi_\theta}(s_t)$ 的策略梯度形式：
$$\nabla_\theta J(\theta) = \mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta(\cdot|s)}\!\Big[\nabla_\theta \log \pi_\theta(a \mid s)\, A^{\pi_\theta}(s, a)\Big] \tag{Eq. PG-Adv}$$

### 2.3 回报/优势估计方法与偏差-方差权衡

本实验同时实现了两种 PG 变体，直接对照偏差与方差效应：
1. **REINFORCE（无价值网络基线，蒙特卡洛回报 $G_t$）**：使用完整轨迹折扣回报 $G_t$（可选批内标准化），理论上关于 $Q^\pi$ **无偏**，但每条轨迹的随机转移与动作噪声不断累积，导致梯度估计**方差极大**，在连续控制中极易收敛缓慢或剧烈震荡。
2. **VPG（带学习型 Critic 基线 $V_\phi(s)$ 与 $\text{GAE}(\gamma, \lambda)$）**：利用单步 TD 残差 $\delta_t = r_t + \gamma V_\phi(s_{t+1})(1 - d_t^{\text{term}}) - V_\phi(s_t)$ 构造指数加权优势估计：
   $$\hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{T-t-1} (\gamma\lambda)^l \delta_{t+l}$$
   - 当 $\lambda = 0$ 时退化为 $\delta_t$，方差最小，但受限于 Critic 拟合误差 $V_\phi \neq V^\pi$ 而**偏差最大**；
   - 当 $\lambda = 1$ 时退化为蒙特卡洛优势 $G_t - V_\phi(s_t)$，偏差最小但**方差最大**；
   - 取 $\lambda = 0.95$ 在降低方差的同时将自举偏差控制在较低水平。

---

## 3. 信赖域策略优化（TRPO）的理论推导（任务 3）

### 3.1 代理目标、单调改进下界与信赖域约束

由 Kakade & Langford（2002）性能差异引理，新旧策略回报差满足：
$$J(\theta) = J(\theta_{\text{old}}) + \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta(\cdot|s)}\!\big[A^{\pi_{\theta_{\text{old}}}}(s, a)\big]$$
用旧策略访问分布 $d^{\pi_{\theta_{\text{old}}}}$ 替换 $d^{\pi_\theta}$ 得到一阶局部近似代理目标：
$$L_{\theta_{\text{old}}}(\theta) = J(\theta_{\text{old}}) + \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^{\pi_{\theta_{\text{old}}}},\, a \sim \pi_{\theta_{\text{old}}}(\cdot|s)}\!\left[\frac{\pi_\theta(a \mid s)}{\pi_{\theta_{\text{old}}}(a \mid s)}\, A^{\pi_{\theta_{\text{old}}}}(s, a)\right]$$
Schulman 等（2015）证明了严格的单调改进下界定理：
$$J(\theta) \ge L_{\theta_{\text{old}}}(\theta) - C \cdot D_{\text{KL}}^{\max}(\pi_{\theta_{\text{old}}} \| \pi_\theta), \qquad C = \frac{4\epsilon_{\text{adv}}\gamma}{(1-\gamma)^2}$$
其中 $\epsilon_{\text{adv}} = \max_{s,a}|A^{\pi_{\theta_{\text{old}}}}(s,a)|$，$D_{\text{KL}}^{\max}(\pi_{\theta_{\text{old}}}\|\pi_\theta) = \max_{s \in \mathcal{S}} D_{\text{KL}}(\pi_{\theta_{\text{old}}}(\cdot|s)\|\pi_\theta(\cdot|s))$。由于常数 $C$ 极大导致罚项步长过小，且连续状态空间无法对所有 $s$ 求最大值，实用 TRPO 将其改写为**平均 KL 散度信赖域约束问题**：
$$\max_{\theta} \; \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}\hat{A}_t\right] \quad \text{s.t.} \quad \bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta) \triangleq \hat{\mathbb{E}}_t\!\Big[D_{\text{KL}}\big(\pi_{\theta_{\text{old}}}(\cdot \mid s_t) \,\|\, \pi_\theta(\cdot \mid s_t)\big)\Big] \le \delta \tag{Eq. TRPO-Opt}$$

### 3.2 一阶目标近似、二阶约束近似与自然梯度方向

记 $\Delta\theta = \theta - \theta_{\text{old}}$，在 $\theta = \theta_{\text{old}}$ 处对目标函数做**一阶泰勒展开**、对 KL 约束做**二阶泰勒展开**：
1. **一阶目标近似**：记 $g = \nabla_\theta L_{\theta_{\text{old}}}(\theta)\big|_{\theta_{\text{old}}}$，则 $L_{\theta_{\text{old}}}(\theta) - L_{\theta_{\text{old}}}(\theta_{\text{old}}) \approx g^\top \Delta\theta$。
2. **二阶约束近似**：由于在 $\theta = \theta_{\text{old}}$ 处 $\bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta_{\text{old}}) = 0$ 且一阶导数 $\nabla_\theta \bar{D}_{\text{KL}}\big|_{\theta_{\text{old}}} = 0$，二阶主项由 Fisher 信息矩阵（KL 的 Hessian 矩阵）$F = \nabla_\theta^2 \bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta)\big|_{\theta_{\text{old}}} \succeq 0$ 决定：
   $$\bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta) \approx \frac{1}{2}\Delta\theta^\top F \Delta\theta$$

由此得到经典二次约束线性规划子问题：
$$\max_{\Delta\theta} \; g^\top \Delta\theta \quad \text{s.t.} \quad \frac{1}{2}\Delta\theta^\top F \Delta\theta \le \delta \tag{Eq. TRPO-Sub}$$
构造拉格朗日函数 $\mathcal{L}(\Delta\theta, \eta) = g^\top \Delta\theta - \eta(\frac{1}{2}\Delta\theta^\top F \Delta\theta - \delta)$（$\eta > 0$），令 $\nabla_{\Delta\theta}\mathcal{L} = 0$ 得：
$$F \Delta\theta = \frac{1}{\eta} g \implies \Delta\theta \propto s \triangleq F^{-1} g$$
即最优搜索方向恰好是**自然策略梯度方向（Natural Gradient Direction）** $s = F^{-1} g$；将其代回约束边界 $\frac{1}{2}(\beta s)^\top F (\beta s) = \delta$，解得信赖域最大理论步长：
$$\beta = \sqrt{\frac{2\delta}{s^\top F s}}, \qquad \Delta\theta_{\text{full}} = \sqrt{\frac{2\delta}{s^\top F s}}\, s \tag{Eq. TRPO-Step}$$

### 3.3 共轭梯度（CG）、Fisher-向量积（FVP）与回溯线搜索的关系

当神经网络参数量 $p_\theta \sim 10^4$ 时，显式构造与求逆 $p_\theta \times p_\theta$ 的 Fisher 矩阵需要 $O(p_\theta^2)$ 存储与 $O(p_\theta^3)$ 计算，不可行。TRPO 通过三步数值机制高效求解：
1. **Fisher-向量积（FVP）**：对任意向量 $v \in \mathbb{R}^{p_\theta}$，先求 KL 梯度 $h(\theta) = \nabla_\theta \bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta)$（保留计算图），再对标量内积 $h(\theta)^\top v$ 求一次反向传播即可在 $O(p_\theta)$ 复杂度下精确计算 $Fv = \nabla_\theta(h(\theta)^\top v)$，实际中加阻尼项 $(F + \lambda_{\text{damp}} I)v$（本实现取 $\lambda_{\text{damp}} = 0.1$）保证正定性。
2. **共轭梯度法（CG）**：仅利用 FVP 接口迭代求解线性方程组 $(F + \lambda_{\text{damp}} I) s = g$（本实现取 $n_{\text{CG}} = 10$ 步），无需存储 $F$ 即可获得近似自然梯度方向 $s$。
3. **回溯线搜索（Backtracking Line Search）**：因为一阶/二阶泰勒近似、有限步 CG 与阻尼项均会引入截断误差，直接迈出 $\Delta\theta_{\text{full}}$ 可能破坏真实 KL 约束或反而使代理目标变差。因此依次检验候选参数 $\theta_j = \theta_{\text{old}} + \alpha^j \Delta\theta_{\text{full}}$（$j=0,1,\dots,m-1$，$\alpha = 0.8$），选取第一个同时满足**精确采样平均 KL 不超界**（$\bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta_j) \le \delta$）与**非线性代理目标严格改进**（$L_{\theta_{\text{old}}}(\theta_j) > L_{\theta_{\text{old}}}(\theta_{\text{old}})$）的步长；若 $m$ 次均失败则回滚至 $\theta_{\text{old}}$（步长置 $0$）。

### 3.4 理论约束与实际采样近似的严格区分

| 维度 | 理论单调改进保证（Theorem 1） | 实际工程 TRPO 近似实现 |
| :--- | :--- | :--- |
| **KL 度量口径** | 全状态空间最坏情况最大 KL：$\max_{s\in\mathcal{S}} D_{\text{KL}}(\pi_{\theta_{\text{old}}}(\cdot\|s)\|\pi_\theta(\cdot\|s))$ | 有限采样批次上的经验均值 KL：$\frac{1}{N}\sum_{t=1}^{N} D_{\text{KL}}(\pi_{\theta_{\text{old}}}(\cdot\|s_t)\|\pi_\theta(\cdot\|s_t)) \le \delta$ |
| **约束形式** | 极大惩罚系数 $C$ 的软罚项（步长过小难以实用） | 固定超参数阈值 $\delta$（如 $0.01$）的硬约束 + 回溯线搜索 |
| **矩阵与求解** | 精确期望 Fisher 矩阵 $F$ 与精确求逆 $F^{-1}g$ | 有限样本经验 Fisher + 阻尼 $\lambda_{\text{damp}} I$ + $10$ 步 CG 近似 |
| **单调改进性质** | 理论上严格保证 $J(\theta_{k+1}) \ge J(\theta_k)$ | 实际仅保证当前采样批次上的代理目标改进与均值 KL $\le \delta$；由于优势估计误差与有限样本波动，真实回报仍可能偶发波动 |

---

## 4. PG 与 TRPO 代码-公式逐行核对（含对 Tianshou 原生源码的修正）

本组在 [algorithms/custom_pg.py](../algorithms/custom_pg.py) 与 [algorithms/custom_trpo.py](../algorithms/custom_trpo.py) 中基于 Tianshou 2.1.0 完成了 PG（`CustomVPG` + `CustomReinforce`）与 `CustomTRPO` 的统一实现与 KL 监测增强：

| 算法 | 核心公式 / 机制 | 代码文件与精确行号 | 说明与对原生 Tianshou 的修正 |
| :--- | :--- | :--- | :--- |
| **REINFORCE** | 蒙特卡洛折扣回报 $G_t = \sum \gamma^{k} r_{t+k}$ | `algorithms/custom_pg.py` L238–L253 | 调用 `DiscountedReturnComputation`（$\lambda=1.0$），并缓存旧分布参数以计算精确 KL |
| **REINFORCE** | 策略梯度 $-\hat{\mathbb{E}}_t[\log \pi_\theta(a_t\|s_t)\tilde{G}_t]$ | `algorithms/custom_pg.py` L263–L284 | 单步全批更新，无 Critic 基线、无截断、无 KL 约束 |
| **VPG (PG)** | 价值基线 + $\text{GAE}(\gamma,\lambda)$ 优势 $\hat{A}_t$ | `algorithms/custom_pg.py` L127–L143 | 复用 Tianshou `compute_episodic_return`（区分 `terminated`/`truncated`），并缓存旧分布参数 |
| **VPG (PG)** | 单步全批 Actor 策略梯度更新 + 精确 KL 记录 | `algorithms/custom_pg.py` L156–L192 | 严格执行每批 1 次全批梯度上升，随后用 `kl_divergence(old_dist, new_dist)` 计算同口径精确 KL |
| **VPG (PG)** | Critic 价值基线拟合 $L^{\text{VF}}(\phi)$ | `algorithms/custom_pg.py` L194–L202 | 10 轮 64 批大小 Adam 拟合，与 TRPO/PPO 保持一致的 Critic 拟合能力 |
| **TRPO** | 代理目标 $L(\theta)$ 与一阶梯度 $g$ | `algorithms/custom_trpo.py` L152–L160 | 全批计算 `ratio = exp(logp - logp_old)`、`actor_loss = -(ratio * adv).mean()` 及 `flat_grads` |
| **TRPO** | 二阶 KL 近似 + FVP + CG 求解 $(F+\lambda I)s = g$ | `algorithms/custom_trpo.py` L117–L140 & L162–L170 | `_cg_solve` 迭代 10 步求解自然梯度方向，增加 `pdotz <= 1e-12` 数值防护 |
| **TRPO** | 最大理论步长 $\beta = \sqrt{2\delta / (s^\top F s)}$ | `algorithms/custom_trpo.py` L172–L179 | 增加分母正定与 `isfinite` 检查（修正原生 `trpo.py` 缺除零保护的问题） |
| **TRPO** | 回溯线搜索检验 $\bar{D}_{\text{KL}} \le \delta$ 且代理目标改进 | `algorithms/custom_trpo.py` L181–L225 | 最多回溯 10 次（衰减系数 $0.8$）；**修正了原生 `trpo.py` 线搜索全失败回滚参数后仍错误记录被拒绝候选 KL 的 Bug**（回滚后正确记录实际 KL 为 `0.0`） |
| **TRPO** | 数学一致性与 KL 硬约束单测 | `tests/test_pg_trpo_math.py` L33–L122 | 实测 TRPO 5/5 步线搜索全部满足 `exact_kl <= 0.01`，VPG/REINFORCE 精确 KL 与梯度更新全部通过 |
