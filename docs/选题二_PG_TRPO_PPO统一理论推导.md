# 选题二：强化学习策略梯度优化——PG、TRPO 与 PPO-Clip 统一理论推导与代码核对

> 本文档完整整合了《2026 秋-最优化课程大作业任务书》选题二中的 **任务 1（定义问题）**、**任务 2（推导 PG）**、**任务 3（推导 TRPO）**、**任务 4（推导 PPO）** 及共同要求第 1–2 条。全文采用统一的 MDP 数学符号与顺序编号公式 `(1)`–`(22)`，可直接嵌入《计算机学报》中文论文模板的“问题建模、算法理论推导与实现核对”核心章节，并与 [选题二_完整实验分析报告.md](选题二_完整实验分析报告.md) 配套使用。

---

## 1. 研究背景、拟验证问题与统一 MDP 优化建模（任务 1）

### 1.1 研究背景与拟验证的核心问题

在机器人运动控制等连续控制强化学习任务中，策略直接映射高维状态到连续动作分布。与监督学习中数据分布固定不同，强化学习的采样分布由当前策略 $\pi_\theta$ 决定：策略参数一旦发生过大偏移，新策略可能进入低回报甚至频繁摔倒的状态区域，采集回来的劣质轨迹会进一步恶化后续梯度估计，引发难以恢复的**策略崩溃（policy collapse）**。

围绕“**如何在非凸随机环境下控制策略更新幅度，以兼顾样本效率、训练稳定性与计算开销**”这一最优化核心问题，本文在同一马尔可夫决策过程下系统推导并比较三代代表性策略梯度算法——**普通策略梯度（PG）**、**信赖域策略优化（TRPO）**与**近端策略优化（PPO-Clip）**，重点验证以下三个科学问题：
- **Q1（基线与一阶步长控制的作用）**：在 PG 中引入状态价值基线与 GAE 能否显著降低梯度方差并提升性能？缺乏信任域或截断保护的 PG 在学习率变化时会出现怎样的 KL 波动与失稳现象？
- **Q2（显式二阶信赖域 vs 一阶截断代理的机制差异）**：TRPO 能否通过自然梯度、共轭梯度与回溯线搜索严格控制采样 KL 散度不越界？PPO-Clip 的概率比截断在实际多轮更新中是否会突破 KL 阈值，其 $\epsilon$ 与更新轮数 $K$ 如何影响更新幅度与稳定性？
- **Q3（三算法统一预算下的综合权衡）**：在完全相同的环境、交互预算、网络规模与独立评估协议下，PG、TRPO、PPO 在最终评估回报、样本效率、跨种子稳定性、实际 KL 变化与训练耗时上各有何优劣及适用范围？

### 1.2 统一 MDP 符号体系与期望回报目标

考虑无限时域折扣马尔可夫决策过程（Markov Decision Process, MDP）：
$$\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, r, \gamma, \rho_0) \tag{1}$$
其中各元素定义如下：
- **状态空间** $\mathcal{S} \subseteq \mathbb{R}^{d_s}$ 与**动作空间** $\mathcal{A} \subseteq \mathbb{R}^{d_a}$（连续控制任务如 MuJoCo 中 $\mathcal{A}=[-1,1]^{d_a}$，离散任务如 Atari 中 $\mathcal{A}$ 为有限集）；
- **状态转移概率核** $P(s_{t+1} \mid s_t, a_t)$、**初始状态分布** $\rho_0(s_0)$、**即时奖励函数** $r_t = r(s_t, a_t) \in \mathbb{R}$、**折扣因子** $\gamma \in [0, 1)$；
- **参数化随机策略** $\pi_\theta(a \mid s)$（决策变量 $\theta \in \mathbb{R}^{p_\theta}$；本文连续控制实验采用对角高斯策略 $\pi_\theta(a \mid s) = \mathcal{N}(a \mid \mu_\theta(s), \operatorname{diag}(\sigma_\theta^2))$）与**状态价值函数** $V_\phi(s)$（辅助参数 $\phi \in \mathbb{R}^{p_\phi}$）。

策略 $\pi_\theta$ 诱导的轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, \dots)$ 的概率分布为
$$p_\theta(\tau) = \rho_0(s_0)\prod_{t=0}^{\infty} \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)$$
定义轨迹折扣累积回报 $G(\tau) = \sum_{t=0}^{\infty}\gamma^t r(s_t, a_t)$ 与归一化折扣状态访问分布 $d^{\pi_\theta}(s) = (1-\gamma)\sum_{t=0}^{\infty}\gamma^t \mathbb{P}(s_t = s \mid \pi_\theta)$，策略优化的目标是最大化期望折扣回报：
$$\max_{\theta \in \mathbb{R}^{p_\theta}} \; J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\!\left[\sum_{t=0}^{\infty}\gamma^t r(s_t, a_t)\right] = \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta(\cdot|s)}[r(s, a)] \tag{2}$$
进一步定义状态价值函数、动作价值函数与优势函数：
$$V^\pi(s) = \mathbb{E}_\pi\!\left[\sum_{k=0}^{\infty}\gamma^k r_{t+k} \,\middle|\, s_t = s\right], \quad Q^\pi(s,a) = \mathbb{E}_\pi\!\left[\sum_{k=0}^{\infty}\gamma^k r_{t+k} \,\middle|\, s_t = s, a_t = a\right], \quad A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s) \tag{3}$$

### 1.3 轨迹采样、策略评估与策略改进的三阶段解耦

三类算法在每次外层迭代 $k$ 中均遵循广义策略迭代（GPI）的三阶段循环，但在后两阶段存在本质差异：
1. **轨迹采样（Trajectory Sampling / Rollout）**：冻结当前策略 $\pi_{\theta_{\text{old}}}$ 与环境并行交互采集固定步数 $N_{\text{collect}}$（本实验统一为 $2048$ 步）的转移批次 $\mathcal{D}_k = \{(s_t, a_t, r_t, s_{t+1}, d_t^{\text{term}}, d_t^{\text{trunc}})\}_{t=1}^{N_{\text{collect}}}$，TRPO 与 PPO 同步缓存旧对数概率 $\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)$ 与旧分布参数。
2. **策略评估（Policy Evaluation）**：利用 $\mathcal{D}_k$ 估计动作回报或优势——纯 REINFORCE 直接计算蒙特卡洛折扣回报 $G_t$；VPG、TRPO 与 PPO 利用价值网络 $V_\phi(s)$ 计算广义优势估计 $\hat{A}_t^{\text{GAE}}$ 与回归目标 $\hat{R}_t$，并最小化价值均方误差以逼近 $V^{\pi_{\theta_{\text{old}}}}$。
3. **策略改进（Policy Improvement）**：固定该批优势估计更新 $\theta_{\text{old}} \to \theta_{\text{new}}$——PG 执行单步一阶梯度上升；TRPO 求解带显式二阶 KL 约束的信赖域子问题并回溯线搜索；PPO-Clip 在截断代理目标上执行 $K$ 轮小批量一阶 Adam 更新。

### 1.4 优化问题的数学性质

- **非凸性**：深度神经网络的非线性复合以及状态访问分布 $d^{\pi_\theta}$ 对 $\theta$ 的隐式依赖，使得 $J(\theta)$ 及各类代理目标均为高度非凸函数，优化算法只能寻求驻点或高质量局部最优解。
- **随机性**：环境转移、策略采样与有限轨迹截断均带来随机性，梯度与二阶曲率均需由有限样本估计，存在显著的**偏差-方差权衡**。
- **约束与可微性差异**：PG 为无约束光滑一阶优化；TRPO 为带光滑非线性 KL 约束的二阶信赖域优化；PPO-Clip 通过 $\min(\cdot, \operatorname{clip}(\cdot))$ 将约束转化为无约束一阶软代理，但在 $r_t(\theta) = 1 \pm \epsilon$ 处引入**分段可微拐点（非光滑次梯度）**。

---

## 2. 普通策略梯度（PG）的理论推导（任务 2）

### 2.1 对数导数技巧与策略梯度定理

由于期望下标 $p_\theta(\tau)$ 显式依赖于 $\theta$，不能直接交换梯度与期望。利用**对数导数技巧（Log-Derivative Trick）**：
$$\nabla_\theta p_\theta(\tau) = p_\theta(\tau)\,\nabla_\theta \log p_\theta(\tau) \tag{4}$$
注意到初始分布 $\rho_0(s_0)$ 与环境转移核 $P(s_{t+1} \mid s_t, a_t)$ 均与策略参数 $\theta$ 无关，对轨迹对数概率求导得 $\nabla_\theta \log p_\theta(\tau) = \sum_{t=0}^{\infty}\nabla_\theta \log \pi_\theta(a_t \mid s_t)$。将其代入 $\nabla_\theta J(\theta)$：
$$\nabla_\theta J(\theta) = \int \nabla_\theta p_\theta(\tau)\, G(\tau)\,\mathrm{d}\tau = \mathbb{E}_{\tau \sim p_\theta}\!\left[\left(\sum_{t=0}^{\infty}\nabla_\theta \log \pi_\theta(a_t \mid s_t)\right)\left(\sum_{t'=0}^{\infty}\gamma^{t'} r_{t'}\right)\right] \tag{5}$$
由马尔可夫因果性，时刻 $t$ 选取的动作 $a_t$ 不会影响过去时刻 $t' < t$ 的奖励 $r_{t'}$，即对任意 $t' < t$ 有 $\mathbb{E}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, r_{t'}] = 0$。剔除过去奖励项并定义时刻 $t$ 的**未来折扣回报（reward-to-go）** $G_t = \sum_{k=0}^{\infty}\gamma^k r_{t+k}$，得到策略梯度定理的实用形式：
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\!\left[\sum_{t=0}^{\infty}\gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t\right] = \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta(\cdot|s)}\!\Big[\nabla_\theta \log \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a)\Big] \tag{6}$$
有限样本下的蒙特卡洛（REINFORCE）策略梯度估计为：
$$\hat{g}_{\text{REINFORCE}} = \frac{1}{N}\sum_{t=1}^{N}\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t \tag{7}$$

### 2.2 基线（Baseline）的无偏性证明与方差缩减

将 $Q^{\pi_\theta}(s_t, a_t)$（或 $G_t$）减去任意**仅与状态 $s_t$ 相关、与动作 $a_t$ 无关**的基线函数 $b(s_t)$，其对策略梯度期望的贡献恒为零：
$$\mathbb{E}_{a_t \sim \pi_\theta(\cdot|s_t)}\!\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, b(s_t)\big] = b(s_t)\int \pi_\theta(a_t \mid s_t)\frac{\nabla_\theta \pi_\theta(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}\,\mathrm{d}a_t = b(s_t)\,\nabla_\theta \underbrace{\int \pi_\theta(a_t \mid s_t)\,\mathrm{d}a_t}_{=\,1} = 0 \tag{8}$$
因此引入基线**严格保持梯度估计无偏**。而对于方差，因二阶矩满足
$$\operatorname{Var}\!\big(\nabla_\theta \log \pi_\theta(a_t \mid s_t)(G_t - b(s_t))\big) = \mathbb{E}\!\Big[\|\nabla_\theta \log \pi_\theta(a_t \mid s_t)\|^2 (G_t - b(s_t))^2\Big] - \|\nabla_\theta J(\theta)\|^2$$
当 $b(s_t)$ 贴近条件均值 $\mathbb{E}[G_t \mid s_t] = V^{\pi_\theta}(s_t)$ 时，$(G_t - b(s_t))^2$ 显著减小，从而大幅压缩梯度方差。令 $b(s_t) = V^{\pi_\theta}(s_t)$，即得基于**优势函数**的策略梯度：
$$\nabla_\theta J(\theta) = \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta(\cdot|s)}\!\Big[\nabla_\theta \log \pi_\theta(a \mid s)\, A^{\pi_\theta}(s, a)\Big] \tag{9}$$

### 2.3 回报与优势估计：GAE($\gamma, \lambda$) 的偏差-方差权衡

在工程实现中，本组同时实现并对比了两种估计方式：
1. **蒙特卡洛回报（REINFORCE）**：直接沿回合反向递推 $G_t = r_t + \gamma(1 - d_t^{\text{done}})G_{t+1}$（可选批内标准化）。其关于 $Q^\pi$ 无偏，但随轨迹长度增加方差急剧放大。
2. **广义优势估计（GAE($\gamma, \lambda$)，Schulman et al., 2016）**：利用学习型价值网络 $V_\phi(s)$ 构造单步 TD 残差与指数加权优势：
   $$\delta_t = r_t + \gamma V_\phi(s_{t+1})\cdot(1 - d_t^{\text{term}}) - V_\phi(s_t), \qquad \hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{T-t-1}(\gamma\lambda)^l \delta_{t+l} \tag{10}$$
   $$\hat{R}_t = \hat{A}_t^{\text{GAE}} + V_\phi(s_t) \tag{11}$$
   - **偏差-方差权衡**：$\lambda = 0$ 退化为单步 TD 误差 $\delta_t$，方差最小但受限于 $V_\phi \neq V^\pi$ 而**偏差最大**；$\lambda = 1$ 退化为蒙特卡洛优势 $G_t - V_\phi(s_t)$，无自举偏差但**方差最大**；本文在 VPG、TRPO、PPO 中统一取 $\lambda = 0.95$，取得良好的偏差-方差平衡。
   - **终止与超时截断区分**：式 `(10)` 中仅在环境真实终止 `terminated`（$d_t^{\text{term}}=1$，如机器人摔倒）时将后继价值清零；若因达到最大步数 `truncated`（如满 1000 步）结束，仍须保留自举项 $\gamma V_\phi(s_{t+1})$，否则会在时间边界引入严重价值偏差。

### 2.4 PG（VPG）更新步骤

PG 的单次外层迭代仅执行 **1 次全批一阶梯度上升**（无概率比截断、无 KL 约束），更新幅度完全由学习率 $\alpha_k$ 控制：
$$\theta_{k+1} = \theta_k + \alpha_k \cdot \frac{1}{N}\sum_{t=1}^{N} \nabla_\theta \log \pi_{\theta_k}(a_t \mid s_t)\,\tilde{A}_t, \qquad \phi_{k+1} = \arg\min_\phi \frac{1}{N}\sum_{t=1}^{N}\big(V_\phi(s_t) - \hat{R}_t\big)^2 \tag{12}$$
由于没有任何分布偏移保护，若 $\alpha_k$ 偏小则更新迟缓；若 $\alpha_k$ 偏大则单步策略分布剧烈跳变导致性能大幅震荡或退化。

---

## 3. 信赖域策略优化（TRPO）的理论推导（任务 3）

### 3.1 性能差异引理、代理目标与 KL 散度约束

为克服 PG 步长难以控制的问题，从 Kakade & Langford（2002）性能差异引理出发：
$$J(\theta) - J(\theta_{\text{old}}) = \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta(\cdot|s)}\!\big[A^{\pi_{\theta_{\text{old}}}}(s, a)\big] \tag{13}$$
由于新策略的状态分布 $d^{\pi_\theta}$ 未知，用旧策略状态分布 $d^{\pi_{\theta_{\text{old}}}}$ 局部替代并应用重要性采样，构造**保守策略迭代（CPI）局部代理目标**：
$$L_{\theta_{\text{old}}}(\theta) = J(\theta_{\text{old}}) + \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^{\pi_{\theta_{\text{old}}}},\, a \sim \pi_{\theta_{\text{old}}}(\cdot|s)}\!\left[\frac{\pi_\theta(a \mid s)}{\pi_{\theta_{\text{old}}}(a \mid s)}\, A^{\pi_{\theta_{\text{old}}}}(s, a)\right] \tag{14}$$
满足一阶一致性 $L_{\theta_{\text{old}}}(\theta_{\text{old}}) = J(\theta_{\text{old}})$ 与 $\nabla_\theta L_{\theta_{\text{old}}}(\theta)\big|_{\theta_{\text{old}}} = \nabla_\theta J(\theta)\big|_{\theta_{\text{old}}}$。Schulman 等（2015）进一步证明了严格单调改进下界定理：
$$J(\theta) \ge L_{\theta_{\text{old}}}(\theta) - \frac{4\epsilon_{\text{adv}}\gamma}{(1-\gamma)^2}\, D_{\text{KL}}^{\max}\big(\pi_{\theta_{\text{old}}} \,\|\, \pi_\theta\big) \tag{15}$$
其中 $\epsilon_{\text{adv}} = \max_{s,a}|A^{\pi_{\theta_{\text{old}}}}(s,a)|$，$D_{\text{KL}}^{\max}(\pi_{\theta_{\text{old}}}\|\pi_\theta) = \max_{s\in\mathcal{S}} D_{\text{KL}}(\pi_{\theta_{\text{old}}}(\cdot|s)\|\pi_\theta(\cdot|s))$。由于理论罚系数 $C = \frac{4\epsilon_{\text{adv}}\gamma}{(1-\gamma)^2}$ 过大且难以对连续状态空间求 $\max_s$，实用 TRPO 将其转化为**基于采样平均 KL 散度的显式信赖域约束问题**：
$$\max_{\theta} \; \hat{L}_{\theta_{\text{old}}}(\theta) \triangleq \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}\hat{A}_t\right] \quad \text{s.t.} \quad \bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta) \triangleq \hat{\mathbb{E}}_t\!\Big[D_{\text{KL}}\big(\pi_{\theta_{\text{old}}}(\cdot \mid s_t) \,\|\, \pi_\theta(\cdot \mid s_t)\big)\Big] \le \delta \tag{16}$$

### 3.2 一阶目标近似、二阶约束近似与自然梯度方向

记 $\Delta\theta = \theta - \theta_{\text{old}}$，在 $\theta = \theta_{\text{old}}$ 处对式 `(16)` 做局部泰勒展开：
1. **一阶目标近似**：记 $g = \nabla_\theta \hat{L}_{\theta_{\text{old}}}(\theta)\big|_{\theta_{\text{old}}}$，则 $\hat{L}_{\theta_{\text{old}}}(\theta) - \hat{L}_{\theta_{\text{old}}}(\theta_{\text{old}}) \approx g^\top \Delta\theta$。
2. **二阶约束近似**：因 $\bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta_{\text{old}}) = 0$ 且 $\nabla_\theta \bar{D}_{\text{KL}}\big|_{\theta_{\text{old}}} = 0$，其二阶主项由 KL 散度的 Hessian（即 Fisher 信息矩阵）$F = \nabla_\theta^2 \bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta)\big|_{\theta_{\text{old}}} \succeq 0$ 给出：
   $$\bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta) \approx \frac{1}{2}\Delta\theta^\top F \Delta\theta$$

由此得到信赖域二次约束子问题：
$$\max_{\Delta\theta} \; g^\top \Delta\theta \qquad \text{s.t.} \qquad \frac{1}{2}\Delta\theta^\top F \Delta\theta \le \delta \tag{17}$$
构造拉格朗日函数 $\mathcal{L}(\Delta\theta, \eta) = g^\top \Delta\theta - \eta(\frac{1}{2}\Delta\theta^\top F \Delta\theta - \delta)$（$\eta > 0$），由一阶最优性条件 $g - \eta F \Delta\theta = 0$ 得最优方向为**自然策略梯度方向（Natural Gradient）** $s = F^{-1}g$；代入有效约束边界 $\frac{1}{2}(\beta s)^\top F (\beta s) = \delta$，解得闭式最大理论步长：
$$s = F^{-1}g, \qquad \beta = \sqrt{\frac{2\delta}{s^\top F s}}, \qquad \Delta\theta_{\text{full}} = \sqrt{\frac{2\delta}{s^\top F s}}\, s \tag{18}$$

### 3.3 自然梯度、共轭梯度（CG）与回溯线搜索的关系

三者在 TRPO 求解流程中严密衔接：
1. **Fisher-向量积（FVP）免显式求逆**：对任意向量 $v$，先计算 $\nabla_\theta \bar{D}_{\text{KL}}$（保留二阶计算图），再对 $(\nabla_\theta \bar{D}_{\text{KL}})^\top v$ 求梯度并加阻尼项，以 $O(p_\theta)$ 复杂度计算 $(F + \lambda_{\text{damp}} I)v$，避免构造 $p_\theta \times p_\theta$ 稠密矩阵。
2. **共轭梯度法（CG）求自然梯度方向**：利用 FVP 迭代 $n_{\text{CG}}$ 步（本文取 $10$ 步）近似求解 $(F + \lambda_{\text{damp}} I)s = g$，得到搜索方向 $s$ 及理论全步长 $\Delta\theta_{\text{full}}$。
3. **回溯线搜索（Backtracking Line Search）修正高阶近似误差**：由于泰勒截断、有限步 CG 与阻尼项均引入误差，直接采用 $\Delta\theta_{\text{full}}$ 可能破坏真实非二次 KL 约束或未真正提升非线性代理目标。因此依次试探 $\theta_j = \theta_{\text{old}} + \alpha_{\text{bt}}^j \Delta\theta_{\text{full}}$（$j=0,\dots,m-1$，$\alpha_{\text{bt}}=0.8$），接受首个同时满足**精确采样平均 KL 不超界**（$\bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta_j) \le \delta$）且**代理目标严格改进**（$\hat{L}_{\theta_{\text{old}}}(\theta_j) > \hat{L}_{\theta_{\text{old}}}(\theta_{\text{old}})$）的候选解；若 $m$ 次均失败则回滚至 $\theta_{\text{old}}$（实际步长与 KL 均为 $0$）。

### 3.4 理论约束与实际采样近似的区别

| 比较方面 | 理论单调改进保证（式 `(15)`） | 实用 TRPO 采样近似（式 `(16)`–`(18)`） |
| :--- | :--- | :--- |
| **KL 度量口径** | 全状态空间最坏情况 $\max_{s\in\mathcal{S}} D_{\text{KL}}(\pi_{\theta_{\text{old}}}(\cdot\|s)\|\pi_\theta(\cdot\|s))$ | 有限采样批次均值 $\frac{1}{N}\sum_{t=1}^N D_{\text{KL}}(\pi_{\theta_{\text{old}}}(\cdot\|s_t)\|\pi_\theta(\cdot\|s_t)) \le \delta$ |
| **约束形式** | 极大惩罚系数 $C$ 的软罚项（步长过于保守） | 超参数 $\delta$（如 $0.01$）硬约束 + 回溯线搜索 |
| **曲率矩阵与求逆** | 精确期望 Fisher 矩阵 $F$ 与精确求逆 $F^{-1}g$ | 有限样本经验 Fisher + 阻尼 $\lambda_{\text{damp}}I$ + $10$ 步 CG 近似 |
| **改进性质** | 理论上严格保证 $J(\theta_{k+1}) \ge J(\theta_k)$ | 仅严格保证采样批次上平均 KL $\le \delta$ 与代理目标上升；当 $\delta$ 过大（如 $0.05$）时，局部近似失效仍会导致真实回报退化 |

---

## 4. 近端策略优化（PPO-Clip）的理论推导（任务 4）

### 4.1 概率比与截断代理目标（PPO-Clip）

TRPO 虽稳定但需要二阶 FVP、共轭梯度与全批线搜索，实现复杂、单次更新开销大且难以扩展至共享主干网络或大规模并行训练。Schulman 等（2017）提出 **PPO-Clip**，定义新旧策略概率比：
$$r_t(\theta) \triangleq \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} = \exp\!\Big(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)\Big) \tag{19}$$
构造仅需一阶梯度的**截断代理目标（Clipped Surrogate Objective）**：
$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t\!\left[\min\!\Big(r_t(\theta)\hat{A}_t,\; \operatorname{clip}\!\big(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t\Big)\right] \tag{20}$$
其中 $\epsilon \in (0, 1)$ 为截断超参数（典型默认 $\epsilon = 0.2$）。记单样本项为 $f_t(r) = \min\big(r\hat{A}_t, \operatorname{clip}(r, 1-\epsilon, 1+\epsilon)\hat{A}_t\big)$：
- **当 $\hat{A}_t > 0$（优动作，应提高概率）**：若 $r_t > 1+\epsilon$，目标平顶截断为常数 $(1+\epsilon)\hat{A}_t$，**梯度置零**，阻止继续激进放大；若 $r_t < 1-\epsilon$，取 $\min$ 保留 $r_t\hat{A}_t$，**保留拉回梯度**。
- **当 $\hat{A}_t < 0$（劣动作，应压低概率）**：若 $r_t < 1-\epsilon$，目标截断为常数 $(1-\epsilon)\hat{A}_t$，**梯度置零**，防止过度压制；若 $r_t > 1+\epsilon$，取 $\min$ 保留更负的 $r_t\hat{A}_t$，**保留惩罚梯度**。
- **悲观下界性质**：对一切 $r_t > 0$ 与 $\hat{A}_t \in \mathbb{R}$，恒有 $L^{\text{CLIP}}(\theta) \le \hat{\mathbb{E}}_t[r_t(\theta)\hat{A}_t] = L^{\text{CPI}}(\theta)$，仅抑制“朝有利方向迈得太远”的梯度，而保留“朝不利方向偏离”的纠偏梯度。

> 注：实践中另有 Dual-Clip（负优势极端比值保护）与 PPO-Penalty（自适应 KL 罚项）变体；PPO-Clip 因简洁稳健为本文主实现。

### 4.2 多轮小批量更新、价值损失、熵项与优势估计

不同于 PG 与 TRPO 每批数据仅对 Actor 更新 $1$ 次，PPO-Clip 在冻结 $\log\pi_{\theta_{\text{old}}}$、$\hat{A}_t^{\text{GAE}}$ 与 $\hat{R}_t$ 后，在同一批 $N_{\text{collect}}$ 步样本上执行 **$K$ 轮（epochs）随机打乱的小批量（mini-batch size $M$）一阶 Adam 更新**（总计 $K\lceil N_{\text{collect}}/M \rceil$ 步），通过复用 on-policy 数据提升样本效率。其联合最小化总损失为：
$$\mathcal{L}(\theta, \phi) = -L^{\text{CLIP}}(\theta) + c_1 L^{\text{VF}}(\phi) - c_2 \hat{\mathbb{E}}_t\!\big[S[\pi_\theta](s_t)\big] \tag{21}$$
- **价值损失 $L^{\text{VF}}(\phi)$**：标准形式为均方误差 $L^{\text{VF}}(\phi) = \hat{\mathbb{E}}_t[(V_\phi(s_t) - \hat{R}_t)^2]$（本文默认 $c_1 = 0.5$，对应 $\frac{1}{2}\text{MSE}$）；亦可在代码中通过 `--value-clip` 开启截断价值损失 $\hat{\mathbb{E}}_t[\max((V_\phi-\hat{R}_t)^2, (V_{\text{clip}}-\hat{R}_t)^2)]$。
- **策略熵正则项 $S[\pi_\theta](s_t) = \mathcal{H}(\pi_\theta(\cdot|s_t))$**：对 $d_a$ 维对角高斯策略具有闭式解 $S[\pi_\theta](s) = \sum_{j=1}^{d_a}(\frac{1}{2}\ln(2\pi e) + \ln \sigma_{\theta,j})$。减熵项鼓励探索、防止策略过早坍塌；在连续 MuJoCo 任务中因高斯方差显式可学，遵循原论文与 Tianshou 默认取 $c_2 = 0.0$（离散任务常用 $0.01$）。
- **优势估计与小批量标准化**：采用与 PG/TRPO 完全一致的 $\text{GAE}(\gamma=0.99, \lambda=0.95)$（式 `(10)`–`(11)`），并在每个小批量内执行 $\tilde{A}_t = (\hat{A}_t - \bar{A}_M)/(\sigma_{A,M} + 10^{-8})$ 以稳定梯度尺度。

### 4.3 核心机理辨析：为何 PPO 截断机制**不能严格保证 KL 上界**？

与 TRPO 通过回溯线搜索显式校验 $\bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta) \le \delta$ 不同，**PPO-Clip 的截断机制仅是一阶软正则启发式，绝不能表述为严格保证 KL 散度存在预设上界**。其背后存在四重本质原因：
1. **梯度置零 $\neq$ 硬边界壁垒**：当 $|r_t(\theta)-1| > \epsilon$（有利侧）时，截断仅令该样本梯度为 $0$，既不产生无穷大边界排斥力，也不会像 TRPO 线搜索那样在越界时回滚参数。
2. **神经网络参数共享导致跨样本推动**：网络参数 $\theta$ 在全部状态间共享。小批量中**尚未越界**的样本仍产生非零梯度并移动 $\theta$，从而把其他状态上已临近或越界的概率比继续推离 $[1-\epsilon, 1+\epsilon]$。
3. **Adam 动量与自适应步长惯性**：一阶矩动量 $m_t$ 与二阶矩缩放使参数在部分样本梯度置零后仍沿历史方向继续惯性漂移，经 $K$ 轮多步叠加后放大分布偏移。
4. **单点动作概率比 $\neq$ 全分布 KL 散度积分**：$r_t(\theta)$ 仅在**实际采样的单个动作 $a_t$** 处求值，而精确 KL 散度是对整个动作空间的积分；对角高斯策略的精确解析 KL 为
   $$D_{\text{KL}}\big(\mathcal{N}(\mu_{\text{old}}, \Sigma_{\text{old}}) \,\|\, \mathcal{N}(\mu, \Sigma)\big) = \frac{1}{2}\sum_{j=1}^{d_a}\left[\frac{\sigma_{\text{old},j}^2 + (\mu_{\text{old},j} - \mu_j)^2}{\sigma_j^2} - 1 + 2\ln\frac{\sigma_j}{\sigma_{\text{old},j}}\right] \tag{22}$$
   即使采样点 $a_t$ 处 $r_t \approx 1$，均值与方差的联合变化仍可使整体分布 KL 显著增大。

> **实验印证预览**（详见 [选题二_完整实验分析报告.md](选题二_完整实验分析报告.md)）：在统一 `300k` 步实验中，TRPO（$\delta=0.01$）在双任务上超 `0.01` 占比严格为 **`0.0%`**；而标准 PPO-Clip（$\epsilon=0.2, K=10$）在 `Hopper-v5` 与 `HalfCheetah-v5` 上分别有 **`17.9%`** 和 **`73.2%`** 的批次精确 KL 超过 `0.01`，放宽至 $\epsilon=0.5$ 时峰值精确 KL 更是飙升至 **`0.427`**（42.7 倍于 `0.01`）。

---

## 5. 三算法统一对比与演进脉络

```mermaid
flowchart LR
    MDP["统一 MDP 目标<br/>max J(θ)"] --> PG["PG (REINFORCE / VPG)<br/>一阶对数导数 + 价值基线/GAE<br/>仅靠学习率控步长"]
    PG -->|"性能差异引理 + 重要性采样<br/>+ 二阶 KL 信赖域"| TRPO["TRPO<br/>一阶代理 + 二阶 Fisher/CG<br/>+ 回溯线搜索硬控采样 KL ≤ δ"]
    TRPO -->|"用一阶概率比截断替代二阶求解<br/>支持 K 轮小批量复用"| PPO["PPO-Clip<br/>L^CLIP 悲观下界 + Adam 多轮更新<br/>软控制（不严格保证 KL 上界）"]
```

### 表 1：PG、TRPO 与 PPO-Clip 核心机制系统对比

| 对比维度 | 普通策略梯度（PG: REINFORCE / VPG） | 信赖域策略优化（TRPO） | 近端策略优化（PPO-Clip） |
| :--- | :--- | :--- | :--- |
| **策略更新目标** | $\max_\theta \hat{\mathbb{E}}_t[\log \pi_\theta(a_t\|s_t)\,G_t\text{ 或 }\hat{A}_t]$ | $\max_\theta \hat{\mathbb{E}}_t[r_t(\theta)\hat{A}_t]$ | $\max_\theta \hat{\mathbb{E}}_t[\min(r_t\hat{A}_t, \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t)]$ |
| **更新幅度控制方式** | 仅靠固定/衰减标量学习率 $\alpha_k$ | 显式二阶 KL 信赖域 $\bar{D}_{\text{KL}} \le \delta$ + 回溯线搜索 | 一阶概率比截断 $[1-\epsilon, 1+\epsilon]$ + 学习率/梯度裁剪（软控制） |
| **求解阶数与核心步骤** | 一阶：单次全批梯度上升（Adam/SGD） | 二阶：一阶梯度 $g$ + FVP/CG 求 $s=F^{-1}g$ + 步长 $\sqrt{2\delta/s^\top F s}$ + 回溯线搜索 | 一阶：同批数据上执行 $K$ 轮随机打乱小批量 Adam 更新 |
| **KL 约束保证强度** | 无任何 KL 约束 | **显式严格保证采样均值 KL $\le \delta$**（注：仍非理论 $\max_s D_{\text{KL}}$） | **不严格保证 KL 上界**；实际 KL 随 $\epsilon, K, \alpha$ 漂移，可突破 $\delta$ |
| **同批样本复用能力** | Actor 仅 $1$ 次更新（纯 on-policy） | Actor 仅 $1$ 次大步更新（Critic 多轮拟合） | Actor 与 Critic 均可复用 $K$ 轮（如 $K=5\sim 20$） |
| **单次更新计算复杂度** | 最低（1 次前向/反向） | 最高（$n_{\text{CG}}$ 次二阶 Hessian-向量积 + 全批线搜索） | 适中（$K$ 轮一阶小批量更新，易并行、支持共享网络） |
| **典型失效模式** | 高方差；学习率过小欠更新、过大引发 KL 飙升与崩盘 | $\delta$ 过大时局部近似失效；小批量下 Fisher 估计噪声大；线搜索回滚步长归零 | $\epsilon$ 或 $K$ 过大时 KL 飙升致震荡退化；$\epsilon$ 或 $K$ 过小易陷局部平台 |

### 三算法联合伪代码骨架对比

```text
统一外层循环（迭代 k = 1, ..., ceil(T_total / N_collect)）：
1. 【轨迹采样】用 π_{θ_old} 并行采样 N_collect = 2048 步数据 D_k，缓存旧分布参数。
2. 【策略评估】
   - REINFORCE：反向递推蒙特卡洛回报 G_t（无 Critic）。
   - VPG / TRPO / PPO：按 terminated/truncated 掩码计算 GAE(γ,λ) 优势 Â_t 与回报 R̂_t。
3. 【策略改进（三者核心分歧）】
   - PG (VPG)：对 -mean(log π_θ(a_t|s_t) · Â_t) 执行 1 步全批 Adam 更新；再对 Critic 做多轮 MSE 拟合。
   - TRPO：
       (a) 全批计算代理损失梯度 g 与解析 KL 一阶图梯度；
       (b) 用 10 步 FVP-CG 求解自然梯度方向 s ≈ (F + λ_damp I)^{-1} g 与全步长 β·s；
       (c) 回溯线搜索验证 exact_kl ≤ δ 且代理目标严格下降，失败则回滚参数；
       (d) 对 Critic 做多轮小批量 MSE 拟合。
   - PPO-Clip：
       (a) 重复 K 轮，每轮打乱 D_k 切分为大小 M 的小批量；
       (b) 计算概率比 r_t、截断损失 -L^CLIP、价值损失 L^VF 与熵奖励 S，执行 Adam + 梯度裁剪；
       (c) 全程记录批内逐轮精确 KL、Schulman k3 近似 KL 与 clip_fraction。
4. 【统一监控与评估】在整批 D_k 上用同一公式 (22) 计算更新后精确 KL D_KL(π_old || π_new)；
   每 10,240 步冻结 obs_rms 在独立评估环境测 10 回合；训练结束做 20 回合确定性+随机独立评估。
```

---

## 6. 三算法核心公式与代码位置逐行核对总表

本组复用开源框架 **Tianshou 2.1.0** 的环境封装（`DummyVectorEnv`, `VectorEnvNormObs`）、数据采集器（`Collector`）、缓冲区（`VectorReplayBuffer`）与 GAE 底层计算（`compute_episodic_return`）；在此基础上**实质性重写了 PPO-Clip 核心更新模块**（`algorithms/custom_ppo.py`），**统一实现了含同口径精确 KL 监测的 PG 模块**（`algorithms/custom_pg.py`），并**增强且修正了 Tianshou 原生 TRPO 的两处代码隐患**（`algorithms/custom_trpo.py`：补齐除零数值防护、修复线搜索全失败回滚后仍错误记录被拒候选 KL 的 Bug）。

| 算法 | 对应公式编号与数学含义 | 本组实现文件与精确行号 | 原生 Tianshou 2.1.0 参考位置 | 核对结论与实质性修改说明 |
| :--- | :--- | :--- | :--- | :--- |
| **PG** (`REINFORCE`) | 式 `(7)` 蒙特卡洛回报 $G_t$ 与策略梯度 | `algorithms/custom_pg.py` L238–L284 | `tianshou/.../reinforce.py` L295–L380 | 复用 `DiscountedReturnComputation`，新增旧分布参数缓存与精确 KL 计算 |
| **PG** (`VPG`) | 式 `(10)`–`(12)` 价值基线、GAE 与单步全批更新 | `algorithms/custom_pg.py` L127–L202 | `tianshou/.../a2c.py` L137–L153, L258–L273 | 严格单步全批更新 Actor，Critic 统一采用 10 轮 64 批大小 Adam 拟合 |
| **TRPO** | 式 `(14)`/`(16)` 代理目标与一阶梯度 $g$ | `algorithms/custom_trpo.py` L152–L160 | `tianshou/.../trpo.py` L135–L141 | 全批计算重要性采样比 `ratio` 与展平策略梯度 `flat_grads` |
| **TRPO** | 式 `(17)`–`(18)` 二阶 KL 近似、FVP 与 10 步 CG | `algorithms/custom_trpo.py` L117–L140, L162–L179 | `tianshou/.../npg.py` L195–L224; `trpo.py` L144–L160 | 补齐 `pdotz <= 1e-12` 与 `s_f_s <= 1e-12` 正定/除零数值保护 |
| **TRPO** | 式 `(16)` 回溯线搜索校验 $\bar{D}_{\text{KL}} \le \delta$ | `algorithms/custom_trpo.py` L181–L225 | `tianshou/.../trpo.py` L167–L192 | **修复原生 Bug**：回溯全失败回滚参数后，实际 KL 正确置 `0.0` 并记录接受率与回溯次数 |
| **PPO** (`CustomPPO`) | 式 `(10)`–`(11)` GAE 优势与旧分布参数缓存 | `algorithms/custom_ppo.py` L172–L216 | `tianshou/.../ppo.py` L146–L162 | **实质重写**：原生仅存 `logp_old`，本组同时缓存 `(old_loc, old_scale)` 以支持精确 KL |
| **PPO** (`CustomPPO`) | 式 `(19)`–`(20)` 概率比 $r_t(\theta)$ 与截断代理损失 | `algorithms/custom_ppo.py` L221–L256 | `tianshou/.../ppo.py` L187–L196 | **实质重写**：拆分为独立可单测函数，增加 `log_ratio` 溢出防护、`clip_fraction` 与 `ratio_max_dev` |
| **PPO** (`CustomPPO`) | 式 `(21)` 价值损失、熵项与联合总损失 | `algorithms/custom_ppo.py` L258–L278, L371–L382 | `tianshou/.../ppo.py` L198–L211 | 支持无截断 MSE 与独立 `value_clip_eps` 的 Value Clip |
| **PPO** (`CustomPPO`) | 式 `(22)` 精确解析 KL、k3/k1 近似 KL 与批内 KL 轨迹 | `algorithms/custom_ppo.py` L280–L307, L425–L456 | 原生 `ppo.py` **完全缺失** | **新增核心诊断**：与 TRPO 同口径计算精确解析 KL，并记录 $k=1\to K$ 逐轮 KL 漂移 |
| **全三算法** | 公式-代码一致性自动单元测试 | `tests/test_ppo_math.py`<br>`tests/test_pg_trpo_math.py` | — | 已全部通过：验证截断分段零梯度、闭式高斯 KL、TRPO 100% 满足 KL $\le \delta$ 及 PPO 多轮 KL 越界 |
