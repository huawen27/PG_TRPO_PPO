# 选题二（PPO 部分）：近端策略优化（PPO-Clip）的理论推导、机制辨析与代码核对

> 本文档严格对应《2026 秋-最优化课程大作业任务书》选题二中的 **任务 4（推导 PPO）** 与 **任务 5（代码核对与实验分析）**，并保持与同组 PG、TRPO 成员完全一致的 MDP 数学符号体系，可直接用于整合至《计算机学报》中文论文模板正文及答辩 PPT。

---

## 1. 统一 MDP 建模与优化问题性质

考虑无限时域折扣马尔可夫决策过程（Markov Decision Process, MDP）：
$$\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, r, \gamma, \rho_0)$$
其中：
- $\mathcal{S} \subseteq \mathbb{R}^{d_s}$ 为状态空间，$\mathcal{A} \subseteq \mathbb{R}^{d_a}$（连续控制如 MuJoCo）或有限离散集合（如 Atari）为动作空间；
- $P(s' \mid s, a)$ 为状态转移概率核，$\rho_0(s_0)$ 为初始状态分布；
- $r(s, a) \in \mathbb{R}$ 为即时奖励函数，$\gamma \in [0, 1)$ 为折扣因子；
- $\pi_\theta(a \mid s)$ 为由神经网络参数 $\theta \in \mathbb{R}^{p_\theta}$ 参数化的随机策略（在连续 MuJoCo 任务中采用对角高斯策略 $\pi_\theta(a \mid s) = \mathcal{N}(a \mid \mu_\theta(s), \operatorname{diag}(\sigma_\theta^2))$），$V_\phi(s)$ 为由参数 $\phi \in \mathbb{R}^{p_\phi}$ 参数化的状态价值函数。

策略优化的目标是最大化期望折扣累积回报：
$$\max_{\theta \in \mathbb{R}^{p_\theta}} \; J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_{t=0}^{\infty} \gamma^t r(s_t, a_t)\right] = \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta(\cdot|s)}[r(s, a)]$$
其中轨迹分布为 $p_\theta(\tau) = \rho_0(s_0)\prod_{t=0}^{\infty} \pi_\theta(a_t \mid s_t) P(s_{t+1} \mid s_t, a_t)$，归一化折扣状态访问分布为 $d^{\pi_\theta}(s) = (1-\gamma)\sum_{t=0}^\infty \gamma^t \mathbb{P}(s_t = s \mid \pi_\theta)$。

### 1.1 轨迹采样、策略评估与策略改进的区分

在 Actor-Critic 框架（以及 PPO 的每一次外层迭代 $k$）中，优化过程明确解耦为三个阶段：
1. **轨迹采样（Trajectory Sampling / Rollout Collection）**：冻结当前策略 $\pi_{\theta_{\text{old}}}$，与环境并行交互采集固定步数 $N_{\text{collect}}$（如 $2048$ 步）的转移样本 $\mathcal{D}_k = \{(s_t, a_t, r_t, s_{t+1}, d_t^{\text{term}}, d_t^{\text{trunc}})\}_{t=1}^{N_{\text{collect}}}$，同时缓存旧策略对数概率 $\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)$ 与旧分布参数。
2. **策略评估（Policy Evaluation）**：利用当前价值网络 $V_{\phi_{\text{old}}}$ 与采样数据计算广义优势估计 $\hat{A}_t^{\text{GAE}}$ 与回归目标回报 $\hat{R}_t$，并通过最小化价值损失 $L^{\text{VF}}(\phi)$ 逼近 $V^{\pi_{\theta_{\text{old}}}}(s)$。
3. **策略改进（Policy Improvement）**：固定 $\hat{A}_t$ 与 $\pi_{\theta_{\text{old}}}$，在离线代理目标 $L^{\text{CLIP}}(\theta)$ 上对策略参数 $\theta$ 执行 $K$ 轮小批量一阶随机梯度上升，得到新策略 $\pi_{\theta_{\text{new}}}$。

### 1.2 优化问题的数学性质

- **非凸性**：策略由深度神经网络参数化且状态访问分布 $d^{\pi_\theta}$ 隐式依赖于 $\theta$，$J(\theta)$ 与代理目标 $L^{\text{CLIP}}(\theta)$ 均为高度非凸函数，只能寻求局部最优或驻点。
- **随机性**：目标函数的期望无法解析求解，必须通过有限采样轨迹的蒙特卡洛/自举估计构成随机梯度，存在显著的偏差-方差权衡。
- **分段可微性（非光滑拐点）**：PPO-Clip 引入 $\min(\cdot, \operatorname{clip}(\cdot))$ 算子，使代理目标关于概率比 $r_t(\theta)$ 在 $r_t(\theta) = 1 \pm \epsilon$ 处连续但不可微（存在折点/次梯度），在实际反向传播中由自动微分的分段导数（越界侧导数为 $0$）处理。

---

## 2. PPO-Clip 的理论推导

### 2.1 从 TRPO 代理目标到 PPO 的动机

由性能差异引理（Kakade & Langford, 2002），新旧策略的期望回报差满足：
$$J(\theta) - J(\theta_{\text{old}}) = \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta(\cdot|s)}\!\left[A^{\pi_{\theta_{\text{old}}}}(s, a)\right]$$
用旧策略的状态访问分布 $d^{\pi_{\theta_{\text{old}}}}$ 近似 $d^{\pi_\theta}$ 并应用重要性采样，得到保守策略迭代（Conservative Policy Iteration, CPI）代理目标（Schulman et al., 2015）：
$$L^{\text{CPI}}(\theta) = \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}\hat{A}_t\right] = \hat{\mathbb{E}}_t\!\left[r_t(\theta)\hat{A}_t\right]$$
其中**新旧策略概率比（importance sampling ratio）**定义为：
$$r_t(\theta) \triangleq \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} = \exp\!\Big(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)\Big) \tag{Eq. Ratio}$$
显然当 $\theta = \theta_{\text{old}}$ 时，$r_t(\theta_{\text{old}}) \equiv 1$ 且 $\nabla_\theta L^{\text{CPI}}(\theta)\big|_{\theta=\theta_{\text{old}}} = \hat{\mathbb{E}}_t[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\hat{A}_t]$，与普通策略梯度完全一致。

然而，若直接无约束地多步最大化 $L^{\text{CPI}}(\theta)$，策略参数 $\theta$ 会在单批样本上发生过度更新（over-stepping），导致 $d^{\pi_\theta}$ 严重偏离 $d^{\pi_{\theta_{\text{old}}}}$，代理近似失效并引发策略崩溃。TRPO 通过显式二阶 KL 信赖域约束 $\hat{\mathbb{E}}_t[D_{\text{KL}}(\pi_{\theta_{\text{old}}}(\cdot|s_t)\|\pi_\theta(\cdot|s_t))] \le \delta$、Fisher 矩阵-向量积（FVP）、共轭梯度法（CG）与回溯线搜索控制步长，但存在二阶实现复杂、计算开销高、难以支持共享主干网络或大规模并行更新等问题。

### 2.2 截断代理目标（PPO-Clip Objective）

Schulman 等（2017）提出 **PPO-Clip**，仅用一阶优化即可近似实现保守更新：
$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t\!\left[\min\!\Big(r_t(\theta)\hat{A}_t,\; \operatorname{clip}\!\big(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t\Big)\right] \tag{Eq. PPO-Clip}$$
其中 $\epsilon \in (0, 1)$ 为截断超参数（典型默认值为 $\epsilon = 0.2$），$\operatorname{clip}(r, 1-\epsilon, 1+\epsilon) = \min(\max(r, 1-\epsilon), 1+\epsilon)$。

#### 分段机理分析

对单条样本 $t$ 记 $f_t(r) = \min\big(r \hat{A}_t,\; \operatorname{clip}(r, 1-\epsilon, 1+\epsilon)\hat{A}_t\big)$，按优势符号分两种情形讨论：

1. **正优势情形（$\hat{A}_t > 0$，动作优于基线，应提高其概率）**：
   $$f_t(r) = \begin{cases} r\,\hat{A}_t, & r \le 1 + \epsilon \\ (1 + \epsilon)\hat{A}_t, & r > 1 + \epsilon \end{cases}$$
   - 当 $r_t(\theta) > 1+\epsilon$ 时，目标函数被**平顶截断**为常数 $(1+\epsilon)\hat{A}_t$，梯度 $\nabla_\theta f_t = 0$，移除了继续放大 $r_t(\theta)$ 的优化激励；
   - 当 $r_t(\theta) < 1-\epsilon$ 时，由于取 $\min$，目标保持为更小的 $r_t(\theta)\hat{A}_t$（而非被抬升至 $(1-\epsilon)\hat{A}_t$），**保留梯度**以将策略拉回正确方向。

2. **负优势情形（$\hat{A}_t < 0$，动作劣于基线，应降低其概率）**：
   $$f_t(r) = \begin{cases} (1 - \epsilon)\hat{A}_t, & r < 1 - \epsilon \\ r\,\hat{A}_t, & r \ge 1 - \epsilon \end{cases}$$
   - 当 $r_t(\theta) < 1-\epsilon$ 时，目标被截断为常数 $(1-\epsilon)\hat{A}_t$，梯度 $\nabla_\theta f_t = 0$，防止对单批负优势样本过度压低概率；
   - 当 $r_t(\theta) > 1+\epsilon$ 时，取 $\min$ 后目标为更负的 $r_t(\theta)\hat{A}_t$，**保留惩罚梯度**以修正错误增大的劣质动作概率。

3. **悲观下界性质**：对任意 $r_t(\theta) > 0$ 与 $\hat{A}_t \in \mathbb{R}$，恒有：
   $$L^{\text{CLIP}}(\theta) \le L^{\text{CPI}}(\theta)$$
   即 $L^{\text{CLIP}}$ 是无约束代理目标 $L^{\text{CPI}}$ 的**悲观下界（pessimistic bound）**：它仅在策略朝“使目标变好”的方向偏离 $[1-\epsilon, 1+\epsilon]$ 时屏蔽梯度，而在朝“使目标变差”的方向偏离时保留惩罚。

> **注（与双截断 Dual-Clip 及 PPO-Penalty 的联系）**：当 $\hat{A}_t < 0$ 且 $r_t(\theta) \gg 1$ 时，$r_t(\theta)\hat{A}_t$ 可能产生极大负值与梯度方差，Ye 等（2020）提出 Dual-Clip 在负优势时增加下限 $c\hat{A}_t$（$c>1$）；Schulman 等（2017）亦提出自适应 KL 罚项版 PPO-Penalty，但经验上 PPO-Clip 更简洁稳定，是本文的主实现。

### 2.3 多轮小批量更新（Multi-Epoch Mini-Batch Updates）

普通策略梯度（PG）每次采样后仅能执行 $1$ 次梯度更新（否则重要性采样失配导致崩溃），样本效率低下。PPO-Clip 在同一批轨迹 $\mathcal{D}_k$（共 $N_{\text{collect}}$ 步）上：
1. 预先计算并冻结 $\hat{A}_t$、$\hat{R}_t$ 与 $\log\pi_{\theta_{\text{old}}}(a_t \mid s_t)$；
2. 重复 $K$ 轮（epochs，如 $K=10$），每轮将样本随机打乱并划分为若干大小为 $M$（如 $M=64$）的小批量（mini-batches），每轮共执行 $\lceil N_{\text{collect}} / M \rceil$ 次 Adam 更新（总计 $K \cdot \lceil N_{\text{collect}} / M \rceil$ 步）；
3. 第 $1$ 轮第 $1$ 步时 $r_t(\theta) = 1$；随着小批量迭代推进，$r_t(\theta)$ 逐步偏离 $1$，越界样本的梯度被截断屏蔽，从而允许对同一批 on-policy 数据进行多轮复用，显著提升样本效率。

然而，**$K$ 并非越大越好**：当 $K$ 过大时，即使多数样本已触发截断，剩余未截断样本与 Adam 动量仍会持续推动共享参数偏离 $\theta_{\text{old}}$，导致离线分布漂移与策略退化（详见第 3 节理论分析与第 4 节消融实验）。

### 2.4 优势估计（GAE）、价值损失与熵正则项

在 Actor-Critic 联合（或同步）优化中，PPO-Clip 的总最小化损失函数写作：
$$\mathcal{L}(\theta, \phi) = -L^{\text{CLIP}}(\theta) + c_1 L^{\text{VF}}(\phi) - c_2 \hat{\mathbb{E}}_t\!\big[S[\pi_\theta](s_t)\big] \tag{Eq. Total Loss}$$
其中 $c_1 \ge 0$（`vf_coef`，默认 $0.5$）为价值损失权重，$c_2 \ge 0$（`ent_coef`）为熵正则权重。各分量详述如下：

#### （1）广义优势估计（GAE($\gamma, \lambda$)）

定义单步时序差分（TD）残差：
$$\delta_t = r_t + \gamma V_{\phi_{\text{old}}}(s_{t+1})\cdot (1 - d_t^{\text{term}}) - V_{\phi_{\text{old}}}(s_t) \tag{Eq. TD-Error}$$
> **关键实现细节（终止与截断区分）**：在 Gymnasium 中需严格区分环境真实终止 `terminated`（$d_t^{\text{term}}=1$，后继价值必须置零）与时间步上限截断 `truncated`（$d_t^{\text{trunc}}=1, d_t^{\text{term}}=0$，后继状态 $s_{t+1}$ 仍有非零未来价值，必须保留自举项 $\gamma V(s_{t+1})$）。Tianshou 通过 `Algorithm.value_mask()` 实现了该区分。

GAE($\gamma, \lambda$) 对 $k$-步优势估计进行指数加权平均（Schulman et al., 2016）：
$$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-t-1} (\gamma\lambda)^l \delta_{t+l} = \delta_t + (\gamma\lambda)(1 - d_t^{\text{done}})\hat{A}_{t+1}^{\text{GAE}} \tag{Eq. GAE}$$
对应的 Critic 回归目标为 $\text{TD}(\lambda)$ 回报：
$$\hat{R}_t = \hat{A}_t^{\text{GAE}} + V_{\phi_{\text{old}}}(s_t) \tag{Eq. Return Target}$$
- **偏差-方差权衡**：$\lambda = 0$ 退化为单步 TD 误差 $\delta_t$（低方差、依赖 $V_\phi$ 精度因而有偏）；$\lambda = 1$ 退化为蒙特卡洛优势 $\sum_{l}\gamma^l r_{t+l} - V(s_t)$（无偏但高方差）；取 $\lambda = 0.95$ 在连续控制任务中取得良好折中。
- **小批量优势标准化**：为稳定梯度尺度，每个 mini-batch 内执行 $\tilde{A}_t = (\hat{A}_t - \bar{A}_M)/(\sigma_{A,M} + 10^{-8})$（仅改变尺度与平移，不改变核心优势排序，但需注意平移会对零均值动作产生微小偏差）。

#### （2）价值函数损失（Value Function Loss）

标准均方误差价值损失为：
$$L^{\text{VF}}(\phi) = \hat{\mathbb{E}}_t\!\left[\big(V_\phi(s_t) - \hat{R}_t\big)^2\right] \tag{Eq. Value Loss}$$
（当 `vf_coef = 0.5` 时，$c_1 L^{\text{VF}} = \frac{1}{2}\hat{\mathbb{E}}_t[(V_\phi(s_t)-\hat{R}_t)^2]$）。部分实现亦采用价值截断（Value Clipping）：
$$L^{\text{VF-clip}}(\phi) = \hat{\mathbb{E}}_t\!\left[\max\!\Big((V_\phi(s_t)-\hat{R}_t)^2,\; \big(V_{\text{clip}}(s_t)-\hat{R}_t\big)^2\Big)\right]$$
其中 $V_{\text{clip}}(s_t) = V_{\phi_{\text{old}}}(s_t) + \operatorname{clip}(V_\phi(s_t)-V_{\phi_{\text{old}}}(s_t), -\epsilon_v, \epsilon_v)$。已有消融研究（Engstrom et al., 2020; Andrychowicz et al., 2021）表明价值截断效果高度依赖奖励尺度且并非总能带来增益，故本文默认采用无截断 MSE（并在代码中保留 `--value-clip` 开关便于对比）。

#### （3）策略熵正则项（Entropy Bonus）

策略在状态 $s_t$ 下的香农熵（或连续分布的微分熵）定义为：
$$S[\pi_\theta](s_t) = \mathcal{H}\big(\pi_\theta(\cdot \mid s_t)\big) = -\mathbb{E}_{a \sim \pi_\theta(\cdot|s_t)}[\log \pi_\theta(a \mid s_t)] \tag{Eq. Entropy}$$
- 对 $d_a$ 维独立对角高斯策略 $\mathcal{N}(\mu_\theta(s), \operatorname{diag}(\sigma_\theta^2))$，微分熵有闭式解：
  $$S[\pi_\theta](s) = \sum_{j=1}^{d_a} \left(\frac{1}{2}\ln(2\pi e) + \ln \sigma_{\theta,j}\right)$$
- 对离散分类策略 $\operatorname{Categorical}(p_\theta(s))$：$S[\pi_\theta](s) = -\sum_{a} p_\theta(a|s)\log p_\theta(a|s)$。

在总损失中减去 $c_2 \hat{\mathbb{E}}_t[S[\pi_\theta](s_t)]$ 等价于最大化熵，可防止探索过早坍塌（尤其在离散动作任务中常用 $c_2 = 0.01$）。在连续 MuJoCo 任务中，由于高斯策略自带显式方差参数 $\sigma_\theta$，过大的 $c_2$ 反而会抑制方差收敛并降低最终控制精度，故标准 MuJoCo PPO（Schulman et al., 2017; CleanRL; Tianshou）通常设置 $c_2 = 0.0$。

---

## 3. 核心机理辨析：PPO 截断机制 vs TRPO 显式 KL 约束

> **核心结论（严禁混淆）**：PPO-Clip 的比率截断机制**仅是一种启发式的一阶软约束**，**不能严格保证策略更新前后的 KL 散度满足任意预设上界**（即不能表述为“PPO 截断严格保证 $D_{\text{KL}}(\pi_{\theta_{\text{old}}} \| \pi_\theta) \le \delta$”）。

### 3.1 为什么 PPO-Clip 不能严格保证 KL 上界？（四重数学与优化原因）

1. **梯度置零 $\neq$ 硬边界壁垒（Zero Gradient Is Not a Barrier）**：
   截断操作仅在 $|r_t(\theta)-1| > \epsilon$（且沿有利方向）时将该样本的梯度置零，而不会在边界处施加无穷大的惩罚力或回拉项。因此，一旦某条样本越过 $1 \pm \epsilon$，截断机制对其“放任自流”，不再阻止参数进一步远离。
2. **共享参数耦合与小批量交替推进（Cross-Sample Parameter Coupling）**：
   神经网络参数 $\theta$ 在所有状态 $s \in \mathcal{S}$ 之间共享。在小批量 $m$ 中，尚未触发截断的样本（$|r_t-1| \le \epsilon$）仍产生非零梯度并更新 $\theta$；这一更新会连带改变其他状态 $s'$ 上的输出分布，把原本已接近或越过边界的样本推向更远的区域（使 $r_{t'}(\theta) \gg 1+\epsilon$ 或 $\ll 1-\epsilon$）。
3. **优化器动量与自适应步长的惯性越界（Adam Momentum Overshoot）**：
   PPO 普遍采用一阶动量优化器 Adam。即使当前 mini-batch 的梯度幅值很小或部分被截断，历史梯度一阶矩 $m_t$ 与二阶矩缩放 $1/\sqrt{\hat{v}_t}$ 仍会使参数沿原方向继续“惯性滑行”，经过 $K$ 轮多步累加后造成显著的策略漂移。
4. **单点动作概率比 $\neq$ 全分布 KL 散度积分（Pointwise Ratio vs Distribution Divergence）**：
   概率比 $r_t(\theta) = \pi_\theta(a_t|s_t)/\pi_{\theta_{\text{old}}}(a_t|s_t)$ 仅在**实际采样到的单个动作 $a_t$** 处计算，而精确 KL 散度
   $$D_{\text{KL}}\big(\pi_{\theta_{\text{old}}}(\cdot|s_t) \,\|\, \pi_\theta(\cdot|s_t)\big) = \int_{\mathcal{A}} \pi_{\theta_{\text{old}}}(a|s_t)\log\frac{\pi_{\theta_{\text{old}}}(a|s_t)}{\pi_\theta(a|s_t)}\,\mathrm{d}a$$
   是对整个动作空间 $\mathcal{A}$ 的积分。对连续高斯策略而言，即使在采样动作 $a_t$ 附近 $r_t(\theta) \approx 1$，均值 $\mu_\theta(s_t)$ 与标准差 $\sigma_\theta$ 的联合变化仍可能导致分布整体 KL 散度显著增大（对角高斯精确 KL 为 $\frac{1}{2}\sum_j \big[\frac{\sigma_{\text{old},j}^2 + (\mu_{\text{old},j}-\mu_j)^2}{\sigma_j^2} - 1 + 2\ln\frac{\sigma_j}{\sigma_{\text{old},j}}\big]$）。

### 3.2 与 TRPO 显式 KL 约束的系统对比

| 维度 | 普通策略梯度（PG / REINFORCE） | 信赖域策略优化（TRPO） | 近端策略优化（PPO-Clip） |
| :--- | :--- | :--- | :--- |
| **策略更新目标** | $\max_\theta \hat{\mathbb{E}}_t[\log \pi_\theta(a_t\|s_t) G_t]$（或 $\hat{A}_t$） | $\max_\theta \hat{\mathbb{E}}_t[r_t(\theta)\hat{A}_t]$ | $\max_\theta \hat{\mathbb{E}}_t[\min(r_t\hat{A}_t, \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t)]$ |
| **更新幅度控制方式** | 仅靠固定/衰减学习率 $\alpha$，对参数尺度高度敏感 | 显式二阶 KL 信赖域约束 $\bar{D}_{\text{KL}}(\theta_{\text{old}}, \theta) \le \delta$ + 回溯线搜索 | 一阶概率比截断 $[1-\epsilon, 1+\epsilon]$ + 学习率/梯度裁剪（软控制） |
| **求解步骤与阶数** | 单步一阶随机梯度上升（SGD/Adam） | 一阶目标近似 + 二阶 KL 近似（Fisher-向量积 + 共轭梯度法 CG）+ 回溯线搜索 | 同批数据上执行 $K$ 轮随机小批量一阶 Adam 更新 |
| **KL 约束保证强度** | 无任何 KL 约束 | **显式保证采样平均 KL** $\hat{\mathbb{E}}_s[D_{\text{KL}}] \le \delta$（注：仍非理论上的 $\max_s D_{\text{KL}} \le \delta$） | **不严格保证 KL 上界**；实际 KL 受 $\epsilon, K, \alpha$ 共同影响，可突破 $\delta$ |
| **同批数据复用能力** | 仅 $1$ 次更新（纯 on-policy） | 策略每批仅 $1$ 次大步更新（Critic 可多轮拟合） | 策略与价值均支持 $K$ 轮小批量复用（典型 $K=5\sim 10$） |
| **单次更新计算复杂度** | 最低（1 次前向/反向） | 高（$n_{\text{CG}}$ 次二阶 Hessian-向量积 + 最多 $m$ 次全批线搜索） | 适中（$K$ 轮一阶小批量前向/反向，易并行与共享网络） |
| **典型失效模式** | 高方差、步长稍大即崩溃、样本效率低 | 线搜索失败（步长退化为 0）、小批量下 Fisher 估计噪声大、难扩展至共享架构 | $\epsilon$ 或 $K$ 过大时实际 KL 飙升导致策略震荡/退化；$\epsilon$ 或 $K$ 过小导致更新保守收敛慢 |

---

## 4. PPO-Clip 算法伪代码（含精确 KL 监控）

```text
算法 1：基于 Tianshou 2.1.0 重写的 PPO-Clip（含精确 KL 与优化诊断）
输入：初始策略参数 θ_0、价值参数 φ_0；总步数 T_total；单次采样步数 N_collect；
      小批量大小 M；批内更新轮数 K；截断系数 ε；折扣因子 γ；GAE 参数 λ；
      初始学习率 α_0（线性衰减）；损失权重 c_1, c_2；最大梯度范数 g_max。
1: for 迭代 k = 1, 2, ..., ceil(T_total / N_collect) do
2:     用当前策略 π_{θ_{k-1}} 在并行环境中采样 N_collect 步转移数据 D_k
3:     【策略评估预处理 _preprocess_batch】
4:     用 V_{φ_{k-1}} 计算 V(s_t), V(s_{t+1})，按 terminated/truncated 区分掩码
5:     计算 TD 残差 δ_t，反向递推得到 GAE 优势 Â_t 与目标回报 R̂_t = Â_t + V_{φ_{k-1}}(s_t)
6:     缓存旧对数概率 log π_{θ_old}(a_t|s_t) 及旧分布参数 (μ_old, σ_old)（或 logits_old）
7:     【多轮小批量更新 _update_with_batch】
8:     for epoch e = 1, ..., K do
9:         将 D_k 随机打乱并划分为大小 M 的小批量 B
10:        for 每个小批量 B do
11:            对 B 内 Â_t 执行均值-标准差标准化
12:            前向计算新分布 π_θ(·|s_t) 与 log π_θ(a_t|s_t)
13:            计算概率比 r_t(θ) = exp(log π_θ(a_t|s_t) - log π_{θ_old}(a_t|s_t))
14:            计算截断策略损失 L_actor = -mean(min(r_t Â_t, clip(r_t, 1-ε, 1+ε) Â_t))
15:            计算价值损失 L_vf = mean((V_φ(s_t) - R̂_t)^2) 与熵奖励 S = mean(H(π_θ(·|s_t)))
16:            总损失 L = L_actor + c_1 * L_vf - c_2 * S
17:            （无梯度）计算精确解析 KL D_KL(π_old || π_θ)、经验 k3 KL 及截断比例 clip_frac
18:            反向传播，对梯度执行 L2 范数裁剪（≤ g_max），由 Adam 更新 (θ, φ)
19:        end for
20:        记录第 e 轮平均精确 KL（形成批内 KL 漂移轨迹）
21:    end for
22:    （无梯度）在整批 D_k 上计算更新后总精确 KL：D_KL(π_{θ_old} || π_{θ_k})
23:    按线性调度器衰减学习率 α_k
24:    每间隔 eval_interval 步，冻结观测归一化统计量并在独立评估环境上测试 10 回合
25: end for
26: 在独立评估环境上使用确定性与随机两种动作规则各评估 20 回合，输出最终报告
```

---

## 5. 公式与代码逐一核对（含 PG / TRPO / PPO 三算法对照）

为满足任务书“**至少自行实现或实质性修改一个策略更新模块，并逐一核对三种算法的更新代码与公式**”的要求，本部分基于 **Tianshou 2.1.0**，实质性重写了 PPO 的核心策略更新模块 [`ppo_project/algorithms/custom_ppo.py`](../algorithms/custom_ppo.py)（直接继承基类 `ActorCriticOnPolicyAlgorithm`，未调用 Tianshou 原生 `PPO._update_with_batch`），并与 Tianshou 2.1.0 中的 `Reinforce`（PG）和 `TRPO` 源码进行逐公式核对。

### 5.1 本组重写的 `CustomPPO` 相对 Tianshou 原生 `PPO` 的实质性修改

| 修改点 | Tianshou 2.1.0 原生 `PPO` (`ppo.py`) | 本组重写 `CustomPPO` (`algorithms/custom_ppo.py`) |
| :--- | :--- | :--- |
| 旧分布参数缓存 | 仅缓存标量 `logp_old`（L157–L161），无法计算精确 KL | 在 `_preprocess_batch`（L196–L215）同时缓存 `logp_old` 与完整旧分布参数 `(old_loc, old_scale)` / `old_logits` |
| 精确与经验 KL 监控 | **无任何 KL 统计** | 在 `_compute_kl_diagnostics`（L280–L307）与全批更新后（L439–L456）同时计算**精确解析 KL** `kl_divergence(old_dist, new_dist)`、Schulman 无偏非负 **k3 近似 KL** 与 **k1 对数比 KL** |
| 截断与优化诊断 | 仅记录 4 项 loss | 新增 `clip_fraction`、`ratio_max_dev`、`explained_variance`、裁剪前梯度范数 `grad_norm` 及**批内逐轮 KL 轨迹** `last_epoch_exact_kl` |
| 数值安全与解耦结构 | 全部逻辑耦合在单个方法内，未对 `log_ratio` 做溢出防护 | 拆分为 `_compute_actor_clip_loss` / `_compute_critic_loss` / `_compute_kl_diagnostics` 三个可单测模块，对 `log_ratio` 加 $[-20, 20]$ 溢出保护，支持独立 `value_clip_eps` 与可选 `target_kl` 早停 |
| 数学一致性单元测试 | 无对应公式审计测试 | 编写 [`tests/test_ppo_math.py`](../tests/test_ppo_math.py) 自动验证分段损失/零梯度屏蔽、对角高斯闭式 KL 及多轮更新 KL 越界现象 |

### 5.2 三种算法核心公式与代码位置逐行核对表

| 算法 | 核心公式 | 代码文件与精确行号 | 核对结论与实现细节说明 |
| :--- | :--- | :--- | :--- |
| **PG** (`Reinforce`) | 蒙特卡洛折扣回报 $G_t = \sum_{i=t}^T \gamma^{i-t} r_i$ | `tianshou/.../reinforce.py` L295–L312 (`add_discounted_returns`) | 令 `gae_lambda=1.0` 计算 MC 回报，可选运行均值/方差标准化 |
| **PG** (`Reinforce`) | 策略梯度损失 $-\hat{\mathbb{E}}_t[\log \pi_\theta(a_t\|s_t) G_t]$ | `tianshou/.../reinforce.py` L373–L379 (`_update_with_batch`) | 直接对 `-(log_prob * ret).mean()` 执行一阶反向传播，无截断也无 KL 约束 |
| **TRPO** | 代理目标 $L(\theta) = \hat{\mathbb{E}}_t[r_t(\theta)\hat{A}_t]$ 与梯度 $g$ | `tianshou/.../trpo.py` L135–L141 | 计算 `ratio = exp(logp - logp_old)` 与一阶梯度 `flat_grads` |
| **TRPO** | 自然梯度方向 $s \approx F^{-1}g$（共轭梯度 CG + FVP） | `tianshou/.../trpo.py` L144–L150 | 对解析 `kl = kl_divergence(old_dist, dist).mean()` 求二阶图梯度，调用 `_conjugate_gradients(..., nsteps=10)` |
| **TRPO** | 信赖域最大步长 $\beta = \sqrt{\frac{2\delta}{s^\top F s}}$ | `tianshou/.../trpo.py` L153–L160 | 使用 Fisher-向量积 `_MVP(s, flat_kl_grad)` 求解二阶约束边界步长 |
| **TRPO** | 回溯线搜索检验 $\bar{D}_{\text{KL}} < \delta$ 且代理目标改进 | `tianshou/.../trpo.py` L167–L191 | 最多回溯 `max_backtracks` 次，按 `backtrack_coeff` 衰减步长；若全部失败则回滚参数（步长置 $0$） |
| **PPO** (`CustomPPO`) | GAE($\gamma, \lambda$) 优势 $\hat{A}_t$ 与 $\text{TD}(\lambda)$ 回报 $\hat{R}_t$ | `algorithms/custom_ppo.py` L193（调用 `a2c.py` L137–L152） | 结合 `value_mask` 区分 `terminated` 与 `truncated`，正确保留时间上限自举值 |
| **PPO** (`CustomPPO`) | 旧策略缓存 $\log \pi_{\theta_{\text{old}}}(a_t\|s_t)$ 与旧分布参数 | `algorithms/custom_ppo.py` L201–L215 | 在 `torch.no_grad()` 下缓存 `logp_old`、`old_dist_p1`、`old_dist_p2` |
| **PPO** (`CustomPPO`) | 概率比 $r_t(\theta) = \exp(\log \pi_\theta - \log \pi_{\theta_{\text{old}}})$ | `algorithms/custom_ppo.py` L237–L239 | 对数域相减后取指数，兼顾数值精度与防上溢 |
| **PPO** (`CustomPPO`) | 截断代理损失 $-L^{\text{CLIP}}(\theta)$ 与 `clip_fraction` | `algorithms/custom_ppo.py` L241–L254 | `surr1 = ratios * adv`、`surr2 = clamp(ratios, 1-eps, 1+eps) * adv`、`clip_loss = -torch.min(surr1, surr2).mean()` |
| **PPO** (`CustomPPO`) | 价值损失 $L^{\text{VF}}(\phi)$（MSE / 可选 Value Clip） | `algorithms/custom_ppo.py` L258–L278 | 默认 `(values - returns).pow(2).mean()`，支持可选 `value_clip` |
| **PPO** (`CustomPPO`) | 策略熵 $S[\pi_\theta]$ 与联合总损失 $\mathcal{L}(\theta, \phi)$ | `algorithms/custom_ppo.py` L379–L382 | `total_loss = clip_loss + self.vf_coef * vf_loss - self.ent_coef * ent_bonus` |
| **PPO** (`CustomPPO`) | 精确解析 KL 与经验 k3/k1 KL 诊断 | `algorithms/custom_ppo.py` L280–L307 & L439–L456 | 用 `kl_divergence(old_dist, new_dist)` 计算批内与更新后精确分布 KL，与 TRPO 同一口径 |
| **PPO** (`CustomPPO`) | 多轮小批量 Adam 更新 + 梯度裁剪 | `algorithms/custom_ppo.py` L341–L434 | 外层 `repeat=K` 轮，内层打乱切分 `batch_size=M`，`clip_grad_norm_` 裁剪梯度后更新 |
