# 训练和采样多组候选

[生成器包](../../modules/generators/__init__.py)处理向量。姿态、深度等变量如何编码，以及哪一个样本代表确定性预测，取决于方法调用方。

| 接口 | 训练信号 | 从初始噪声得到样本 |
| --- | --- | --- |
| [FlowMatching](../../modules/generators/flow_matching/flow_matching.py) | 连续路径上的速度 | 从 0 到 1 积分 |
| [DiffusionProcess](../../modules/generators/diffusion/diffusion_process.py) | 加到干净数据上的噪声 | 逆序执行 DDPM 或 DDIM |
| [Glow](../../modules/generators/glow/glow.py) | 数据通过可逆变换后的对数密度 | 直接执行逆变换 |

## 用两条条件各生成一个样本

从仓库根目录在项目环境运行，无需 checkpoint。这里的 6 和 8 分别为数据维度与条件维度。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from common.modules.generators import create_flow_matching_model

model = create_flow_matching_model(data_dimension=6, context_dimension=8, cond_dropout_prob=0.1)
context = torch.randn(2, 8)
loss_per_sample = model.compute_training_loss(torch.randn(2, 6), context)
loss_per_sample.mean().backward()
model.eval()
with torch.no_grad():
    samples = model.generate_samples(num_samples=2, context=context, num_steps=3, method="euler")
print(loss_per_sample.shape, samples.shape)
```

输出 `(2,)` 和 `(2,6)`。损失已沿数据维平均，批次归约由调用方决定。若每条条件需要三组候选，可把条件改为 `context.repeat_interleave(3, dim=0)`，生成 6 个样本，再恢复成 `(2,3,6)`。要比较求解器，请固定模型、条件和 `initial_noise`，并关闭预测器中的随机行为。

## Flow Matching 如何定义速度

`x0` 表示先验样本，`x1` 表示数据。训练按所选[概率路径](../../modules/generators/flow_matching/paths.py)随机抽取两端之间的时刻，构造位置与时间导数。以直线路径为例，从 2 到 6，四分之一时刻位置是 3，目标速度是 4。换成从 4 到 0，同一时刻也经过 3，速度却是 −4。网络在该处学习条件平均速度。

- `ot` 使用 $x_t = (1-t)\,x_{\text{base}} + t\,x_{\text{data}}$ 和 $u_t = x_{\text{data}} - x_{\text{base}}$。它是每个样本对上的直线条件路径。训练中的两个端点独立抽取，代码没有求解样本分配或全局最优传输耦合。
- `vp` 令 $\text{angle} = \pi t / 2$，使用 $x_t = \cos(\text{angle})\,x_{\text{base}} + \sin(\text{angle})\,x_{\text{data}}$ 和 $u_t = (\pi/2)\bigl(-\sin(\text{angle})\,x_{\text{base}} + \cos(\text{angle})\,x_{\text{data}}\bigr)$。当两个端点独立、零均值且具有相同单位协方差时，$\cos^2 + \sin^2 = 1$ 使路径保持单位协方差。一般数据分布下，路径协方差会随端点统计量而变。
- `stochastic` 使用 $x_t = (1-t)\,x_{\text{base}} + t\,x_{\text{data}} + \sigma(t)\,\epsilon$，其中 $\sigma(t) = 4\sigma_{\max}\,t(1-t) + \sigma_{\min}$。训练必须用同一次 `epsilon` 同时构造位置和 $u_t = x_{\text{data}} - x_{\text{base}} + \sigma'(t)\,\epsilon$，当前组合接口正是这样实现。仅分别调用位置和确定性速度接口不能得到完整随机路径监督。

三种路径都最小化速度均方误差。下式用 D 表示向量维度，实际接口为每个样本保留一项，期望由训练批次估计。

$$
L_{\text{flow}} = \frac{1}{D}\mathbb{E}\!\left[\left\lVert v_\theta(x_t, t, \text{context}) - u_t \right\rVert^2\right]
$$

同一位置可以由不同端点对产生。平方误差的逐点最优解为条件期望  $v^*(x,t,\text{context}) = \mathbb{E}[\,u_t \mid x_t=x,\, t,\, \text{context}\,]$。这个边缘速度满足连续性方程 $\partial_t p_t + \operatorname{div}(p_t\, v^*) = 0$。采样时求解 $\mathrm{d}x/\mathrm{d}t = v_\theta(x,t,\text{context})$，用学习到的速度场近似这条分布演化路径。生成时不再需要训练阶段的成对端点。

`generate_samples` 使用固定步长 `1/num_steps`。`euler`、`heun`、`rk3`、`rk4` 每步分别调用速度网络 1、2、3、4 次。三步 RK4 需要 12 次预测。即使训练采用随机插值，积分中也不再注入该噪声。默认起点从先验采样，指定为先验均值是调用方的选择。

`log_prob` 反向使用 Euler，每步以一个高斯向量估计散度，`method` 不切换这里的求解器。代码以负步长 dt 更新位置，并将 `(-dt) * divergence` 加到累计量，最后与先验对数密度相加。该符号和数值误差需要独立校准，不能将结果当作已验证的精确似然。

## Flow 时间精度

`FlowMatching` 的训练随机时间、正向采样、轨迹和 `log_prob` 反向网格均至少为 FP32。来源为 FP64 时保留 FP64。Euler/Heun/RK3/RK4 的直接步进接口在构造子步之前提升时间。外部已经量化为 FP16/BF16 的时间只能避免后续低精度运算，无法恢复原始时刻。

MLP 保留默认 192 维、`1000t` 和原频率公式。DiT 保留 `2πt` Fourier 公式。两者在局部关闭 autocast 的区域构造至少 FP32 的频率、相位和 sin/cos，然后才把编码转换到时间 MLP 的权重 dtype，学习层仍服从外层 AMP。DiT 从 `num_fourier/max_period` 重建频率，保留 `freqs` buffer 键供旧 state_dict 严格加载，但前向不读取可能已随 `.half()` 量化的 buffer。

时间与状态分别处理精度。采样的先验、初始状态和条件仍沿用原 dtype。训练概率路径中的 `x_t` 和 target velocity 按张量运算自然提升，状态仅在进入速度网络学习层时转换到对应权重 dtype。训练路径和采样仍可求导。低精度训练的随机时间改为直接用 FP32 生成，相同种子也可能产生与直接低精度采样不同的时刻。

载入旧权重后，需单独评估时间精度变化对预测质量的影响。Swarm/Hydra 的 Prepared 速度网络沿用相同时间策略。消费者的监督与几何约定由各方法包负责。

## 扩散如何从噪声估计还原数据

扩散里的 `x_0` 指干净数据，与 Flow 的 `x0` 方向相反。`create_diffusion_model` 可选 `linear`、`cosine`、`sqrt_linear` 或 `sqrt` 调度。以下采用标准高斯。自定义噪声均值与协方差会改变扰动和反向随机项，代码仍沿用原标量反向系数。

扩散先规定从数据到噪声的离散前向过程。令 $\alpha_t = 1 - \beta_t$，$\bar{\alpha}_t = \prod_{s=0}^{t} \alpha_s$，可直接构造任意时刻的样本。

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_{\text{data}} + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \quad \epsilon \sim p_{\text{base}}
$$

此式把多次独立加噪的结果压缩为一次重参数化，所以训练无需逐步执行从 `x_data` 到 `x_t` 的整条链。训练均匀抽取离散时刻 t，以同一次构造使用的噪声为回归目标。

$$
L_{\text{diffusion}} = \frac{1}{D}\mathbb{E}\!\left[\left\lVert \epsilon_\theta(x_t, t, \text{context}) - \epsilon \right\rVert^2\right]
$$

平方误差的逐点最优解是给定 `x_t`、`t` 与 `context` 后噪声的条件期望。对默认标准高斯扰动，固定 `x_data` 时有 $\nabla_{x_t} \log q(x_t \mid x_{\text{data}}) = -\epsilon / \sqrt{1 - \bar{\alpha}_t}$。对隐藏的 `x_data` 求条件平均后，噪声预测与扰动后边缘分布的分数只差同一个已知比例。当前代码仍直接预测 `epsilon`，并没有单独输出分数。

由预测噪声和当前状态可得到干净数据的估计。

$$
\hat{x}_{\text{data}} = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\, \epsilon_\theta}{\sqrt{\bar{\alpha}_t}}
$$

`DDPM` 更新先用 `x_data_hat` 与 `x_t` 组成后验均值，再在非末步加入随机项。首个索引之前取 $\bar{\alpha}_{-1}=1$。

$$
\begin{aligned}
\text{mean}_t &= c_{1,t}\, \hat{x}_{\text{data}} + c_{2,t}\, x_t \\
c_{1,t} &= \frac{\beta_t \sqrt{\bar{\alpha}_{t-1}}}{1 - \bar{\alpha}_t} \\
c_{2,t} &= \frac{(1 - \bar{\alpha}_{t-1})\sqrt{\alpha_t}}{1 - \bar{\alpha}_t} \\
x_{t-1} &= \text{mean}_t + \mathbf{1}[t > 0]\, \sqrt{\beta_t}\, z, \quad z \sim p_{\text{base}}
\end{aligned}
$$

这里的均值系数来自离散后验，但随机项明确使用 $\sqrt{\beta_t}$。实现没有另存或使用通常推导中的后验方差。$t=0$ 时不再加随机噪声，返回当前预测的干净结果。

`DDIM` 复用同一个噪声预测器，但允许从当前索引直接跳到更早索引。令 `a_cur` 和 `a_prev` 分别为两个索引的 `bar_alpha`。每次跳步按下式更新。

$$
\begin{aligned}
\sigma &= \eta \sqrt{\frac{1 - a_{\text{prev}}}{1 - a_{\text{cur}}}\left(1 - \frac{a_{\text{cur}}}{a_{\text{prev}}}\right)} \\
x_{\text{prev}} &= \sqrt{a_{\text{prev}}}\, \hat{x}_{\text{data}} + \sqrt{1 - a_{\text{prev}} - \sigma^2}\, \epsilon_\theta + \sigma\, z
\end{aligned}
$$

$\eta=0$ 时，在初始噪声、条件固定且预测器处于确定性执行状态后，更新是确定性的。增大 `eta` 会重新引入随机性。`step_size` 控制跳过多少离散索引，因此减少网络求值次数，但当前采样序列终止于离散索引 `0`，没有再执行一个通往额外 `-1` 干净端点的更新。

`generate_samples_ddpm` 从提供的噪声遍历全部索引，`clamp_x0_range` 可在计算均值前截断干净数据估计。`generate_samples_ddim` 不执行此截断。以 10 个时刻和 `step_size=3` 为例，选中 9、6、3、0，只执行三次跳步。

沿用首例的导入，可以用同一批起始噪声比较两种采样器。未训练的模型只用于检查调用与形状。

```python
from common.modules.generators import create_diffusion_model

diffusion = create_diffusion_model(data_dimension=8, num_timesteps=10).eval()
noise = torch.randn(16, 8)
with torch.no_grad():
    ddpm = diffusion.generate_samples_ddpm(noise)
    ddim = diffusion.generate_samples_ddim(noise, step_size=3, eta=0.)
print(ddpm.shape, ddim.shape)
```

两次均返回 `(16,8)`。若 `step_size` 大到只选中索引 0，DDIM 的循环没有相邻时刻可更新，会直接返回起始噪声。

## 条件引导如何改变计算量

扩散和 Flow 都可选残差 MLP 或条件 DiT。前者用时间和条件嵌入调制残差块，后者将向量投影为 token 再通过注意力更新。训练的 `cond_dropout_prob` 按样本丢弃条件，使同一预测器能学习无条件分支。

有条件且引导权重 $w$ 偏离 1 时，预测器用 `2B` 批次同时计算两路，输出 $y_u+w(y_c-y_u)$。0 对应无条件，1 对应普通条件，大于 1 沿差值外推。若训练从未丢弃条件，无条件输出就缺少相应的训练依据。

## Glow 的密度与采样

`Glow(features=8, hidden_features=64, num_layers=4)` 在 8 维向量上堆叠 ActNorm、LU 线性变换与耦合层。训练可参考[二维示例](../../modules/generators/scripts/train_glow_2d.py)的 `-model.log_prob(batch).mean()`。对数据执行正向变换得到噪声，基分布对数密度加变换的对数绝对行列式就是数据对数密度。`sample` 沿相反方向运行。`sample_and_log_prob` 同时返回样本、对数密度和所用噪声。评估时切换到 `eval()`，避免训练态的 dropout 和批统计改变比较结果。

沿用前面的 Torch 导入，先在训练模式以一批数据计算密度，让 ActNorm 取得初始化统计，再切到评估模式采样。

```python
from common.modules.generators import Glow

glow = Glow(features=8, hidden_features=64, num_layers=4)
log_prob = glow.log_prob(torch.randn(16, 8))
glow.eval()
with torch.no_grad():
    generated, scores, latent = glow.sample_and_log_prob(4)
print(log_prob.shape, generated.shape, scores.shape, latent.shape)
```

输入 16 个向量，输出 16 个对数密度。另采样的 4 个向量及其噪声均为 `(4,8)`，对应分数为 `(4,)`。

[生成器测试](../../../tests/docs/common/README.md)说明了 Flow 时间精度、梯度和设备覆盖范围。
