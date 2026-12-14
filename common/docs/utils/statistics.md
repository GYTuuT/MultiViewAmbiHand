# 比较候选分布和查询局部密度

[公共接口](../../utils/statistics/__init__.py)接收 Torch 张量。一批有 B 个独立对象，每个对象的 K 个候选是同一坐标系、同一单位、同一特征顺序的 V 维向量。把视角当作候选混在一起会把相机差异也计入散布。

## 看清样本轴和返回值

在仓库根目录用项目环境运行。三个一维样本均值为零，离均差平方和为 2。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from common.utils.statistics import (
    HighDimGaussianKDE, compute_gaussian_kl_divergence, compute_multivariate_covariance,
)

samples = torch.tensor([[[-1.], [0.], [1.]]])
cov = compute_multivariate_covariance(samples)
print(cov.item(), compute_gaussian_kl_divergence(cov, cov).item())
kde = HighDimGaussianKDE(samples)
queries = torch.tensor([[[0.], [5.]]])
log_density = kde.evaluate_log_prob(queries)
torch.testing.assert_close(kde(queries), log_density.exp())
print(log_density.shape)
```

应看到样本方差 1、自身 KL 约为 0、查询形状 `(1,2)`。[协方差](../../utils/statistics/covariance.py)按 K−1 归一化，至少需要两个候选，返回 `(B,V,V)`。将所有样本平移同一个向量不会改变协方差。

## KL 能否区分两个整体平移的分布

[高斯 KL](../../utils/statistics/gaussian.py)只比较零均值模型。将源、目标协方差分别加 `epsilon * I`（默认 1e−6）得到 S 和 T，计算 $[\mathrm{tr}(T^{-1}S)-V+\log|T|-\log|S|]/2$。同协方差、不同均值的两组样本仍给零。交换源与目标通常会改变数值。

输出每批一个值，目标首轴可为 1。使用同设备同精度的 FP32 或 FP64 正定协方差。候选数少于维度时样本协方差可能奇异，正则项会影响比较。坐标从米换成毫米时协方差数值放大一百万倍，判断正则强度时也要考虑这一变化。

## KDE 如何对多个峰评分

[HighDimGaussianKDE](../../utils/statistics/kde.py)给每个参考样本放置对角高斯核，以 log-sum-exp 合并。`evaluate_log_prob` 给出对数密度，直接调用实例得到密度。远离样本时密度可能下溢，排序宜直接用对数值。连续密度依赖坐标单位，不能当作离散候选概率。

默认 `scott_rule`，也可用 `silverman_rule` 或给每批每维传 `(B,V)` 带宽。`filter_keep_percent` 在 (0,1] 内，按原始集合的自密度选取高密度点。例如 0.5 约保留一半中心，稀有峰可能消失。比较设置时同时核对 `reference` 和 `bandwidth`。
