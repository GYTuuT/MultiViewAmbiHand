# 构建和加载四元数算子

普通 [quaternion_ops](../quaternion_ops.py) 使用 Torch。显式从 [quaternion_ops_native](../quaternion_ops_native.py) 导入 `QuaternionOperations` 或独立函数时，才需考虑这里的共享库。轴角、6D 等[旋转表示转换](../../../docs/utils/geometry.md#原生推理入口)使用另一套库。

## 首次调用和手动构建

CPU 库 `quaternion_ops_native_cpu.so` 注册算子并提供 CPU 实现。CUDA 调用先加载 CPU 库，再加载 `quaternion_ops_native_cuda.so`。已有库能正常加载时无需编译器。库缺失或加载失败时，包装器会移除失效库并重建对应后端，需要本目录可写、Ninja 和支持 C++20 的编译器。CUDA 还需要匹配的 Toolkit。

从仓库根目录执行以下命令会将 CPU 库安装到源码目录，替换已有产物。具备完整 CUDA 工具链时去掉 `--cpu-only` 可构建两份，`--cuda-only` 只构建 CUDA 部分。

```bash
PYTHON=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
"$PYTHON" -m common.utils.geometry._quaternion_native.build --cpu-only
```

[构建入口](build.py)也支持 `--output-dir`。另选输出目录时，运行进程仍从本目录找库。操作系统、CPU 指令集、PyTorch C++ ABI、编译器、CUDA 环境和设备架构都会影响二进制可用性。更换环境或修改源码后显式重建并启动新进程，已加载的库不会随文件替换而切换。

## 数值核对

在项目环境中用 `"$PYTHON" -m pytest -q tests/common/utils/geometry/test_quaternion_ops_native.py -m 'not cuda'` 对照 CPU 路径。首次调用也可能触发上述构建。比较四元数平均时允许整体符号翻转，并核对全角与半角的转换。设备和其他算子覆盖见[工具测试](../../../../tests/docs/common/utils.md)。
