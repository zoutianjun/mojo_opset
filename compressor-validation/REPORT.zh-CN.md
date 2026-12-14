# Ascend 950PR C2 投影后池化验收报告

950PR 上八档的 K2 和 K3 耗时均低于 A2 910B3。K2 加速 **1.30–3.44 倍**，K3 加速 **1.95–3.96 倍**。沿用 A2 任务书中各档独立判定线，5/8 档同时通过 K2 与 K3。环境为 Linux x86_64、CANN 9.2.2、PyTorch 2.10.0、torch-npu 2.10.0.post7 和 Triton-Ascend 3.6.0。详见 [设备与软件版本](device.txt)。

## 原始用例

| 套件 | 通过 |
| --- | ---: |
| mojo_opset PR #559 原始精度 | 48/48 |
| mojo_opset PR #559 原始性能 | 8/8 |
| mojo_opset PyTorch decode 对照 | 2/2 |
| GitCode 独立精度 | 4/4 |
| GitCode 独立 benchmark | 8/8 |

精度与性能使用 [PR #559](https://github.com/XPU-Forces/mojo_opset/pull/559) 原始测试文件。页 65536 的原始精度用例在 32 GiB 主机容器中运行。[验证专用适配器](host_file_backed.cpp) 以匿名文件映射承载至少 4 GiB 的 CPU 分配，通过 128 MiB staging 分块完成驱动报错的单笔约 8 GiB D2H 读回。运行完整形状并保留原始参考、断言和容差。性能采集直接使用运行时。见 [大页测试复现命令](复现大页测试.md)。

## 逐核性能

950PR BF16 copy 标定为 **1471.56 GB/s**。每档预热 3 次，然后对 7 次 `Task Duration(us)` 取平均。K2、K3 的逻辑字节与 A2 完全对应。逻辑 MBU 可因缓存复用超过 100%。对照数据来自 [A2 验收采集](https://github.com/zoutianjun/mojo_opset/tree/ascend/compressor-evidence/compressor-validation) 和同卡实测的 [vLLM Ascend token-aligned 路径](https://github.com/vllm-project/vllm-ascend/blob/fc871e304/vllm_ascend/ops/triton/compressor/compressor_triton.py)。

| 请求×长度 | A2 K2 (µs) | A5 K2 (µs) | vLLM K2 (µs) | A5 K2 MBU | A2 K3 (µs) | A5 K3 (µs) | vLLM K3 (µs) | A5 K3 MBU | Torch IndexCopy (µs) | K2/K3 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8×8 | 5.93 | 2.97 | 3.10 | 1.9% | 7.07 | 1.79 | 3.69 | 2.5% | 3.04 | 差于验收线/通过 |
| 32×16 | 6.79 | 5.22 | 5.45 | 8.5% | 7.52 | 2.58 | 5.07 | 13.8% | 3.45 | 差于验收线/通过 |
| 8×1024 | 25.12 | 12.62 | 31.68 | 225.8% | 7.17 | 3.00 | 5.17 | 23.8% | 3.27 | 通过/通过 |
| 32×512 | 50.37 | 31.16 | 58.76 | 182.9% | 10.13 | 4.66 | 8.47 | 61.1% | 4.84 | 通过/通过 |
| 8×8192 | 818.19 | 238.02 | 284.00 | 95.8% | 6.76 | 3.34 | 6.04 | 21.4% | 3.41 | 通过/通过 |
| 256×128 | 161.97 | 109.44 | 138.67 | 104.2% | 73.59 | 20.80 | 66.60 | 109.6% | 14.18 | 通过/通过 |
| 512×128 | 47.02 | 29.90 | 157.78 | 190.7% | 38.53 | 9.73 | 71.22 | 117.1% | 13.30 | 通过/通过 |
| 64×63 | 17.61 | 12.99 | 16.93 | 108.0% | 16.48 | 8.46 | 12.06 | 67.4% | 6.56 | 通过/差于验收线 |

| Decode | K2 (µs) | Torch 池化事件 (µs) | 本实现端到端 (µs) | Torch 端到端 (µs) |
| --- | ---: | ---: | ---: | ---: |
| 8×8 | 2.97 | 40.55 | 100.16 | 92.81 |
| 32×16 | 5.22 | 29.23 | 99.88 | 79.29 |

## 达标差距与瓶颈

- 两个 decode 档 K2 设备耗时均低于 PyTorch 池化事件时间。短输入下，统一参数校验、输出清零、池化和写回发射占据较大比重，独立墙钟采集中端到端时间仍有波动。一次独立复测的 32×16 端到端为 77.44 / 96.42 µs（本实现 / Torch），见 [复测数据](repeat-kernel-report.json)。专用 Triton 清零测试未改善小档耗时。后续可针对窄 decode 在单次池化发射中覆盖零输出，并保留不规则请求的通用路径。
- 64×63 K3 在 A5 为 8.46 µs，Torch IndexCopy 为 6.56 µs，A2 为 16.48 µs。每个请求的 32 行需按起点在环上分段。Torch 对照的索引和已拼接源在计时前准备完毕，Triton 路径在计时内涵盖地址解析、KV/score 片上拼接及边界写回。已复测块指针、仿射写回、关闭 preload 和按请求分组，保留实测更快的 8 行拼接配置。后续可在 K2 写出已解析的段长和起始地址，减少尾块的控制流和标量访存。

## 复现材料

- [本实现 CSV](mojo-op_summary.csv)、[vLLM CSV](vllm-op_summary.csv)、[Torch IndexCopy CSV](torch-ring-op_summary.csv) 和 [逐档数据](kernel-report.json)。
- 预热生成本实现 14 个 JIT 缓存条目。独立采集过程新增 0 个条目，包含子进程的 exec 跟踪记录到 0 次 ccec 调用。见 [缓存记录](jit-cache.json) 和 [编译器调用摘要](compiler-exec.txt)。
- [原始测试文件 SHA-256](original-test-sha256.txt)。复现命令见 ZIP 内设计说明。

- [GitHub 代码分支](https://github.com/zoutianjun/mojo_opset/tree/ascend/compressor-from-projected-a5)。
- [GitCode 代码分支](https://gitcode.com/Ethan_Zou/triton-ascend-kernels/tree/ascend-compressor-from-projected-a5)。
- [GitHub 上游 PR](https://github.com/XPU-Forces/mojo_opset/pull/602)。
- [GitCode 上游 PR](https://gitcode.com/Ascend/triton-ascend-kernels/pull/879)。
