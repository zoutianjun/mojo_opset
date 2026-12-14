# Ascend 910B3 C2 投影后池化验收报告

在 2026-12-14 的单卡 Ascend 910B3（Atlas A2）环境中完成自验。环境为 Linux AArch64、Python 3.12.16、CANN 9.2.2、PyTorch 2.10.0、torch-npu 2.10.0.post7、Triton-Ascend 3.6.0。Ascend A2 是任务书允许选用的平台。设备信息见 [npu-smi](npu-smi.txt)。

## 验证结果

| 验证 | 用例 | 通过 | 失败 | 错误 | 跳过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mojo_opset 精度 PR #559 | 48 | 48 | 0 | 0 | 0 |
| mojo_opset 性能套件 | 8 | 8 | 0 | 0 | 0 |
| mojo_opset torch 小档对照 | 2 | 2 | 0 | 0 | 0 |
| triton-ascend-kernels 精度 | 4 | 4 | 0 | 0 | 0 |
| triton-ascend-kernels benchmark | 8 | 8 | 0 | 0 | 0 |

保留 PR #559 的两个测试文件及其断言与容差。页 65536 的全量 CPU 双参考在 32 GiB 容器中使用了 [文件映射分配器](host_file_backed.cpp)。它把至少 4 GiB 的 PyTorch CPU 分配放入任务目录的匿名临时文件，由系统换出缓存页。精度测试本身仍以原尺寸执行。

## 分 kernel 性能

BF16 连续 copy 标定为 **401.14 GB/s**。按任务书公式计算逻辑字节，对每档的两个 kernel 分别预热 3 次并对后续 7 次的 `Task Duration(us)` 取均值。小档使用无 profiler 的端到端墙钟计时和 PyTorch pooling 对照，小量 ring 更新另采集 PyTorch `IndexCopy` 的设备耗时。
重复采样会复用缓存，逻辑字节除以大块 copy 标定所得的 MBU 可以高于 100%。

| 请求数×长度 | K2 vLLM (µs) | K2 本实现 (µs) | K2 MBU | K3 vLLM (µs) | K3 本实现 (µs) | K3 MBU | torch IndexCopy (µs) | 达标 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8×8 | 4.26 | 5.93 | 3.4% | 6.02 | 7.07 | 2.3% | 9.68 | K2 ✓ K3 ✓ |
| 32×16 | 10.53 | 6.79 | 24.1% | 12.08 | 7.52 | 17.4% | 31.49 | K2 ✓ K3 ✓ |
| 8×1024 | 27.71 | 25.12 | 416.3% | 7.39 | 7.17 | 36.5% | 50.09 | K2 ✓ K3 ✓ |
| 32×512 | 53.40 | 50.37 | 415.2% | 14.82 | 10.13 | 103.3% | 120.09 | K2 ✓ K3 ✓ |
| 8×8192 | 906.34 | 818.19 | 102.2% | 8.11 | 6.76 | 38.7% | 47.28 | K2 ✓ K3 ✓ |
| 256×128 | 128.51 | 161.97 | 258.2% | 63.29 | 73.59 | 113.7% | 549.66 | K2 ✓ K3 ✓ |
| 512×128 | 111.58 | 47.02 | 444.7% | 110.76 | 38.53 | 108.5% | 426.11 | K2 ✓ K3 ✓ |
| 64×63 | 17.20 | 17.61 | 292.3% | 19.76 | 16.48 | 126.9% | 199.09 | K2 ✓ K3 ✓ |

| Decode 请求数×长度 | K2 本实现 (µs) | torch 池化设备时间 (µs) | 本实现端到端 (µs) | torch 端到端 (µs) |
| --- | ---: | ---: | ---: | ---: |
| 8×8 | 5.93 | 258.84 | 452.75 | 512.89 |
| 32×16 | 6.79 | 268.33 | 436.29 | 521.75 |

去标识化的逐次采集数据见 [本实现 op_summary](mojo-op_summary.csv)、[vLLM op_summary](vllm-op_summary.csv)、[PyTorch IndexCopy op_summary](torch-ring-op_summary.csv) 和 [判定数据](kernel-report.json)。上游性能基线来自 [vllm-ascend fc871e304](https://github.com/vllm-project/vllm-ascend/blob/fc871e304/vllm_ascend/ops/triton/compressor/compressor_triton.py) 的 token-aligned 路径。

## 根因与调优

- 首版将跨 token pair 的行步幅编码在普通指针张量中。K2 大档在 A2 上只有约 2% MBU，而同期 K3 达到验收线。将这部分替换为显式二维 block pointer，按请求复用 metadata，并以连续的 tile 段分配向量核后，8×8192 档 K2 由首版 45184.34 µs 降至 818.19 µs。
- D=512 的早期 16 对 tile 发生 UB 溢出。将 tile 限制为最多 4096 个配对列元素，D=512 时为 8 对，D=128 时为 32 对。K3 将普通写入拆成最多两段连续地址，重复页在设备侧按 slot 判定最后写入者。
- 与 vLLM 实测相比，256×128 和 8×8 的两个 kernel 有回退，64×63 的 K2 有小幅回退。按任务书指定的带宽线和 PyTorch 对照，八档仍分别通过 K2、K3 判定。

## JIT 与复现

空 Triton 缓存预热生成本实现 11 个编译产物和上游基线 4 个编译产物。两个计时进程均新增 0 个缓存条目。本实现的配置变化来自列宽、池化 pair tile、ring 行 tile 和 metadata 扫描 tile。性能矩阵全走 ring 路径，gathered 专用编译产物来自精度测试。详见 [JIT 缓存记录](jit-cache.json)。

对预热缓存独立启动的 msprof 复演跟踪了子进程 `execve` 和 `execveat`，计时进程没有调用 `ccec`。详见 [编译器调用摘要](compiler-exec.txt)。

```bash
python -m pytest tests/functions/test_compressor_from_projected.py --mojo-target npu.a2.910b3
python -m pytest tests/performance/functions/test_compressor_from_projected.py --perf-device 0
python -m pytest tests/performance/functions/test_compressor_from_projected.py --perf-device 0 --mojo-implementation torch -k decode
python -m scripts.profile_compressor_from_projected --phase all --device 0 \
  --baseline-source /path/to/compressor_triton.py --output ./profile
```

在 triton-ascend-kernels 源码目录中运行 `python -m pytest tests/attention/test_compressor_from_projected.py` 和 `python -m pytest benchmark/attention/benchmark_compressor_from_projected.py`。

## 上游提交

- GitHub 的 [mojo_opset PR #599](https://github.com/XPU-Forces/mojo_opset/pull/599)。
- GitCode 的 [triton-ascend-kernels PR #870](https://gitcode.com/Ascend/triton-ascend-kernels/pull/870)。
