# megamoe

HCU gfx938 上的 MegaMoE（FP8 W8A8）实现：把 dispatch → grouped GEMM → SiLU/quant → grouped GEMM → combine 融合成单个 kernel，LL / HT 共用一套 split-block 主体；另提供 **decode phased** 小 token 专用后端（仅 PD 分离 D 端开启，见 §5）。对称内存支持**节点内 HIP IPC** 与**超节点 HIP fabric** 两条传输路径，运行时切换。

fabric 依赖 DTK 26.10+ 才提供的 `<hip/hip_hsa_ext.h>`，构建时用 `__has_include` 探测：头文件存在则 fabric 编入 `_C`，不存在则整段跳过，MegaMoE 退化为仅 HIP IPC。旧 DTK（如 26.04）因此仍可正常出包。

本文档覆盖代码结构、编译安装、测试脚本与超节点 EP8 / EP16 / EP32 测试。

## 1. 代码结构

### 1.1 目录树（当前生效）

```
DeepGEMM/
├── setup.py                          # 主包构建，含 deepgemm.mega._C 扩展
├── csrc/megamoe/
│   ├── mega_moe.cu                   # host launcher + pybind11（IPC/fabric buffer、launch、build config）
│   └── kernels/
│       ├── params.h                  # 运行时参数、常量、debug 宏
│       ├── mega_moe_kernel_unified.cuh  # 统一 LL/HT split-block 融合 kernel 主体
│       ├── mega_moe_preprocess.cuh  # bf16→FP8/INT8 channel-wise 量化 + topk 拷贝
│       ├── scheduler.cuh            # expert 级 token 调度器
│       ├── workspace.cuh            # workspace 元数据布局（IPC 细粒度区 + local 区）
│       ├── buffer_layout.cuh        # sym_buffer / pool 布局与切片
│       ├── comm.cuh                 # rank barrier / 子集 barrier / grid sync
│       ├── gemm_device.cuh          # LL MFMA FP8 GEMM 设备函数
│       ├── gemm_device_ht.cuh       # HT GEMM 设备函数（Marlin w6 / LDS）
│       ├── activation_device.cuh    # SwiGLU + per-token channel-wise FP8 量化
│       ├── warp_reduce.cuh          # 64-lane warp 归约原语（DeepEP utils.cuh 等价实现）
│       └── decode_phased/           # decode 专用小 token 后端（PD 分离 D 端，见 §5）
│           ├── decode_tile.cuh      # pair32 tile / GEMM / SwiGLU / epilogue
│           ├── decode_quant.cuh     # 独立 phase 的整行 FP8 量化
│           └── decode_kernel.cuh    # 源驱动 dispatch + 相位屏障 + 分阶段融合 kernel
├── deepgemm/mega/
│   ├── __init__.py                   # 对外导出 9 个符号
│   └── mega_moe.py                   # SymmBuffer、权重变换、fp8_mega_moe
├── megamoe/
│   └── README.md                     # 本文档
└── op_test/
    ├── test_mega_moe_fp8.py          # 主测试：正确性 + ref/fused 性能对比
    ├── test_mega_moe_int8.py         # INT8 W8A8（需 DG_MEGA_BUILD_INT8=1 编译）
    ├── stress_balanced_8h.sh         # 8h 随机压测（均衡 / 不均衡 + GPU 干扰）
    ├── interfere_spin_rotate.sh      # GPU 干扰程序（压测脚本内部调用）
    ├── spin_occupier.hip             # 干扰 kernel 源
    ├── test_deepgemm_*.py            # GEMM 单算子用例
    └── unified_test/  tune_test/     # 单算子用例与调优配置
```

### 1.2 模块职责

| 层 | 入口 | 职责 |
|---|---|---|
| Python API | `deepgemm/mega/mega_moe.py` | `SymmBuffer` 分配缓冲 / 交换句柄 / 安装 peer 指针；权重变换；`fp8_mega_moe` |
| Host launcher | `csrc/megamoe/mega_moe.cu` | 计算 buffer 尺寸、IPC/fabric 分配、按 `expected_tokens_per_expert` 选 LL/HT 分档、launch |
| Device kernel | `kernels/mega_moe_kernel_unified.cuh` | dispatch-pull → L1 SwiGLU/quant → L2 → combine-reduce，跨 rank system-scope 同步 |
| Decode kernel | `kernels/decode_phased/decode_kernel.cuh` | 小 token 专用：源驱动 dispatch + 全 grid 相位屏障 + pair32 权重 + packed scatter + fused completion（仅 PD 分离 D 端） |
| 测试 | `op_test/test_mega_moe_fp8.py` | DeepEP 参考路径 vs 融合 kernel，精度 + 耗时 |

`deepgemm/mega/__init__.py` 导出：`SymmBuffer`、`get_symm_buffer_for_mega_moe`、`transform_weights_for_mega_moe`、`transform_fp8_weights_for_mega_moe`、`transform_int8_weights_for_mega_moe`、`interleave_gate_up_weights`、`interleave_gate_up_scales`、`fp8_mega_moe`、`mega_moe_preprocess`。

### 1.3 外部依赖（不在本仓库）

- `deep_ep`（HCU 移植版）、`lightop`、`rocshmem`：预装在容器 `site-packages`，仓库内只有调用、环境变量和少量等价移植代码，**没有源码**。DeepEP 参考路径与 rocshmem 的 MNVL 行为由这些包决定。
- `torch` HIP backend；DTK 26.10+ 的 `<hip/hip_hsa_ext.h>`（提供 `hipFabricHandle_t` 与 `hipHsaExtRpcMemoryCreate` / `AttachDevice` / `Detach`）——fabric 路径的可选依赖，**仅 DTK 26.10 起提供**，构建时用 `__has_include` 探测，缺失只影响 fabric。

## 2. 编译与安装

### 2.1 环境要求

| 项 | 要求 |
|---|---|
| GPU | HCU gfx938（BW1100 72CU / BW1101 / BW1301_LC 64CU） |
| 工具链 | DTK / ROCm（`/opt/dtk`）、`aicc` 或 `hipcc`、`ninja` |
| DTK 版本 | **26.10+ 才有 fabric**（`<hip/hip_hsa_ext.h>`）；旧 DTK（26.04 等）照常构建，`_C` 不含 fabric 绑定，MegaMoE 只能走 HIP IPC |
| Python | torch with HIP backend |
| 外部包 | `deep_ep`、`lightop`（跑参考路径必需） |

### 2.2 构建

`deepgemm.mega._C` 随主包一起构建。目标架构由 **`PYTORCH_ROCM_ARCH`** 指定（`setup.py:234`）；`GPU_ARCHS` 只被 `deepgemm/utils.py` 用于运行时 JIT 探测，**不影响本扩展构建**。

```bash
cd DeepGEMM
PYTORCH_ROCM_ARCH=gfx938 python3 setup.py bdist_wheel
pip3 install --force-reinstall --no-deps dist/deepgemm-*.whl

# 或原地编译（配合 PYTHONPATH=. 跑测试）
PYTORCH_ROCM_ARCH=gfx938 python3 setup.py build_ext --inplace
```

> 不设架构时 `setup.py` 探测当前 GPU 并过滤可编译架构，兜底 `gfx936`；多架构用分号分隔，例如 `PYTORCH_ROCM_ARCH="gfx936;gfx938"`。

### 2.3 构建开关（全部可选，实现见 `setup.py:771-835`）

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `PYTORCH_ROCM_ARCH` | 自动探测 | 目标架构，生成 `--offload-arch=` |
| `SAVE_TEMPS` | `1` | `=0` 关闭 `--save-temps` |
| `DG_MEGAMOE_DBUG` + `DG_DBUG_LEVEL` | `0` / `2` | 编译 device 侧 printf 诊断（`1`=TRACE，`2`=全量） |
| `DG_MEGA_BUILD_LL=0` / `DG_MEGA_SKIP_LL=1` | 编译 LL | 跳过 low-latency 实例 |
| `DG_MEGA_BUILD_HT=0` / `DG_MEGA_SKIP_HT=1` | 编译 HT | 跳过 high-throughput 实例 |
| `DG_MEGA_BUILD_INT8=1` | `0`（默认跳过） | 编译 INT8 实例 |
| `DG_MEGA_SKIP_INT8=1` | — | 强制跳过 INT8 |
| `DG_MEGA_BUILD_DECODE=0` / `DG_MEGA_SKIP_DECODE=1` | 编译 decode | 跳过 decode phased 实例（§5） |
| `DG_MEGA_PROF` / `DG_MEGA_PROF_BUILD` | `0` | per-block 阶段耗时 profiling |
| `DG_MEGA_HANG_PRINT` 等诊断宏 | `0` | 另有 `DG_MEGA_GW_NORESCALE`、`DG_MEGA_L1_NOQUANT`、`DG_MEGA_GW_SWAPMG`、`DG_MEGA_GWDUMP`、`DG_MEGA_HT_MG`、`DG_MEGA_HT_MG2`、`DG_MEGA_DUMP_SILU`、`DG_MEGA_W12P_DBG` |
| `MAX_JOBS` / `AICC` / `HIPCC` / `ROCM_HOME` | 自动 | 工具链与并行度 |

> **注意**：历史构建脚本里的 `DG_MEGA_BUILD_72CU=0`、`DG_MEGA_BUILD_V41_ONLY=1`、`DG_MEGA_SKIP_NONSPLIT=1` 属于**本地 patch** 引入的 shape / 实例裁剪，当前 `setup.py` 未包含，要用必须先 apply 对应 patch。BW1301_LC 原生 64CU，不需要 `ROC_GLOBAL_CU_MASK`。
>
> 切换任何编译开关重编前，先删 `build/temp.linux-*/csrc/megamoe/mega_moe.o`，否则 ninja 会复用旧对象。

### 2.4 验证安装

```bash
cd /tmp && python3 -c "import deepgemm.mega as m, deepgemm.mega._C as C; \
print(m.__file__); print(C.get_mega_moe_hip_build_config()); \
print('fabric bindings:', hasattr(C, 'allocate_hip_fabric_buffer'))"
```

必须在 `/tmp`（仓库外）验证，避免仓库内源码抢先加载。**DTK 26.10+** 上应输出 `fabric_peer_memory: True`、`fabric bindings: True`；在缺 `<hip/hip_hsa_ext.h>` 的旧 DTK（如 26.04）上两者均为 `False`，属预期，不是安装失败。头文件存在时 **fabric 路径默认编译，没有构建开关、不需要链接 `hsa-runtime64`**。`get_mega_moe_hip_build_config()` 还返回 `operator`、`package`、三种 `*_scale_mode`、`has_fp8_api`、`has_fp4_api`、`fusion_boundary`。

## 3. 测试脚本 `op_test/test_mega_moe_fp8.py`

端到端对比 **DeepEP 参考路径**（dispatch → grouped GEMM → SiLU+quant → grouped GEMM → combine）与 **融合 kernel**（`fp8_mega_moe`）的精度和耗时。

### 3.1 运行方式与参数

```bash
cd DeepGEMM
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 op_test/test_mega_moe_fp8.py <num_ranks> <local_tokens> [--print-recv-counts]

# 未安装 whl、用仓库内 inplace .so 时
PYTHONPATH=. HIP_VISIBLE_DEVICES=0,1,2,3 python3 op_test/test_mega_moe_fp8.py 4 512
```

| 参数 | 位置 | 默认 | 说明 |
|---|---|---|---|
| `num_ranks` | argv[1] | `4` | 全局 world size（多机时也填全局值） |
| `local_tokens` | argv[2] | `512` | 每 rank 均衡 token 数；`DG_TOKEN_COUNTS` 设置后仅作上限校验 |
| `--print-recv-counts` | argv[3:] | — | 打印各 rank 收到的 token 分布 |

### 3.2 默认配置与 shape

| 参数 | 默认值 | 说明 |
|---|---|---|
| `hidden` | `5120` | V4.1 生产配置 |
| `intermediate_hidden` | `2304` | |
| `num_topk` | `6` | |
| `num_experts` | `num_ranks * 48` | 不设 `DG_TEST_SHAPE` 时，每 rank 恒为 48 |
| `num_local_experts` | `num_experts // num_ranks` | |
| `DG_TEST_SHAPE` | 空 | `"hidden,intermediate_hidden,num_topk,num_experts"`，要求 `num_experts % num_ranks == 0` |

超节点用 `DG_TEST_SHAPE=5120,2304,6,384` 把总专家固定为 384，于是 EP8 / EP16 / EP32 分别是 48 / 24 / 12 本地专家（见 4.3）。

### 3.3 LL / HT 模式

**ref 路径与 fused kernel 各选各的**，不要混淆：

- **ref 路径**由 `DG_REF_MODE` 决定：

  | 值 | 行为 |
  |---|---|
  | `framework`（默认） | `tokens_mode_sel <= DG_DEEPEP_LL_CAP`（默认 128）走 LL，否则 normal |
  | `ll` | 强制 LL ref（token 数超过 `DG_DEEPEP_LL_CAP` 会报错） |
  | `normal` | 强制 normal / HT ref |

  日志 `[REF-FW] DG_REF_MODE=ll -> low_latency` 可确认实际选择。
- **fused kernel** 由 C++ host launcher 按 `expected_tokens_per_expert` 自动分档（`mega_moe.cu:580-631`）：`<=12` → LL BM16、`<=24` → LL BM32、`<=56` → HT BM64、`>56` → HT BM128；覆盖阈值 `DG_MEGA_HT_EXPECTED` 默认 **13.0**，Python 侧没有阈值。若 decode 被显式打开（`MEGAMOE_W8A8_DECODE_OPT_ENABLE=1`），或未设置时容量 `<= MEGAMOE_W8A8_DECODE_OPT_THRESHOLD` 且命中 §5 的 shape，则 **decode phased 优先于该分档**（权重已按 pair32 打包，不能再进 HT）。

关闭 phased decode 时，常规均衡场景下 `32` token 走 LL，`4096` token 走 HT。D 实例启用 phased decode 后按本地实际 token 数选 BM。容量大于自动阈值时，如需为小批量 decode 保留较大的缓冲区，按 §5.6 显式开启。

**V4.1 4K prefill 的 BM128 优化**

- 在 gfx938、64 CU、EP8 上，`hidden=5120`、`ih=2304`、topk 为 6 或 3 的 FP8 统一内核支持按运行时专家数调度。总专家数需能被 EP 大小整除，每个 rank 支持 1–256 个专家。包含通用实例的 wheel 可直接按新专家数分配缓冲区并准备权重。只保留指定拓扑的测试 wheel 受其构建范围限制。
- 非 Ring 专用优化自动选用，要求命中 BM128/BN768、12 wave、4 个分发 CU、fast math 和整行 FP8 量化配置。它在本卡汇总路由计数、跨专家复用拉取行，并以每页 64 个专家调度 GEMM。L1/L2 增加 M48/M80 短块并重叠 K128 读取与计算。整行 FP8 量化预取三批数据，L2 直接从 MMAC 寄存器写回 INT8。
- 复现非 Ring 性能时，在所有 rank 创建缓冲区之前设置 `DG_MEGA_DISABLE_RING=1` 和 `MEGAMOE_W8A8_DECODE_OPT_ENABLE=0`。非 Ring 路径保留完整的 L1 暂存区，便于不同专家复用已拉取的 token，代价是占用更多显存。
- 对包含两种实例的 wheel，执行 `unset DG_MEGA_DISABLE_RING DG_MEGA_ENABLE_RING` 可恢复自动选路。默认阈值下，V4.1 EPLB、EP8、每 rank 容量 4096 的 prefill 会启用 Ring，循环使用 L1 槽位。开关按变量是否存在判断，`DG_MEGA_DISABLE_RING=0` 仍会关闭 Ring，且优先于 `DG_MEGA_ENABLE_RING`。切换时请统一重启各 rank 并重新分配缓冲区。
- 用 `DG_MEGA_CFG_VERBOSE=1` 核对 `HT BM128l2w12 BN768 ndisp=4 sms=64`、`fast_math=1`、`row_scale=1` 和 `packed_return=int8`，计时前清除该变量。Ring 路径也可显示相同字段，复现非 Ring 数据时须同时核对环境变量。HT 沿用 8bit FP8 权重，§5 的 6bit 权重选项仅用于 phased decode。S3 同 wheel 的 4K 和 32K TTFT 对照保存在本地 `megamoe/perf_history.md`。
- V4.1 统一内核的 LL、BM64 和 BM128 共用新的 INT8 回传布局。同一 EP 组应一次升级所有 rank，避免新旧布局混用。框架调用接口保持不变。

### 3.4 环境变量（按读取方分类）

**A. 测试脚本读取**（`op_test/test_mega_moe_fp8.py`）

| 变量 | 默认 | 用途 |
|---|---|---|
| `HIP_VISIBLE_DEVICES` | 全部可见 | 指定可见卡 |
| `DG_REF_MODE` / `DG_DEEPEP_LL_CAP` | `framework` / `128` | ref 路径选择 |
| `DG_TEST_SHAPE` | 空 | shape 覆盖 |
| `DG_DEEPEP_BUFFER_BYTES` | `2e9` | DeepEP normal NVL buffer；32 卡必须 `4e9` |
| `DG_DEEPEP_QPS` | `48` | normal ref 的 `num_qps_per_rank` |
| `DG_TOKEN_COUNTS` / `DG_MAX_TOKENS` | 空 / `0` | 不均衡 token 配置与容量上限 |
| `DG_HOT_MULT` | `0` | `2` 生成 skew2，目标热 rank 的接收量约为每 rank 平均值的两倍 |
| `MASTER_ADDR` / `MASTER_PORT` | `localhost` / `29500` | 分布式 rendezvous |
| `DG_MEGA_NNODES` / `DG_MEGA_NODE_RANK` | `1` / `0` | 多机启动（见 4.5） |
| `BENCH_WARMUP` / `BENCH_ITERS` | `5` / `20` | warmup / 计时轮数 |
| `BENCH_ITER_BARRIER` | `1` | 每轮前 `dist.barrier()` |
| `BENCH_REF_CUDAGRAPH_LL` / `_NORMAL` | `1` / `0` | ref 路径 CUDA graph |
| `BENCH_FUSED_CUDAGRAPH` / `BENCH_KINETO` | `1` / `1` | fused 计时方式 |
| `SKIP_REF` / `CORRECTNESS_ITERS` | `0` / `1` | 跳过 ref / 重复精度对比 |
| `DG_HANG_WATCHDOG_S` / `DG_WATCHDOG_DIR` | 不开 | hang 现场快照 |
| `DG_INIT_MODE` / `DG_RANDN_INIT` / `DG_SEED` | `randn` / `1234` | 数据分布与随机种子 |
| `DG_DECODE_PALETTE_FIXTURE` | `0` | `1` 生成可无损打包的合成 FP8 权重，用于 6-bit phased decode 单测（见 §5.5） |
| `DG_TEST_ATOL` / `DG_TEST_ATOL_FRAC` / `DG_TEST_RTOL` | 见 3.5 | 精度容差 |

**B. 外部 DeepEP / rocshmem 读取（测试脚本本身不读）**

| 变量 | 用途 |
|---|---|
| `ROCSHMEM_IPC_MNVL=1` | **LL ref 的 rocshmem MNVL**（超节点必需） |
| `ROCSHMEM_IPC_MNVL_NPES` | 默认 32；`group_size <= NPES` 时 DeepEP 自动设 `ROCSHMEM_BACKEND=ipc`，8 / 16 / 32 卡都合法 |
| `DEEP_EP_NORMAL_MNVL=1` | **16 / 32 卡 HT(normal) ref 必需**，否则 DeepEP 误判成多节点走 internode 而 VMFault |
| `ROCSHMEM_HEAP_SIZE` / `ROCSHMEM_GDR_DISABLE_XDP` | LL heap 大小（常用 `7000000000`）/ 关 XDP |
| `ROCSHMEM_DISABLE_HDP_FLUSH` | LL 分支里脚本会 `setdefault` 为 `1` |
| `DEEPEP_ENABLE_LL_LAYERED_OPT` | LL 分支里脚本 `setdefault` 为 `1`；**EP16 / EP32 的 LL ref 必须显式设 `0`**（layered LL kernel 假设 8 GPU/节点，否则 VMFault） |

**C. `deepgemm/mega/mega_moe.py` 读取**

| 变量 | 用途 |
|---|---|
| `DG_MEGA_PEER_MEMORY` | 选择 IPC / fabric（见 4.2） |
| `MEGAMOE_HCU_PEER_MEMORY` | 上者的兼容别名 |
| `DG_MEGA_CFG_ALLGATHER` / `DG_MEGA_TOPK_STATS` | token 总数 all-gather / topk 统计 |
| `MEGAMOE_W8A8_DECODE_OPT_ENABLE` | 不设置时按容量自动：`num_max_tokens_per_rank <= threshold` 开启；`1` 强制开，`0` 强制原 unified LL/HT + w6（见 §5） |
| `MEGAMOE_W8A8_DECODE_OPT_THRESHOLD` | 自动开启的容量阈值（默认 256） |
| `MEGAMOE_W8A8_DECODE_INTERLEAVE` | 默认关闭。`1` 启用 V4.1 phased decode 权重交错打包，要求打包后专家位置固定（见 §5.6） |
| `MEGAMOE_W8A8_DECODE_GROUPED` | 交错布局内默认启用。导入 DeepGEMM 前设为 `0` 可跳过局部表编码（见 §5.6） |
| `MEGAMOE_W8A8_DECODE_COMPACT_CARRIER` | 默认关闭。`1` 启用原尺寸权重载体内的无损 6-bit FP8 打包，支持普通和交错两种布局（见 §5.5、§5.6） |
| `DG_MEGA_DECODE_MAX_CAP` | 容量告警阈值（默认 256），**只告警不切换后端**；建议按 §5 实测设置 |

**D. C++ 缓冲区和 launcher 读取**

| 变量 | 默认 | 用途 |
|---|---|---|
| `DG_MEGA_DISABLE_RING` | 未设置 | 变量存在即关闭 L1 Ring，设为 `0` 也会关闭。优先于 `DG_MEGA_ENABLE_RING` |
| `DG_MEGA_ENABLE_RING` | 未设置 | 变量存在即跳过自动策略，仍要求完整 L1 池大于 Ring 容量，且没有设置关闭变量 |
| `DG_MEGA_RING_MIN_TOKENS` | `1024` | 自动策略下，每 rank 容量低于此值时关闭 Ring |
| `DG_MEGA_RING_LIGHT_MAX_TOKENS` | `16384` | 自动策略下，只对 `hidden * intermediate_hidden <= 4096 * 2048` 的 shape 生效。每 rank 容量超过此值时关闭 Ring |
| `DG_MEGA_CFG_VERBOSE` | 未设置 | 变量存在时将运行配置输出到 stderr。性能计时前清除 |
| `DG_MEGA_CFG_LOG` | 未设置 | `1` 将配置输出到各 rank 的文件。仓库单测统一使用 stderr，保持本变量未设置 |
| `DG_MEGA_DECODE_BM` | 按实际 token 数自动选择 | A/B 时可指定 `16`、`32` 或 `48` |
| `DG_MEGA_DECODE_VARIANT` | 默认调度 | `phased` 复现 Step5 基线调度，并关闭 V4.1 的直接分发路径。仅用于 A/B |

Ring 相关变量在所有 rank 分配共享缓冲区之前统一设置。C++ 还有 `DG_MEGA_HT_EXPECTED`、`DG_MEGA_HT_BM*`、`DG_MEGA_LL_LB`、`DG_MEGA_PROF` 等运行时调优开关。构建期 `DG_MEGA_BUILD_*` 控制编译实例。Decode 后端、权重打包和缓冲区的判定见 §5。

### 3.5 输出与判定

每个 rank 打印：

1. `DeepEP + GEMM + SILU + GEMM ref total ... ms`
2. `fused_mega_moe total ... ms`
3. 精度统计（`abs_diff`、`Per-row max abs_diff`、`ratio`、worst row）
4. `speedup (ref_median / fused_median)` 与 `speedup (ref_min / fused_min)`
5. `test rank N async mode True PASS` / `FAIL`

判定公式 `|ref - y| <= atol + atol_frac * amax|ref| + rtol * |ref|`，并要求两侧无 NaN/Inf。默认 randn 分布下 `atol=0.00355`、`atol_frac=0.03`、`rtol=0.02`（NV 分布下 `atol=0`、`atol_frac=0.02`），可由 `DG_TEST_ATOL*` 覆盖。一个用例的 PASS 行数应等于 `num_ranks`。

### 3.6 其它测试脚本

| 脚本 | 用途 |
|---|---|
| `test_mega_moe_int8.py` | INT8 W8A8（需 `DG_MEGA_BUILD_INT8=1` 编译） |
| `test_mega_moe_decode_interleaved.py` | V4.1 交错、局部表编码及回退的 graph replay 回归（见 §5.6） |
| `test_deepgemm_*.py` | GEMM 单算子用例 |

### 3.7 压测

```bash
bash op_test/stress_balanced_8h.sh [hours=8] [log_root]
```

8 卡随机循环：3 种 shape（默认 / V4 `4096,2048,6,256` / V4.1 `5120,2304,6,384`）× 均衡或不均衡 token，全程跑 GPU 干扰程序并开看门狗。最大 token `<=128` 时容量为 256、`<=16384` 为 16384，其余按实际值。

| 环境变量 | 默认值 |
|---|---|
| `HIP_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7` |
| `DG_HANG_WATCHDOG_S` | `60` |
| `BENCH_ITER_BARRIER` | `0` |
| `ROCSHMEM_GDR_DISABLE_XDP` / `ROCSHMEM_HEAP_SIZE` | `1` / `7000000000` |

判定：cfg 最大 token ≥8192 → `timeout 900s`，否则 `400s`；`rc=124` → `REPRO-HANG`；`rc=0` 且 ≥8 个 PASS → `PASS`；其余 → `BAD` 并自动重试 1 次。

输出落在脚本 `log_root` 下按 session 建的子目录：`hangs.txt`、`interfere/`、每轮 `t<轮>_<kind>_<shape>_<max>_try<N>/{run.log,result.txt,wd/}`。脚本退出（含 Ctrl-C）自动清理干扰与残留进程。独立跑干扰程序用 `bash op_test/interfere_spin_rotate.sh [log_dir]`（首次自动 hipcc 编译 `spin_occupier`），复用前用 `hy-smi` 确认 HCU% 归 0。

## 4. 超节点测试（EP8 / EP16 / EP32）

### 4.1 环境与前置约定

适用环境：两台 16 卡节点（下文记作 `node0` / `node1`），每台 16 × BW1301_LC（64CU、gfx938），容器名统一记作 `your_docker`；两机代码路径保持一致（下文以 `/path/to/deepgemm` 为例，主机与容器同路径共享，`scp` 直达），跨机 rendezvous 用 `node0` 的管理网 IP。两机合起来是 32 卡超节点，日志**分别**落在两机本地，不要只在一台汇总。

**跑前必须**在**每个节点**做 `hy-smi` 双采样（宿主机 PATH 里没有，写全路径），要使用的卡全部 `HCU% ≤ 5` 且 `VRAM% ≤ 15` 才开跑：

```bash
/opt/hyhal/bin/hy-smi
sleep 6
/opt/hyhal/bin/hy-smi
```

> 只用部分卡时，判定**实际要用的那几张**即可，例如 `node0` 物理卡 8–15 空闲时设 `HIP_VISIBLE_DEVICES=8,9,...,15`（映射为逻辑 0–7）。
> 共享机上 VRAM 会被常驻推理服务静态预留（sglang `--mem-fraction-static 0.94` 可从 39% 涨到 97%），此时即使 `HCU% = 0` 也没有可用显存，强行跑 16 卡 / EP32 会 OOM 并可能挤崩他人服务。

### 4.2 peer memory：默认 IPC 与强制 fabric

| | 默认 IPC | 强制 fabric（超节点） |
|---|---|---|
| 环境变量 | 不设 `DG_MEGA_PEER_MEMORY` 或 `=ipc` | `DG_MEGA_PEER_MEMORY=rpc`（等价 `fabric` / `mnvl` / `1` / `true` / `on` / `yes`） |
| 兼容别名 | — | `MEGAMOE_HCU_PEER_MEMORY=rpc` |
| 底层 API | `hipIpcGetMemHandle` / `hipIpcOpenMemHandle` | `hipHsaExtRpcMemoryCreate` / `AttachDevice` / `Detach` |
| 内存属性 | `hipDeviceMallocUncached` | 同样 `hipDeviceMallocUncached` |
| 适用范围 | 同一节点 | 跨节点必需；同节点也可用于验证 fabric 语义 |
| 日志标记 | `SymmBuffer ipc:` | `SymmBuffer fabric:` |

要点：

- fabric **在 DTK 26.10+ 上默认编译进 `deepgemm.mega._C`**，不需要构建开关、不链接 `hsa-runtime64`；此时 `get_mega_moe_hip_build_config()['fabric_peer_memory']` 为 `True`。旧 DTK（26.04 等）没有 `<hip/hip_hsa_ext.h>`，构建时整段 fabric 代码被跳过，该值为 `False`。
- 传输由**环境变量显式选择**，EP / rank 数不会自动切换；`_require_fabric_support()` 发现 `.so` 里没有 `allocate_hip_fabric_buffer`（旧 whl，或由旧 DTK 构建的包）会直接抛错，**不会静默回退 IPC**。
- 两条路径的数据缓冲与信号缓冲都用同一套 `dist.all_gather_object` 交换句柄，kernel 侧的 system-scope 屏障不变。

### 4.3 EP 规模参数矩阵

用 `DG_TEST_SHAPE=5120,2304,6,384` 固定总专家 384：

| 档 | `num_ranks` | 节点数 | 本地专家 | `DG_DEEPEP_BUFFER_BYTES` | HT(normal) ref | LL ref |
|---|---|---|---|---|---|---|
| EP8 | 8 | 1 | 48 | 默认 `2e9` | 不需要 MNVL | `ROCSHMEM_IPC_MNVL=1` |
| EP16 | 16 | 1 | 24 | `2e9`（`4e9` 亦可） | **`DEEP_EP_NORMAL_MNVL=1` 必须** | `ROCSHMEM_IPC_MNVL=1` |
| EP32 | 32 | 2 | 12 | **`4e9` 必须** | `DEEP_EP_NORMAL_MNVL=1` | `ROCSHMEM_IPC_MNVL=1` |

> 32 卡时 DeepEP 的 `num_channels * num_ranks * ...` 随 rank 线性翻倍，默认 `2e9` 会触发 NVL buffer 容量断言（报错落在 `intranode_combine`）。
> **EP16 / EP32 跑 LL 必须额外设 `DEEPEP_ENABLE_LL_LAYERED_OPT=0`**：测试脚本在 LL 分支把该变量 `setdefault` 成 `1`，而 layered LL kernel 假设 8 GPU/节点，16 / 32 卡会在 `deep_ep.Buffer` 创建后 VMFault；实测单设 `DEEP_EP_NORMAL_MNVL=1` 无效。
> 不设 `DG_TEST_SHAPE` 时 `num_experts = num_ranks * 48`，本地专家恒为 48，EP16 / EP32 会变成 768 / 1536 专家，**不是**上表的生产配置。

### 4.4 单机 EP8 / EP16：默认 IPC 与强制 fabric

公共环境（以 EP16 为例；EP8 把 `HIP_VISIBLE_DEVICES` 换成 `0..7`、`num_ranks` 换成 `8`）：

```bash
cd /path/to/deepgemm
export DG_TEST_SHAPE=5120,2304,6,384      # 总专家 384 → EP16 24/rank
export DG_DEEPEP_BUFFER_BYTES=4e9
export HIP_VISIBLE_DEVICES=$(seq -s, 0 15)
export ROCSHMEM_HEAP_SIZE=7000000000
export ROCSHMEM_GDR_DISABLE_XDP=1
```

**HT 4096 token**（默认 `DG_REF_MODE=framework` → normal ref，fused 也走 HT）：

```bash
# 默认 IPC（16 卡 HT ref 必须开 MNVL）
DEEP_EP_NORMAL_MNVL=1 timeout 240 python3 op_test/test_mega_moe_fp8.py 16 4096

# 强制 fabric：只多一个环境变量
DG_MEGA_PEER_MEMORY=rpc DEEP_EP_NORMAL_MNVL=1 \
  timeout 240 python3 op_test/test_mega_moe_fp8.py 16 4096
```

**LL 32 token**（ref 与 fused 都走 LL）：

```bash
export DG_REF_MODE=ll
export ROCSHMEM_IPC_MNVL=1                # LL ref 的 rocshmem MNVL
export DEEPEP_ENABLE_LL_LAYERED_OPT=0     # EP16 LL 必需（layered LL 假设 8 GPU/节点）

# 默认 IPC
timeout 240 python3 op_test/test_mega_moe_fp8.py 16 32

# 强制 fabric
DG_MEGA_PEER_MEMORY=rpc timeout 240 python3 op_test/test_mega_moe_fp8.py 16 32
```

> EP8 的 HT 用例不需要 `DEEP_EP_NORMAL_MNVL`；EP8 的 LL 用例也不需要 `DEEPEP_ENABLE_LL_LAYERED_OPT=0`（8 卡实测可直接跑）。
> `ROCSHMEM_IPC_MNVL=1` 时 DeepEP `buffer.py` 在 `group_size <= ROCSHMEM_IPC_MNVL_NPES(32)` 下自动设 `ROCSHMEM_BACKEND=ipc`，8 / 16 / 32 卡都合法。

### 4.5 双机 EP32（强制 fabric）

`num_ranks=32` 是**全局** world size，每台 launcher 只 spawn `32 / 2 = 16` 个本地进程；两机 `HIP_VISIBLE_DEVICES` 都是 `0..15`，`DG_MEGA_NODE_RANK` 负责全局 rank 偏移。两机必须**同时**启动，装**同一个 whl**。

```bash
# ===== 两机共同环境 =====
cd /path/to/deepgemm
export DG_MEGA_NNODES=2
export MASTER_ADDR=<node0_ip>              # node0 管理网 IP
export MASTER_PORT=29532
export DG_MEGA_PEER_MEMORY=rpc           # 跨节点必须强制 fabric
export DG_TEST_SHAPE=5120,2304,6,384     # 32 卡 → 12 experts/rank
export DG_DEEPEP_BUFFER_BYTES=4e9        # 32 卡必需
export HIP_VISIBLE_DEVICES=$(seq -s, 0 15)
export ROCSHMEM_HEAP_SIZE=7000000000
export ROCSHMEM_GDR_DISABLE_XDP=1
export DEEP_EP_NORMAL_MNVL=1

# ===== HT 4096：两机同时 =====
DG_MEGA_NODE_RANK=0 timeout 300 python3 op_test/test_mega_moe_fp8.py 32 4096   # node0
DG_MEGA_NODE_RANK=1 timeout 300 python3 op_test/test_mega_moe_fp8.py 32 4096   # node1

# ===== LL 32：两机各再加三个变量，同时跑 =====
export DG_REF_MODE=ll ROCSHMEM_IPC_MNVL=1
export DEEPEP_ENABLE_LL_LAYERED_OPT=0     # EP32 LL 必需
DG_MEGA_NODE_RANK=0 timeout 300 python3 op_test/test_mega_moe_fp8.py 32 32     # node0
DG_MEGA_NODE_RANK=1 timeout 300 python3 op_test/test_mega_moe_fp8.py 32 32     # node1
```

从本地后台同时拉起（把上面的命令存成两机同一份 `/path/to/ep32.sh`，`DG_MEGA_NODE_RANK` 由 `docker exec -e` 传入）：

```bash
ssh node0 'docker exec -d -e DG_MEGA_NODE_RANK=0 your_docker bash /path/to/ep32.sh'
ssh node1 'docker exec -d -e DG_MEGA_NODE_RANK=1 your_docker bash /path/to/ep32.sh'
```

约束：`num_ranks % DG_MEGA_NNODES == 0`；两机 `MASTER_PORT` 相同且未被占用；日志分别落两机本地（`master_node0.log` / `master_node1.log`），不要只在一台汇总。跨机 LL 记得同时设 `DEEPEP_ENABLE_LL_LAYERED_OPT=0`；`DEEP_EP_NORMAL_MNVL=1` 是 HT ref 的拓扑开关，实测单独设置并不能解决 LL 的 VMFault。

### 4.6 结果核对与常见坑

每个用例检查：

- `SymmBuffer ipc:` / `SymmBuffer fabric:` —— 确认实际传输路径；
- `[REF-FW] DG_REF_MODE=... -> low_latency/normal` —— 确认 ref 模式；
- `test rank N async mode True PASS` 共 `num_ranks` 条，`FAIL` 为 0；
- `speedup (ref_min / fused_min)` 用于性能对比，共享机有干扰时以 `ref_min` 为准。

| 现象 | 原因 / 处理 |
|---|---|
| `DG_MEGA_PEER_MEMORY=rpc` 抛 "no fabric buffer bindings" | whl 里的 `_C` 没有 fabric 绑定：旧 whl，或由旧 DTK（26.04 等，缺 `<hip/hip_hsa_ext.h>`）构建。`/tmp` 下看 `fabric_peer_memory`：`False` 时换 DTK 26.10+ 重编；旧 DTK 上只能走 IPC |
| 16 / 32 卡 HT ref `Invalid address access: (nil)` VMFault | 缺 `DEEP_EP_NORMAL_MNVL=1` |
| 32 卡 DeepEP NVL buffer 容量断言 | `DG_DEEPEP_BUFFER_BYTES=4e9` |
| LL ref rocshmem 初始化失败 | `ROCSHMEM_IPC_MNVL=1` + `ROCSHMEM_HEAP_SIZE=7000000000` |
| 16 / 32 卡 LL 在 `deep_ep.Buffer` 创建后 `Invalid address access` VMFault | 缺 `DEEPEP_ENABLE_LL_LAYERED_OPT=0`；单设 `DEEP_EP_NORMAL_MNVL=1` 无效 |
| 专家数意外翻倍 | 没设 `DG_TEST_SHAPE`，默认 `num_ranks*48` |
| 多机 NCCL 卡在 init | 两机 `MASTER_ADDR` / `MASTER_PORT` 不一致、端口被占、或 launcher 没同时起 |
| 显存 OOM / 挤崩他人服务 | `hy-smi` 显示 VRAM 被静态预留，等空闲再跑（见 4.1） |

## 5. Decode phased 后端（PD 分离 D 端专用）

### 5.1 定位与限制

decode phased 是 **LL 家族在小 token decode 场景的替代实现**：源驱动 dispatch、全 grid 相位屏障、
3 CTA/CU、pair32 权重布局、独立量化 phase、packed scatter 与 fused completion。
它**只替代 LL**，不替代 HT；大 token 请继续走原有 unified LL/HT 自动分档。

> **仅支持 PD 分离部署中单独部署的 D 实例，在 D 端进程启动时决定。**
> **PD 混合模式暂不支持**：同一实例同时承载 prefill 与 decode（或同一批请求 token 数跨越
> LL/HT 交叉点）时不要开启，请保持 `MEGAMOE_W8A8_DECODE_OPT_ENABLE=0` 走 unified LL/HT + w6 权重。

原因：后端由进程级环境变量/容量阈值决定，权重打包（`pair32` 7D vs `w6` 6D）和 `SymmBuffer` 尾部字段
在启动时一次性确定，运行期不能按请求切换。所有 rank 必须使用**相同**的容量和 env，并使用同一份权重；
否则 launcher 会直接 `TORCH_CHECK` 报错，不会静默产出错误结果。

当前编译实例覆盖 **FP8、非 INT8、非 ring**；decode shape 为：

- step5：`topk=8 / hidden=4096 / ih=1536`
- V4.1：`topk=6 / hidden=5120 / ih=2304`
- V4.1 topk3：`topk=3 / hidden=5120 / ih=2304`

每个 rank 的专家数支持 1–256，rank 数支持 1–64。超过 64 个专家时，每个 lane 可处理多组专家。命中已编译拓扑时使用专用实例，其它兼容拓扑使用通用实例并从 launch 参数读取拓扑。V4.1 直接分发的条件见 §5.6。

其它 shape 即使 env 打开也会自动走原 unified 路径，权重仍是 w6。

### 5.2 开启方式（仅 D 实例）

```bash
# D 实例：所有 rank 在进程启动前设置，P 实例保持默认即可。
# 不设置 MEGAMOE_W8A8_DECODE_OPT_ENABLE 时按容量自动：
#   num_max_tokens_per_rank <= MEGAMOE_W8A8_DECODE_OPT_THRESHOLD（默认 256）则开启。
# 如需强制关闭：
# export MEGAMOE_W8A8_DECODE_OPT_ENABLE=0
# 如需强制开启（不受容量阈值限制）：
# export MEGAMOE_W8A8_DECODE_OPT_ENABLE=1
export MEGAMOE_W8A8_DECODE_OPT_THRESHOLD=256   # 自动开启阈值
export DG_MEGA_DECODE_MAX_CAP=256              # 仅告警阈值
export DG_MEGA_DISABLE_RING=1                   # decode 要求非 ring pool

# A/B 用：复现 Step5 原始调度；默认调度已是最优，不要在生产设置
# export DG_MEGA_DECODE_VARIANT=phased
```

公开 API 不变：`SymmBuffer` / `get_symm_buffer_for_mega_moe` /
`transform_weights_for_mega_moe` / `fp8_mega_moe` 都没有新增后端参数。
命中 decode 判定时，Python 侧自动改用 pair32 权重打包并在 local buffer 尾部追加
`decode_route_buffer` 与 `decode_l1_activation_buffer`；未命中时分配量与原来逐字节相同，
HT 部署不受影响。

如果要在同一个 D 实例上切回 unified，必须设 `MEGAMOE_W8A8_DECODE_OPT_ENABLE=0` **并重新调用**
`transform_weights_for_mega_moe` 生成 w6 权重；仅改 env 而不换权重会被 launcher 拒绝。

#### 5.2.1 框架层调用顺序注意（sglang-das）

**权重打包发生在 SymmBuffer 之前**：

1. 模型加载阶段，`process_weights_after_loading` 调用
   `build_mega_moe_experts_weights(layer)`；
2. 该函数内部调用 `transform_weights_for_mega_moe(...)` 决定 pair32/w6；
3. 第一次 forward 才调用 `_get_mega_moe_symm_buffer(...)` 创建 buffer。

因此自动阈值模式下，权重打包时拿不到真实的 `num_max_tokens_per_rank`。如果框架不处理，
`transform_weights_for_mega_moe` 会按默认容量 **256** 打包：

- 实际容量 `<= 256`：默认值与实际一致，可以工作；
- 实际容量 `> 256`（例如 4096）：权重被打成 pair32，但 buffer 按真实容量自动关闭 decode，
  会变成 “pair32 权重 + 无 decode tail”，launcher 直接报错。

框架层若要保持自动阈值，必须在打包权重前把真实容量同步给 DeepGEMM，例如在
`build_mega_moe_experts_weights()` 开头加：

```python
import deepgemm.mega as _dg_mega

_dg_mega.set_megamoe_w8a8_decode_opt_max_tokens(
    envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
)
```

这样 buffer、权重打包和 launcher 会使用同一个容量。`SymmBuffer.__init__` 本身也会调用
`set_megamoe_w8a8_decode_opt_max_tokens`，所以如果某个框架是先创建 buffer、后打包权重，就不需要额外调用。

如果暂时不改框架层，则只能显式设置：

- 容量 `> 256`：`MEGAMOE_W8A8_DECODE_OPT_ENABLE=0`，使用 w6 / unified；
- 确认要 decode：`MEGAMOE_W8A8_DECODE_OPT_ENABLE=1`，此时不受容量阈值影响。

### 5.3 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `MEGAMOE_W8A8_DECODE_OPT_ENABLE` | 按容量自动 | `0` 关闭 decode，回到 unified LL/HT + w6；`1` 强制在命中实例时使用 phased kernel；不设置时按下一行阈值自动 |
| `MEGAMOE_W8A8_DECODE_OPT_THRESHOLD` | `256` | 自动开启的容量阈值：`num_max_tokens_per_rank <= 256` 时默认开启 |
| `MEGAMOE_W8A8_DECODE_INTERLEAVE` | `0` | `1` 启用 V4.1 phased decode 权重交错打包。在导入 DeepGEMM 前设置，打包后固定专家位置（见 §5.6） |
| `MEGAMOE_W8A8_DECODE_GROUPED` | `1` | 开启交错布局后，每 rank 有 1–256 个专家时尝试局部表。在导入 DeepGEMM 前设为 `0` 可跳过局部表，普通交错布局仍可使用 8-bit 或无损 6-bit |
| `MEGAMOE_W8A8_DECODE_COMPACT_CARRIER` | `0` | FP8 phased decode 加载权重时尝试无损 6-bit 打包。使用固定专家布局时可设为 `1`，在导入 DeepGEMM 前设置 |
| `DG_DECODE_PALETTE_FIXTURE` | `0` | FP8 单测专用。设为 `1` 将合成 L1/L2 权重映射到可编码值，保留符号和逐通道 scale |
| `DG_MEGA_DISABLE_RING` | 不设时自动选路 | 运行 phased decode 时设为 `1`，使用非 Ring pool。按变量是否存在判断，恢复自动选路须清除变量 |
| `DG_MEGA_CFG_VERBOSE` | 未设置 | 输出到 stderr。交错布局同时核对 `decode_interleaved`、`decode_weight_bits`、`decode_grouped` 和 `decode_fixed32` |
| `DG_MEGA_DECODE_MAX_CAP` | `256` | 容量告警阈值：超过时每个 rank 打一条 `[megamoe][WARNING]`，**不切换后端** |
| `DG_MEGA_DECODE_VARIANT` | 默认调度 | `phased` 为 Step5 基线调度，并关闭 V4.1 的直接分发。仅用于 A/B |
| `DG_MEGA_DECODE_BM` | 按实际 token 数自动选择 | A/B 时可指定 `16`、`32` 或 `48`。直接分发要求 BM16 |
| `DG_MEGA_BUILD_DECODE` | `1` | 编译期开关；`0` / `DG_MEGA_SKIP_DECODE=1` 不编入 decode 实例 |

`DG_MEGA_DECODE_MAX_CAP` 不参与后端选择：权重和 buffer 是按 env + 容量阈值 + shape 决定的，
若运行期因容量自动回退到 unified，就会用 pair32 权重喂 w6 kernel，属于静默错结果。
因此容量超限只告警，真正改变后端的是 `MEGAMOE_W8A8_DECODE_OPT_ENABLE` / 阈值。

### 5.4 原权重布局的实测性能与容量建议

以下数据为交错布局引入前的默认 HT 与强制 decode 对比。交错布局的使用方式见 §5.6。

s7（8 rank × 64CU，`dev_llbn512_1126`，2 轮，取每 rank median 的中位数；单位 ms）：

| shape | tok | 默认 HT | 强制 decode | decode 相对默认 |
|---|---:|---:|---:|---:|
| step5 | 128 | 0.7886 | **0.6899** | **−12.5%** |
| step5 | 256 | **0.7929** | 1.2918 | **+62.9%** |
| V4.1 topk6 | 128 | 1.1956 | **1.1413** | **−4.5%** |
| V4.1 topk6 | 256 | **1.2380** | 1.8943 | **+53.0%** |

128 token 时 decode 仍有收益；**256 token 已明显退化**。当前自动阈值仍按用户要求默认 **256**，
因此 256 会被默认选中。生产上若以 256 为主，应把
`MEGAMOE_W8A8_DECODE_OPT_THRESHOLD` 降到 **128**，或设
`MEGAMOE_W8A8_DECODE_OPT_ENABLE=0` 换回 w6 权重。
完整数据与日志见 `megamoe/perf_history.md`、`megamoe/decode_phased_migration_plan.md` §11。

### 5.5 FP8 权重的无损 6-bit 打包

本节以原 pair32 布局为例。使用交错布局时，请按 §5.6 配置。

`MEGAMOE_W8A8_DECODE_COMPACT_CARRIER=1` 适用于**固定专家布局**的 FP8 phased decode。所有 rank 在导入 DeepGEMM 前设置该变量。库在加载阶段检查本 rank 的 L1/L2 pair32 权重，只有两组权重都可由码表无损表示时，才将每 16 字节压成 12 字节并写入原分配的前缀。任一组含无法编码的字节时，本 rank 的 L1/L2 一起保留 8-bit FP8 pair32，继续使用 phased decode。权重数值和逐通道 scale 保持原样。

框架可继续按原 shape 共享权重张量。加载阶段会增加一次性的 GPU 编码、结果检查和临时显存，编码成功时还会将紧凑数据复制回原分配。权重的常驻分配大小与 pair32 相同。前向从同一存储取得紧凑 view，GPU 读取更少的权重字节，并在 GEMM 前将字节还原为 FP8。

**单测配置**

| 用例 | `DG_DECODE_PALETTE_FIXTURE` | `MEGAMOE_W8A8_DECODE_COMPACT_CARRIER` | 日志预期 |
|---|---|---|---|
| 合成权重，验证压缩 | `1` | `1` | `decode_weight_bits=6` |
| 同一合成权重，pair32 对照 | `1` | `0` 或不设置 | `decode_weight_bits=8` |
| 默认随机权重，验证不可编码时的回退 | 不设置 | `1` | 出现不可编码字节时为 `decode_weight_bits=8` |
| 默认随机权重，pair32 基线 | 不设置 | 不设置 | `decode_weight_bits=8` |

`DG_DECODE_PALETTE_FIXTURE` 只供单测使用。融合和 DeepEP + DeepGEMM golden 共用映射后的权重。以下示例用已安装的 wheel 运行 V4.1 EPLB topk6，覆盖 8 卡、32 tokens/rank 的均衡与 skew2。测试 topk3 时使用 `DG_TEST_SHAPE=5120,2304,3,160`。

```bash
for hot_mult in 0 2; do
  DG_HOT_MULT="$hot_mult" DG_TEST_SHAPE=5120,2304,6,416 \
    MEGAMOE_W8A8_DECODE_INTERLEAVE=0 \
    DG_DECODE_PALETTE_FIXTURE=1 MEGAMOE_W8A8_DECODE_COMPACT_CARRIER=1 \
    MEGAMOE_W8A8_DECODE_OPT_ENABLE=1 DG_MEGA_DISABLE_RING=1 \
    BENCH_FUSED_CUDAGRAPH=1 DG_MEGA_CFG_VERBOSE=1 \
    HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    timeout 180 python3 op_test/test_mega_moe_fp8.py 8 32
done
```

启动前用 `hy-smi` 确认目标 GPU 空闲。验证时检查每个 rank 的 `DECODE`、`decode_weight_bits` 和 golden `PASS`，skew2 另检查 `[HOT_RECV_VERIFY]` 的热 rank 接收量约为均衡平均值的 2 倍。比较 6-bit 和 pair32 性能时，两侧使用相同 shape、seed、路由和 graph 配置。

### 5.6 V4.1 decode 权重交错布局

`MEGAMOE_W8A8_DECODE_INTERLEAVE=1` 在加载时启用跨专家的 FP8 权重交错打包，默认关闭。适用于 V4.1 phased decode（`hidden=5120 / ih=2304`，topk6 或 topk3）。总专家数须能被 EP 大小整除，每个 rank 可有 1–256 个专家，支持奇数。SGLang 可沿用原有接口和调用顺序。

EP8 的 topk6/e416 和 topk3/e160 保留编译期特化。其他专家数由内核读取运行时配置。例如从 topk6/e416 改为 topk6/e408 时，框架按每 rank 51 个专家重新分配缓冲区并从原始权重重新打包。包含通用实例的 wheel 无需重编。

使用默认调度时，EP8、每 rank 至多 64 个专家、缓冲区容量为 32 或 4096、当前 rank 实际 token 数至多 32 且命中 BM16，即可走直接分发，日志显示 `decode_fixed32=1`。其他支持的配置继续使用交错权重。64 CU 下，命中编译期 EPLB 拓扑、直接分发与局部表编码时，可重叠 G1、量化和 G2。两层 GEMM 自动流水读取并解码局部表权重。

BM 分档按实际 token 数决定。原生 64 CU、EP8 的 topk3/e160 交错路径从 80 token 起选 BM32，topk6/e384 和 topk3/e128 从 95 token 起选 BM32。其余 V4.1 配置从 96 token 起选 BM32。达到 128 token 时选 BM48。

在 decode 服务启动前为所有 rank 设置以下变量。已启用 phased decode 的服务可沿用原有后端配置。这里显式启用 phased decode，预分配容量为 4096 时也能用于小批量 decode。

```bash
export MEGAMOE_W8A8_DECODE_OPT_ENABLE=1
export DG_MEGA_DISABLE_RING=1
export MEGAMOE_W8A8_DECODE_INTERLEAVE=1

# 使用 8-bit 权重接口，默认尝试局部表
unset MEGAMOE_W8A8_DECODE_COMPACT_CARRIER MEGAMOE_W8A8_DECODE_GROUPED
# 如需额外尝试无损 6-bit 权重接口
# export MEGAMOE_W8A8_DECODE_COMPACT_CARRIER=1
# 如需关闭两种位宽的局部表压缩，另设
# export MEGAMOE_W8A8_DECODE_GROUPED=0
```

- 所有 rank 在导入 DeepGEMM 前设置相同的开关，使用同一版本的 DeepGEMM 扩展和相同的共享缓冲区容量。各 rank 的实际 token 数可以不同。
- 允许无损 6-bit 打包时，须 L1/L2 都通过 6-bit 码表检查才会使用 6-bit 接口。任一矩阵未通过时，两者一起回退到 8-bit 接口。若两者都能使用局部表，回退后仍保留局部表编码。常驻权重分配仍为原大小。
- 运行时可改变 token 路由。打包后必须固定专家位置，不能单独迁移、替换或切片专家权重。若重新分配专家，须从原始权重按新位置整体重新打包。框架可继续使用完整存储的连续别名。
- 如需恢复原权重布局，清除 `MEGAMOE_W8A8_DECODE_INTERLEAVE`，重启所有 rank 并从原始权重重新加载。仅修改已启动进程的环境变量无法切换布局。
- 启动验证时可设 `DG_MEGA_CFG_VERBOSE=1`，在 stderr 核对 `-> DECODE`、`decode_interleaved=1`、`decode_weight_bits=8` 或 `6` 和 `decode_grouped`。性能测试前清除该变量。

#### 局部表和实际权重读取量

交错布局默认在加载时逐层、逐 rank 尝试局部表。对 K 方向的每 16 个 E4M3FN 字节，在 16 张预定义表中寻找一张能精确表示所有绝对值的表。每张表有 8 个位置。每个值保留 3 位下标和 1 位符号，另为该组记录 4 位表号。乘法前还原原始 FP8 字节，包括负零。逐通道 scale 保持不变。8-bit 接口独立检查局部表，6-bit 接口还须通过原有 6-bit 码表检查。

每层每个 rank 的两组权重都能精确打包时，日志显示 `decode_grouped=1`。每 64 个专家划为一个窗口，最后一个窗口按实际专家数打包。任一组无法表示或关闭局部表时，两组都使用普通交错格式，再依照是否开启 6-bit 及其码表检查结果决定使用 8-bit 或 6-bit。结构化模型权重和随机权重可能命中不同的路径。开启局部表会增加一次加载检查，前向没有逐组格式分支。

`decode_weight_bits` 表示所用的权重接口。核算读取量时还需检查 `decode_grouped`。下表按一个专家的两次矩阵乘各读一遍权重计算，单位为字节。表中不含激活、scale、缓存影响和多行块的重复读取。框架的原尺寸权重载体保留完整分配，未使用的尾部不会参与矩阵乘。

| 编码 | L1 | L2 | 合计 |
|---|---:|---:|---:|
| 交错 8-bit | 23,592,960 | 11,796,480 | 35,389,440 |
| 交错 6-bit | 17,694,720 | 8,847,360 | 26,542,080 |
| 局部表的带符号下标 | 11,796,480 | 5,898,240 | 17,694,720 |
| 局部表的表号 | 737,280 | 368,640 | 1,105,920 |
| 局部表合计 | 12,533,760 | 6,266,880 | 18,800,640 |

graph replay 回归脚本 `op_test/test_mega_moe_decode_interleaved.py` 接收 `topk`（3 或 6）。`--experts-per-rank` 覆盖默认的 EPLB 专家数，`--grouped` 生成可被局部表精确编码的权重。用 `DG_TOKEN_COUNTS` 指定 4 或 8 个 rank 的实际 token 数，`DG_MAX_TOKENS` 覆盖缓冲区容量。启用 `--grouped` 时须保持 `MEGAMOE_W8A8_DECODE_GROUPED` 启用。与框架参考对比和计时使用 `op_test/test_mega_moe_fp8.py`。

## 附：查证索引

| 想查什么 | 位置 |
|---|---|
| 构建开关 / 架构解析 | `setup.py:771-835`、`setup.py:233-241` |
| fabric build config / buffer API | `csrc/megamoe/mega_moe.cu:1635-1653`、`:229-309`、`:1700-1711` |
| LL/HT 分档与运行时开关 | `csrc/megamoe/mega_moe.cu:577-631` |
| peer memory 选择与校验 | `deepgemm/mega/mega_moe.py:79-140` |
| Decode phased 判定 / 告警 | `deepgemm/mega/mega_moe.py:110-193`、`csrc/megamoe/mega_moe.cu:720-781` |
| Decode phased 实现 | `csrc/megamoe/kernels/decode_phased/`、`megamoe/decode_phased_migration_plan.md` |
| 测试脚本默认值 / 环境变量 | `op_test/test_mega_moe_fp8.py:30-115` |
| 多机启动 / shape 覆盖 | `op_test/test_mega_moe_fp8.py:1730-1780` |
