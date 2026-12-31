# MegaMoE 自动调优（Tune）使用说明

这套工具按 Token 数量为 MegaMoE 挑选内核配置。离线多卡测试将通过精度与性能门槛的结果保存到 JSON 配置表。线上推理时按表选核，找不到合适配置就回退 C++ 默认逻辑。

> **当前状态说明**
> - **WFP4A8 Push Decode** 已接入 gfx938（支持 V4.1、V4.2 特化及对齐形状 Generic 兜底）。CTA 数由各 tile 固定，原 Pull 的 `overlap_threshold` 和 `pull_blocks` 已退役，支持可选 `split_k_threshold`。配置表位于 `deepgemm/mega/configs/gfx938/wfp4a8/ipc/hipc_n32_tile256_bf8/decode_phased/`。
> - **WFP4A8 Prefill** 支持 BM64、Packed8、NG1 特化实例，分别调优 FP8、INT8 和 BF16 回传。通用融合路径使用原生默认调度。使用流程见 [Prefill 调优](#prefill)。
> - FP8、INT8、W4A8 沿用原有路径。
> - 如果要把其他精度接入这套调优流程，请看 [**接入指南（ADAPTATION_GUIDE.md）**](ADAPTATION_GUIDE.md)。

---

## 一、文件都在哪、各自干什么

| 路径 | 作用 |
| :--- | :--- |
| `csrc/megamoe/core/` | C++ 内核登记表、自动命名与启动参数定义 |
| `csrc/megamoe/codegen_aot_whitelist.py` | 打包发版时，根据 JSON 配置表自动过滤掉没用到的核，减小安装包体积 |
| `deepgemm/mega/tune/` | Python 运行时查表器、初始化布局策略、以及命令行查看工具 `inspect` |
| `op_test/mega_tune/runners.py` | 各精度的测速适配器（负责建 Buffer、造权重、算标准参考值、启动算子） |
| `op_test/mega_tune/driver.py` | **调优总入口**：检查卡是否空闲、拉起多卡测速、防卡死自动重启、最后自动生成配置表 |
| `op_test/mega_tune/worker_bench.py` | 实际跑多卡测速的工作进程（自动做精度校验和冷缓存测速） |
| `op_test/mega_tune/aggregate_configs.py` | 把测速结果 CSV 汇总成 JSON 配置表，并生成对比报告 |
| `op_test/mega_tune/tests/` | 框架自检测试（改代码后跑一遍确认没改坏） |

---

## 二、标准调优流程（4 步走）

1. **全量编译**：用默认的 `DG_MEGA_BUILD_MODE=tune_full` 编译，把所有候选核都编进去。
2. **多卡跑测速**：用 `driver.py` 跑指定的场景 YAML。脚本会自动检查 GPU 是否空闲，自动把原来的 C++ 默认核（`__cpp_heuristic__`）一起拉进来当基准，按不同 Token 数测精度和耗时，结果实时追加到 `raw_results.csv`。
3. **自动出配置表**。测速结束后，`driver.py` 会自动调用 `aggregate_configs.py`。
   - 过滤精度不达标、热点路由退化超过 3% 或综合分数退化超过 0.5% 的候选。
   - 某个 Token 档位没有候选通过时，明确记录“回退到 C++ 默认”。
   - Decode 生成 Exact、Shape、DEFAULT 三级 JSON。WFP4A8 Prefill 仅生成按容量区分的 Exact 表。
4. **验证与精简打包**：用 `inspect` 检查查表结果；确认无误后，发版时加上 `DG_MEGA_BUILD_MODE=release_pruned`，只编译配置表里用到的核，大幅减小编译时间和 `.so` 体积。

WFP4A8 支持通过 `init_policy_CU<cu>.json` / `init_policy.json` 自动在 Push Decode（V4.1、V4.2 及 `H/IH % 256 == 0, 1 <= TopK <= 32` 通用对齐形状，EP ≤ 8，epr ≤ 128，容量 ≤ 512）与 BM64 Prefill 之间按容量切换；也可通过 `wfp4a8_decode=True/False` 或 `DG_MEGA_WFP4A8_DECODE=1/0/auto` 显式覆盖。使用 `cases/wfp4a8_unified_cases.yml`（`buffer_layout: auto`）可一次调优全 Token 区间（1..8192）并自动产出 Decode/Prefill 全部配置表与切换阈值。超出 Decode shape 或容量时，调用方可通过 `wfp4a8_decode=False` 创建 Prefill buffer。运行期配置缺失或失效时，dispatcher 回退到同一 Push 布局的 C++ 启发式。

同一 EP 组须使用一致的 buffer 容量和调用顺序，空 rank 也须参与每次调用。一个 buffer 上的 preprocess、forward 和 graph replay 应在同一 stream 顺序执行，或用 event 建立依赖。Push 依赖 IPC 远端原子计数及常驻网格同步，共享设备上的其他 kernel 可能影响 CTA 驻留和计时。

IPC 按每个专家最多接收 `EP × capacity` 个 token 预分配输入和路由元数据。E384、H5120、IH2304 下，EP4 和 EP8 的 IPC 都约为 496 MiB/rank（容量 256）或 992 MiB/rank（容量 512）。部署时按 graph 桶所需的容量分配，并重新编译扩展以使用 Push 的 buffer 布局和 tactic registry。

---

## 三、常用命令速查

### 1. 查看当前已登记的候选核和查表结果（`inspect`）

不需要起多卡进程，单卡甚至指定参数就能直接看当前有哪些核、占多少寄存器、各 Token 数会选中哪个核：

```bash
# 直接查本机设备
python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --shape 6,5120,2304 --experts 384 --ep 8 \
  --tokens 1,4,16,32,64,128,256,512

# 不探测 GPU，手动指定架构和 CU 数（跳过硬件属性查询）
python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --arch gfx938 --num-cus 72 \
  --shape 6,5120,2304 --experts 384 --ep 8 --no-hw-query
```

> 提示：如果只编了 MegaMoE（`DG_BUILD_ONLY_MEGAMOE=1`）而没有编 `deepgemm.op`，直接运行 `python3 -m deepgemm.mega.tune` 可能会提示缺少 `deepgemm.op`，请确保环境中已安装完整 `deepgemm` 或先编出 `deepgemm.op`。

### 2. 启动多卡离线调优（`driver.py`）

等某个精度按 [ADAPTATION_GUIDE.md](ADAPTATION_GUIDE.md) 接入后，用下面命令跑调优：

```bash
# 标准跑法（默认冷 L2 缓存测速，贴近真实推理场景）
python3 op_test/mega_tune/driver.py \
  --cases op_test/mega_tune/cases/wfp4a8_decode_cases.yml \
  --output-dir /tmp/mega_tune_out \
  --cache-mode cold \
  --warmup 5 --iters 20 --repeats 5

# 如果卡正忙，让脚本自动等待卡空闲后再开始
python3 op_test/mega_tune/driver.py \
  --cases op_test/mega_tune/cases/wfp4a8_decode_cases.yml \
  --output-dir /tmp/mega_tune_out \
  --wait-gpu-idle

# 中途中断或超时后接着跑（会自动核对构建版本、硬件和测速参数，防止混入旧数据）
python3 op_test/mega_tune/driver.py \
  --cases op_test/mega_tune/cases/wfp4a8_decode_cases.yml \
  --output-dir /tmp/mega_tune_out \
  --resume
```

常用开关一览：
- `--only-cases name1,name2`：只跑 YAML 里指定的几个用例。
- `--adaptive-anchors`：Token 档位很多时开启，先测几个关键点，只有发现换核拐点时才加密测试中间档位，省时间。
- `--check-rank-imbalance`：顺便测一下“某张卡分到 0 个 Token”的极端情况，确保不会卡死或出 NaN。
- 默认按设备编号检查两次利用率。设备繁忙时可用 `--wait-gpu-idle` 等待。采样失败或缺卡会报错，确认设备空闲后可显式用 `--skip-idle-check` 跳过。
- `--startup-timeout 300` 控制首次心跳和每个 Token 档位的准备超时，单位为秒。
- `--candidate-timeout 60` 控制候选执行和退出超时，单位为秒。只有有效的候选心跳超时才记录 `TIMEOUT_HANG` 并自动续测。启动、准备、退出或心跳丢失导致的超时会终止任务并报错。
- `--emit-only`：不跑 GPU，直接用目录里已有的 `raw_results.csv` 重新生成 JSON 和报告。
- `--no-prune`：关闭寄存器溢出、分块利用率和首轮性能筛选。所有 rank 仍须满足 CTA 驻留要求，以免全网格同步挂起。

<a id="prefill"></a>
### WFP4A8 Prefill 调优

用 [统一用例](cases/wfp4a8_unified_cases.yml) 比较 Decode 和 Prefill。在两者都支持的档位，自动选路遵循统一离线调优生成的阶段策略。创建 SymmBuffer 时按对齐容量选择阶段，每次前向按实际输入行数 T 在该阶段内选核。

原 CU72 Prefill 表中的 `b512_fp8`、`b1024_fp8` 和 `b8192_fp8` 对应旧实例。原始文件保留为 `.json.retired`，不会参与 AOT 裁剪、打包或选核。该设备重新调优前，Prefill 使用原生默认实例。更新时请在目标设备上用新扩展重新生成并回放，不能直接替换旧表中的实例名。

用 [Prefill 专用用例](cases/wfp4a8_prefill_cases.yml) 分别调优三种回传格式。专用任务固定 `wfp4a8_decode=False`，仅生成按容量隔离的 Prefill 表。默认 FP8。可通过 YAML 顶层或单个 case 的 `return_format` 选择格式，命令行 `--combine-dtype` 优先。统一和 Decode 任务都不接受该覆盖项。每次更换格式或拓扑时使用独立的输出目录，重新生成配置时保持同样的选项。

```bash
# 在目标设备检查 V4.1 EP8 容量为 1024 时的候选和实际调度参数
python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --buffer-layout wfp4a8_prefill --shape 6,5120,2304 \
  --experts 384 --ep 8 --capacity 1024 --tokens 256,1024

# 单独测 V4.1 EP8、CAP1024 的 INT8 回传
mkdir -p .dev/runs
out=$(mktemp -d .dev/runs/mega-prefill.XXXXXXXX)
python3 op_test/mega_tune/driver.py \
  --cases op_test/mega_tune/cases/wfp4a8_prefill_cases.yml \
  --combine-dtype int8 \
  --only-cases v41_ep8_cap1024 --output-dir "$out" --config-root "$out/configs" \
  --cache-mode cold --warmup 5 --iters 20 --repeats 5 --check-rank-imbalance

# 在 64 CU 设备回放本次生成的表，检查实际加载路径及候选来源
table="$out/configs/gfx938/wfp4a8/ipc/hipc_n32_tile256_bf8/wfp4a8_prefill/E384_EP8_TK6_H5120_IH2304_CAP1024_CU64_int8.json"
test -f "$table" && DG_MEGA_CONFIG="$table" python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --buffer-layout wfp4a8_prefill --shape 6,5120,2304 \
  --experts 384 --ep 8 --capacity 1024 --tokens 1024 --combine-dtype int8
```

- YAML 每个 case 可指定 `capacity`，省略时取最大 T。向上对齐至 64 后校验所有 T。每个容量用不同的 case 名。`raw_results.meta.json` 记录各 case 的容量、输入布局、回传格式、已编译候选和空 rank 检查选项。Prefill 预处理统一写入 K8。共享 CSV 的 `input_bucket` 仅标记初始化时的首选调度，1024 对应常规调度（ID 保留 `matrix`），8192 对应 L2 与 Combine 重叠（`overlap`）。同一回传格式下，各模型已注册的调度共同参与选优。GEMM 按实际有效行数选择分块。旧 `m80` 表需要重新调优。
- V4.2 EP8 特化固定使用 NG1，允许不设置 `W4A8_L1_NGROUP` 或显式设为 1。命中特化时设置 NG4 会报错。
- WFP4A8 Prefill Generic 默认使用 NG1（每 256 列一组），与实际 token 数无关。可用 `W4A8_L1_NGROUP` 显式指定 1 至 4，要求 IH 能被 `256 × NGROUP` 整除。
- 传入原始 FP4 编码和通道级 FP32 缩放因子，在初始化时调用 `transform_weights_for_mega_moe(..., mode="wfp4a8", tile256=True)` 生成 Packed8 权重。默认只分配原始权重。显存允许时，可传入 `wfp4a8_prefill_cache=True`，额外常驻一个等大的权重平面，保存后四个 wave 使用的预展开 BF8 片段。V4.2 EP8、V4.1 EP8、V4.1 EP4 每层每卡分别增加 576、810、1620 MiB，不含转换时的临时空间。
- 若当前形状有可用的缓存实例，离线调优在计时前打包双平面权重。普通实例读平面 0，ID 中带 `_cache_` 的实例在大分块上同时使用平面 1。V4.2 EP8 支持 FP8 缓存实例，V4.1 支持 FP8、INT8。BF16 始终读取原始权重。`--cache-mode` 只控制计时前的硬件缓存状态。
- 运行时同一 SymmBuffer 可以服务不同层。Dispatcher 按本次权重选择同一桶内的合法候选，单平面跳过缓存实例，双平面可以使用两类实例。显式指定缓存实例须传入双平面权重。没有合法表项时，C++ 对已打包双平面且 T ≥ 2048 的特化优先查找缓存实例，其他情况使用原始权重。旧的单平面表仍会选择普通实例，如需比较两种读取方式请重新调优。
- Runner 固定 NG1，使用 Prefill CI 的分组 FP8 参考。先在均衡输入上逐 rank 校验有限值、余弦 ≥ 0.999 和相对 L2 ≤ 0.03。再对均衡与热点两种路由计时，分数为 0.6 × 均衡中位数 + 0.4 × 热点中位数。快速筛选、Stage 1 和 Stage 2 的 Graph 均捕获一次预处理和一次前向，包含 Prepare、通信、GEMM 与 Combine。C++ 默认与候选使用相同口径。权重打包、Graph 捕获和冷缓存清理不计时。成功行必须有 `includes_preprocess=1`。请用新目录调优，旧成绩不能用于续调或重新聚合。`--check-rank-imbalance` 在写入 OK 之前检查每个候选在含空 rank 的输入上有无 NaN 或 Inf，失败与超时的候选不参与选优。
- Stage 2 搜索 `num_dispatch_ctas` 以及成对的 `prepull_experts`、`pull_ctas`。省略该对参数使用本档默认值，0/0 关闭预拉取。运行前清除 `W4A8_GRID`、`W4A8_NDISP`、`W4A8_WFP4A8_W8`、`W4A8_L1_PREPULL_EXPERTS` 和 `W4A8_L1_PULL_SMS` 等手动覆盖。
- 配置按容量、拓扑、CU 与回传格式隔离。FP8 沿用 `_CU64.json`，INT8 和 BF16 分别以 `_CU64_int8.json` 和 `_CU64_bf16.json` 结尾。在同一容量内按本地实际行数 T 向上查找首个不小于 T 的桶。例如表中相邻桶为 3584 和 4096 时，3721 复用 4096 的配置，实际仍处理 3721 行。未指定的启动参数由 C++ 按实际 T 补齐。零行、超过末桶、元数据不匹配、显式回退或该桶无合法候选时走同阶段 C++ 默认，不跨桶搜索。建议将容量本身列入调优点。发布前另测含预处理的完整前向并核对各 rank 的派发。

### 3. 多机调优（`torchrun` + HIP Fabric）

`worker_bench.py` 会自动识别 `RANK` / `WORLD_SIZE`，多机直接用 `torchrun` 拉起并加上 `--transport fabric` 即可：

```bash
torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=<主节点IP>:29561 \
  op_test/mega_tune/worker_bench.py \
  --case-name ep16_case \
  --quant-mode <已接入的精度> --transport fabric \
  --num-experts 384 --num-ranks 16 --num-topk 6 --hidden 5120 --intermediate-hidden 2304 \
  --tokens 1,4,16,64,256 \
  --cache-mode cold --output-csv /tmp/mega_tune_ep16/raw_results.csv
```

> 注意：具体能跑多大 EP 取决于该精度内核本身支持的卡数上限。

### 4. 单独把 CSV 汇总成 JSON 配置表（`aggregate_configs.py`）

```bash
python3 op_test/mega_tune/aggregate_configs.py \
  --input-csv /tmp/mega_tune_out/raw_results.csv \
  --config-root deepgemm/mega/configs \
  --report-md /tmp/mega_tune_report.md
```

默认门禁：
- 每个档位必须有有效的 `__cpp_heuristic__` 基准成绩（否则该档位自动回退 C++ 默认，防止盲目发布）；
- 候选在热点专家偏斜场景下不能比基准慢超过 3%（`--skew-guard-ratio 1.03`）；
- 主选和备选都不能比基准慢超过 0.5%（`--max-regression 0.005`）；
- 相邻档位收益不到 1.5%（`--min-gain 0.015`）时不频繁换核，避免噪声抖动。

### 5. 编译开关（调优包 vs 发版精简包）

```bash
# 调优编译（默认）：编进所有已登记的候选核
DG_MEGA_BUILD_MODE=tune_full python3 setup.py build_ext --inplace

# 发版精简编译：只编译配置表里实际用到的核 + 安全兜底核
DG_MEGA_BUILD_MODE=release_pruned python3 setup.py build_ext --inplace
```

### 6. 线上排障与强制指定内核（环境变量）

| 环境变量 | 用途 | 示例 |
| :--- | :--- | :--- |
| `DG_MEGA_LOG_TACTIC=1` | 打印初始化和每个档位首次选中的核，方便确认线上有没有命中表 | `DG_MEGA_LOG_TACTIC=1 python3 ...` |
| `DG_MEGA_TACTIC` | 调试时强制指定某个核（支持完整名字、JSON 条件、或通配符） | `DG_MEGA_TACTIC="*m16k128_n512x256_w8_s2_c2"` |
| `DG_MEGA_CONFIG` | 临时指定一个外部 JSON 配置文件，不走默认目录查找 | `DG_MEGA_CONFIG=/tmp/my.json` |

> 注意：跑离线调优时**不要**设置 `DG_MEGA_TACTIC` / `DG_MEGA_CONFIG`，脚本检测到后会主动报错拦住，防止污染测速数据。

### 7. 运行框架回归测试

```bash
# 1. C++ 命名与哈希唯一性测试（不需要 GPU）
g++ -std=c++17 -O2 -DDG_MEGA_STANDALONE_TEST -Icsrc/megamoe \
  csrc/megamoe/core/mega_moe_registry.cpp \
  op_test/mega_tune/tests/test_kernel_descriptor_bijection.cpp \
  -o /tmp/test_megamoe_kernel_descriptor
/tmp/test_megamoe_kernel_descriptor

# 2. Python 框架功能测试（查表、回退、聚合、续跑、白名单生成）
python3 op_test/mega_tune/tests/test_tune_framework.py
```
