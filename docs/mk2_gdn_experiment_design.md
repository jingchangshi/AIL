# MK2 A5 调度器源码调研与 GDN Block 公平对照实验设计

> 本文基于固定版本 `simpler@dcb6a367`（`pypto/runtime/src/a5/runtime/`）的实际源码与运行文档编写，并衔接 P0-MK0/MK1 实测基准，供后续 MK2 阶段开展公平对照实验使用。**本轮未实现新的 Device Runtime，也未实现自动 Megakernel Compiler。**

---

## 1. 三种 A5 Scheduler 源码级对比

参考源码路径（`.ail_deps/pypto/runtime/src/a5/runtime/`）：
- **TMR (`tensormap_and_ringbuffer`)**：`tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp`、`tensormap_and_ringbuffer/docs/RUNTIME_LOGIC.md`
- **percounter (`percounter`)**：`percounter/README.md`、`percounter/aicpu/supervisor.h`、`percounter/aicpu/peer_fanout.h`
- **HBG (`host_build_graph`)**：`host_build_graph/aicpu/aicpu_executor.cpp`、`host_build_graph/aicpu/aicore_lifecycle.cpp`、`host_build_graph/docs/RUNTIME_LOGIC.md`

| 维度 | `tensormap_and_ringbuffer` (TMR) | `percounter` | `host_build_graph` (HBG) |
|---|---|---|---|
| **构建与编排位置** | **AICPU 侧**：加载并 `dlopen` `orch.so`（`aicpu_dlopen_count=1`），由 1 个 Orchestrator 线程 + 最多 4 个 Scheduler 线程动态构建并派发。 | **Host 侧构建静态 Calendar + AICPU 初始化**：Host 编译并生成 PGO Calendar（`host_dlopen_count=1`），AICPU Leader 绑定 CntNotify / Peer DMB 后释放 AICore。 | **Host 侧构建紧凑任务图 + AICore Resident Scheduler**：Host 执行 `orch.so` 构建完整任务图并上传（`host_dlopen_count=1`），AICore 常驻调度循环接管就绪队列。 |
| **依赖追踪机制** | `ChipTensorMap` 3 级区域重叠检查（RAW/WAR/WAW），通过 Ring Buffer（4 级嵌套环 `CHIP_MAX_RING_DEPTH=4`）动态流式分配 `TaskDescriptor` 与 GM Heap。 | 静态 Calendar + SRAM `CntNotify`（24-bit 完成计数 + 8 个 sticky defer bits）+ 可选 A5 Peer DMB 通知（`DATA_MAIN_BASE` MTE3 点对点/扇出通知）。 | Host 静态完成 `TensorMap` 扫描（每槽保留约 8.72 MiB 复用），生成紧凑 `SchedulerTaskCatalog` + 就绪收件箱，由 AICore 自主出队/入队并触发后继。 |
| **动态形状与控制流** | **强**：原生支持动态 `T_DYN`、数据依赖分支与流式长序列，无需重排静态 Calendar。 | **受限**：静态 PGO Calendar 强依赖固定图结构与稳定形状（`calendar_hash` 校验拓扑结构一致）；Graph 间隐式串行。 | **中等偏弱（Host 图定型）**：要求 Host 在下发前构建完整任务图（`Task[]` 上限与共享内存镜像受限），但任务间支持常驻核内动态派发，降低 AICPU-AICore 往返开销。 |
| **临时内存复用** | `RetainedTempBump`（per-slot 1024-byte 对齐复用缓冲，稳态 `device_malloc=0`）。 | 同左（共享 `RetainedTempBump` 机制）+ Online PGO Calendar 缓存。 | 同左（共享 `RetainedTempBump`，稳态 H2D 仅限图镜像上传与输入搬运）。 |
| **P0-MK1 实测基准** (`M=K=N=256`, `manual_fine`, Card 2) | Host `2367.0 us` / Dev `129.5 us` / `aicore_wall_us=NOT_RUN`；`pmu.csv` 可得。 | Host **`316.1 us`** / Dev **`58.6 us`** / AICore **`9.4 us`**；`pmu.csv=NOT_RUN`。 | Host `412.3 us` / Dev `168.8 us` / AICore `86.1 us`；`pmu.csv` 可得。 |
| **适用定位（已批准决策）** | **P1 功能开发默认 Runtime**（算子覆盖与动态性最全）。 | **静态 Megakernel 性能研究**（Host/Dev 开销最低，Peer DMB 适合紧耦合小粒度融合）。 | **动态 Resident Scheduler 研究**（适合观测核内常驻调度、PMU 与 Swimlane）。 |

---

## 2. MK2 GDN Block 公平对照实验设计

### 2.1 实验对象与数学不变量
以 **Qwen3.8 GDN Single-Step Decode Block（`T=1`）** 为首选对照目标（后续扩展至小序列 Prefill 子块 `T=64`），严格锁定完全一致的数学语义：
- **输入与权重**：`x_t [1, H_hidden]`（BF16）、9 组 BF16 权重（使用 `linear_attn_layer0.pt` 或固定种子 `make_synthetic_gdn_weights`）、非零常驻状态 `conv_state [3, 10240]` 与 `recurrent_state [48, 128, 128]`（FP32）。
- **独立 Oracle**：`ail.models.qwen3_8_gdn.golden.gdn_block_decode_step`（FP64 真值与 BF16 参考容差）。
- **输出与状态校验**：每轮稳态对比 `out_t`、更新后的 `conv_state` 与 `recurrent_state`（验证非零初始状态传播与跨步隔离，禁止仅对比全零输入/状态）。

### 2.2 控制变量与对照矩阵（4 组执行方案）
1. **Baseline (`TMR-Unfused`)**：基于 `TMR` 的多算子拆分执行（`in_proj -> short_conv_decode -> qk_norm_gate -> decode_delta_rule -> gated_rmsnorm -> out_proj`），作为功能与基线延迟参照。
2. **`TMR-Fused`**：基于 `TMR` 的单 Program / 粗粒度融合（减少 Kernel Launch 次数）。
3. **`percounter-MK2`**：基于 `percounter`（分别测 `normal_auto_tiled` 与 `manual_fine` + Peer DMB），验证静态 Calendar + CntNotify/Peer DMB 在 GDN Decode 多阶段串行-扇出图上的调度开销压缩与片上/GM 往返收益。
4. **`HBG-Resident`**：基于 `host_build_graph`，对比核内 Resident Scheduler 的微基准、Swimlane 空泡分布与 PMU 指标。

### 2.3 测量边界与工程执行规范
- **计时分离**：严格拆分 `compile_ms`、`init_register_ms`、`h2d_d2h_ms`、`steady_host_us`（`warmup >= 10`、`rounds >= 50`，报告中位数与 IQR）、`steady_device_us` 与（在 `percounter`/`HBG` 上可用的）`aicore_wall_us`。
- **常驻不变量**：稳态迭代期间必须验证 `steady_state_copy_bytes_h2d == 0`、`steady_state_copy_bytes_d2h == 0` 且权重/状态缓冲指针保持不变。
- **统一入口**：所有 MK2 真机基准统一通过外部 **AgentGates**（`ail-npu-megakernel` / `run-pool --verify-requirements`）执行，绑定实际 Worktree Commit 与签名 Receipt。
