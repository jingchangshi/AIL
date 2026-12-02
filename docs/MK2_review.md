# Milestone review receipt / 四联审阅回执 — AIL v0.4 MK2 (GDN Decode Block Megakernel Research)

> **Status note（研究状态）**: **`READY_FOR_REVIEW`**（M4 独立研究在 `feat/mk2-gdn` @ `c604168a` 已完成源码分析、Task DAG 构建、CPU 代码生成/校验与真实 Ascend950 PR 13 组基准实测，Receipt `4f773d967282090428c0cdf94e6373d3` **`PASS`**，并经 M4-R2 Challenger **`CONFIRM`** 与 Auditor **`CLEAN`** 后合入 `feat/p1-integration` @ `c52db4d`）。**`P1-R6` Independent Reviewer 在最终集成 `HEAD` 上的统一复测尚未运行，标记为 `NOT_RUN / PENDING_REVIEWER`（不预填 `PASS`）**。**Human acceptance: `PENDING`**。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: MK2 (`MK2-R0` ~ `MK2-R5`) — 以 **Qwen3.8-27B GDN Single-Step Decode Block（`T=1`）** 为研究对象，完成 Simpler A5 三种调度器源码分析、Block 级 Task DAG 建模、A/B/C/D 四类编排与粗/细两种合法任务粒度的 `tensormap_and_ringbuffer`（`TMR`）/ `percounter` / `host_build_graph`（`HBG`）真机公平对照、Megakernel 能力边界界定及最小自动编译器研究问题凝练。
- **Base commit (`main`)**: `602ef7390fd0bbc35b5edb36ac19e20ac61a3f61`
- **MK2 verified branch commit**: `feat/mk2-gdn` (`AIL-wt-mk2`) @ `c604168ac762da5cf8738b8f2ba29df10d7b6eeb`（合并入 `feat/p1-integration` @ `c52db4d`）
- **AgentGates gate extension**: `AgentGates` 分支 `feat/p1-mk2-gates` @ `dd689d6b6fafdf1d663b8b811dd7d1fffdf680cd`（扩展 `ail-npu-megakernel` 覆盖 `tests/probes/test_mk2_gdn.py` 与 1500s 超时窗口）。

### Agent Role, Exclusive File Ownership, and Commit Log

- **Worker D / D2 (`AIL-wt-mk2`, `feat/mk2-gdn`) 独占 5 个文件**（`git diff --stat 602ef73..c604168`，零改动 `ail/` 核心生产代码）：
  - `docs/mk2_scheduler_analysis.md`（230 行）：`MK2-R0` 源码深度分析与 10 个调度核心问答；
  - `experiments/megakernel/mk2_gdn_dag.py`（1017 行）：`MK2-R1` 粗/细粒度 Task DAG 建模、区域读写与 Hazard/Edge 验证；
  - `experiments/megakernel/mk2_gdn_programs.py`（1774 行）：`MK2-R2` 5 种 Program 变体（`standalone`, `normal_auto_coarse`, `normal_auto_tiled`, `manual_coarse`, `manual_fine`）在 3 种 A5 Runtime 下的真实 PyPTO 实现；
  - `experiments/megakernel/run_mk2.py`（1088 行）：`MK2-R2..R5` 公平基准运行器、`cold/warmup/steady` 分布统计、DFX 收集与能力边界分类；
  - `tests/probes/test_mk2_gdn.py`（295 行）：CPU 契约/DAG/代码生成与 NPU 门禁测试。
- **Commit Log (`602ef73..c604168`)**：
  - `fe4cb1d` — `feat(mk2): add Decode GDN Block megakernel research, DAG, and benchmarks`
  - `ff5ae76` — `fix(mk2): use contiguous 1-row conv_state slices in short_conv_tile and preserve PTOAS_ROOT`
  - `f00da44` — `perf(mk2): reuse ChipWorker resident weights for step-1 check and trim npu smoke to percounter`
  - `dc68eac` — `docs(mk2): fix A5 Simpler source citations in scheduler analysis`
  - `d0580b6` — `fix(mk2): classify out_proj MIX, separate explicit edges, unroll rms_tids, isolate dfx`
  - `c604168` — `test(mk2): assert AIC/AIV/MIX counts, hazard vs explicit edges, and zero dummy tasks`
- **Scope boundaries**：严禁并零实现通用自动 Megakernel Compiler / IR Pass Pipeline；`ail/backends/pypto/` P1 生产路径保持独立不受研究代码影响。

---

## 2. Design and invariants / 设计与不变量

### `MK2-R0`: Simpler A5 Scheduler Source Analysis (10 Q&As)

- 完整源码剖析与 10 个调度问答记录于 `docs/mk2_scheduler_analysis.md`，逐行核查 `pypto@79e2fb55` 与 `simpler@dcb6a367`（`$AIL_DEPS_DIR/pypto/runtime/src/{a5,common}/`）。
- M4 Auditor 与 Challenger R2 自动化校验全部 **251/251** C++ 符号及 **99/99** `file:line` 引用均在固定 A5 源码中真实存在（`0` 个幻觉或 `a2a3` 错配符号），包括：
  - `percounter` Host Calendar 生成（`bind_callable_to_runtime_impl` -> `resume_host_plan` -> `commit_host_plan` -> `create_scheduler_state` -> `scheduler_extension_select` -> `select_percounter_state` -> `CalendarPlan` / `CalendarExecutionRow` / `CalendarRange`）及 First-Run `CalendarTraining::finish`（`submission` / `wait_aware` / `backfill`）+ `CalendarCache`；
  - `host_build_graph`（`HOST_BUILD_GRAPH_EXPERIMENTAL`）`SchedulerWorkerContext` + `SchedulerTaskControl` / `SchedulerTaskCompletionCounter` + `run_ready_dispatch_loop` 核内动态派发；
  - `tensormap_and_ringbuffer`（`TMR`）AICPU `TaskAllocator`（`TaskRing` + `HeapRing`）、`reduce_wait_edges`（`WAIT_REACH_WINDOW=64`）、递增计数 `fanin_refcount -> fanin_count` 与 `propagate_dispatch_fanin`；
  - **跨任务片上复用约束**：Simpler 任务退出前强制执行 `OUT_OF_ORDER_STORE_BARRIER()` 将数据刷入 GM（由 `HEAP_VIRTUAL_BASE` + `sm_layout::HeapRebase` 重定位至 `DeviceArena` 或由 `TaskAllocator` 管理），**不支持跨独立调度 Task 的 UB/L1 片上直接复用**；仅在单个 `MIX`（如 `out_proj` `7U = AIC+AIV0+AIV1`）Task 内部支持 C2V 片上直传。

### `MK2-R1`: GDN Decode Block (`T=1`) Task DAG & Exact Artifact Correspondence

- 研究对象严格锁定与 `ail.models.qwen3_8_gdn.golden.gdn_block_decode_step` 一致的 `QWEN3_8_27B_GDN_CONFIG`（`hidden=5120, H=48, Hg=16, D=128, K=4`）：
  - **Coarse 粒度（`standalone`, `normal_auto_coarse`, `manual_coarse`）**：`9` 个 Task = **`4 AIC + 4 AIV + 1 MIX`**（`in_proj_{qkv,z,a,b}` 为 `4 AIC`；`short_conv`, `qk_norm_gates`, `delta_rule`, `gated_rmsnorm` 为 `4 AIV`；`out_proj` 为 `1 MIX` `1:2` C2V）。
    - 两两数据冒险边（`hazard_count`）= **`12`**（全部 `RAW`）；`manual_coarse` 显式依赖边（`explicit_edge_count`）= **`9`**，`0` 个 dummy 屏障任务。
  - **Fine / Tiled 粒度（`normal_auto_tiled`, `manual_fine`）**：`118` 个 Task = **`34 AIC + 74 AIV + 10 MIX`**：
    - `34 AIC`：`in_proj_qkv` `20` + `in_proj_z` `12` + `in_proj_a` `1` + `in_proj_b` `1`；
    - `74 AIV`：`short_conv` `20` + `qk_norm` `2` + `gdn_gates` `1` + `delta_rule` `48` + `gated_rmsnorm` `3`；
    - `10 MIX`：`out_proj` `10`（`1:2` C2V）。
    - 与编译后 `pmu.csv`（共 `138` 次物理核执行：`34` 纯 AIC + `74` 纯 AIV + `10` MIX `out_proj` [`10` AIC + `20` AIV]）及 `deps.json`（`118` 个任务，其中 `10` 个含 `[8, 9, 9]` 多 Lane `kernel_ids`）1-to-1 完全吻合。
    - 两两数据冒险边（`hazard_count`）= **`360`**（`normal_auto_tiled` 经 `deps.json` 实证 `478` 条边 = `360` tensormap + `118` creator）；`manual_fine` 展开 `rms_tids[0..2]` 后消除了 `ExpandManualPhaseFencePass` 生成的 `phase_fence_barrier_0`（`rt_submit_dummy_count == 0`），**`explicit_edge_count == 264` 与 3 种 Runtime 编译产物 `deps.json`（`118 tasks, 264 explicit edges`）1-to-1 完全一致**。
- **GM Spill 与常驻内存核算**：
  - 持久化常驻缓冲合计 `total_persistent_bytes = 235,020,736` B（含 9 组 BF16 权重 `231,752,128` B + `conv_state [3, 10240] FP32` `122,880` B [`120 KiB`] + `recurrent_state [48, 128, 128] FP32` `3,145,728` B [`3.0 MiB`]）。
  - 跨任务临时激活溢出（`total_gm_spill_bytes`）= **`160,512` B（`156.8 KiB`）**（按唯一生产者输出切片写入一次计；`conv_state` 与 `recurrent_state` 的每步 GM 原地读写单独核算）。

### 6-Dimension Megakernel Capability Boundaries (No Overclaiming)

所有单 Launch 多任务变体（B/C/D：`normal_auto_coarse`, `normal_auto_tiled`, `manual_coarse`, `manual_fine`）在 `mk2_report.json` 中严格标注以下能力边界：

| Capability Dimension | `standalone` (`TMR`) | Single-Program `TMR` (B/C/D) | Single-Program `percounter` / `HBG` (B/C/D) | Evidence Basis |
|---|---|---|---|---|
| `single_host_launch` | `False` (`9` launches) | **`True`** (`1` launch) | **`True`** (`1` launch) | `[STRACE]` & `mk2_gdn_dag` |
| `multi_op_task_dag` | `False` | **`True`** (`9` / `118` tasks) | **`True`** (`9` / `118` tasks) | Compiled `deps.json` |
| `device_resident_scheduling` | `False` | `False` (AICPU dispatches) | **`True`** (Calendar / Resident Sched) | Simpler A5 runtime arch + `aicpu/host_dlopen=0/1` |
| `steady_state_device_resident_buffers` | **`True`** (`0/0` H2D/D2H) | **`True`** (`0/0` H2D/D2H) | **`True`** (`0/0` H2D/D2H) | Measured `steady_state_copy_bytes == 0` |
| `cross_task_kernel_fusion` | **`False`** | **`False`** | **`False`** | Separate `kernel_ids` + `OUT_OF_ORDER_STORE_BARRIER` |
| `cross_task_onchip_intermediate_reuse` | **`False`** | **`False`** | **`False`** | `156.8 KiB` inter-task GM temp buffers |
| `persistent_multi_step_loop_kernel` | **`False`** | **`False`** | **`False`** | 1 host launch per decode step |

---

## 3. Reproduction and evidence / 复现与证据

### Summary Matrix (`MK2-R0` ~ `MK2-R5`)

| Case ID | Class | Target | Revision | Command / Raw Evidence | Outcome | Numeric Result / Reason |
|---|---|---|---|---|---|---|
| `MK2-R0` | probe | Host Source | `c604168a` | `docs/mk2_scheduler_analysis.md` vs `$AIL_DEPS_DIR/pypto/runtime/src/{a5,common}` | `PASS` | 10 Q&As 完整解答；**251/251** C++ 符号及 **99/99** `file:line` 引用全部实证存在 |
| `MK2-R1` | probe | Host CPU | `c604168a` | `pytest tests/probes/test_mk2_gdn.py tests/probes/test_mk0_mk1.py -m cpu -v` & `run_mk2 --cpu-only` | `PASS` | `15/15` CPU pytest 通过；`13/13` 代码生成通过；`manual_fine` `rt_submit_dummy_count=0`, `118` tasks, `264` explicit edges |
| `MK2-R2..R4` | probe | PR `npu:0` | `c604168a` | `agent-gates run-pool --gate ail-npu-megakernel`; Receipt `4f773d967282090428c0cdf94e6373d3`, `$AIL_EVIDENCE_DIR/p0.1/gate_runs/megakernel_20261202T165107Z_2615826/mk2_report.json` | `PASS` | `ail-npu-cpu` `40/40`, `ail-npu-build` `PASS`, `ail-npu-device` `5/5`, `ail-npu-megakernel` **`17/17 PASS`**, **13/13** NPU 基准通过（见下表）；`shared(1)` 时序已交叉核实（见披露） |
| `P1-R6` (集成复测) | required | Host + PR `npu:0` | 最终集成 `HEAD` | 待 `P1-R6` Independent Reviewer 在最终提交 `HEAD` 上执行 `agent-gates run-pool --gate ail-npu-megakernel` | `NOT_RUN` | **禁止预填 `PASS`**：最终 `runId` / `receiptPath` 将绑定于 Reviewer 回执与最终交付报告 |

### Complete 13-Case NPU Resident Benchmark (`warmup=5, rounds=20`, `$AIL_EVIDENCE_DIR/p0.1/gate_runs/megakernel_20261202T165107Z_2615826/mk2_report.json`)

- **固定测试配置**：`QWEN3_8_27B_GDN_CONFIG`, `T=1`, `seed=20261202`, 非零初始 `conv_state` & `recurrent_state`，`warmup=5, rounds=20`（每组共 `25` 轮：`1` Cold Round 0 + `4` Warmup + `20` Steady-State），独立 Golden `ail.models.qwen3_8_gdn.golden.gdn_block_decode_step`。
- **所有 13 组共同精度与常驻性指标**：`status=PASS`, `steady_state_copy_bytes_h2d=0`, `steady_state_copy_bytes_d2h=0`, `NaN/Inf=0`；**Step-1 `out_t`**：`max_abs_err=3.5551e-4`, `rel_l2_err=2.2871e-3`, `cosine_sim=0.99999738`；**Step-25**：`out_t rel_l2_err=2.4558e-3` (`cos=0.99999703`)，`recurrent_state rel_l2_err=4.8759e-7` (`cos=1.00000000`)，`conv_state rel_l2_err=4.6179e-7` (`cos=1.00000000`)。

| Runtime | Variant | Tasks (Launches, ExpEdges) | Compile (ms) | Init (ms) | H2D / D2H (ms) | Host Med (ms) [IQR us] | Dev Med (ms) [IQR us] | AICore Med (ms) [IQR us] | Cold R0 Dev (us) | `dlopen` (aicpu/host) | DFX (`pmu` / `swim`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `tensormap_and_ringbuffer` | `standalone` | 9 (9, 0) | 1237.381 | 9902.043 | 78.167 / 1.226 | 31.4493 [288.25] | 7.7990 [11.02] | `NOT_RUN` | 8154.281 | 9 / 0 | `NOT_RUN` / `0` |
| `tensormap_and_ringbuffer` | `normal_auto_coarse` | 9 (1, 0) | 511.260 | 1366.956 | 50.510 / 1.051 | 8.2312 [39.80] | 5.9410 [7.12] | `NOT_RUN` | 6255.562 | 1 / 0 | `NOT_RUN` / `0` |
| `tensormap_and_ringbuffer` | `normal_auto_tiled` | 118 (1, 0) | 453.770 | 1528.074 | 54.567 / 0.996 | 2.7894 [51.35] | 0.5118 [38.08] | `NOT_RUN` | 801.228 | 1 / 0 | `PASS` / `2` |
| `tensormap_and_ringbuffer` | `manual_coarse` | 9 (1, 9) | 526.554 | 1407.037 | 47.323 / 1.080 | 8.1943 [53.59] | 5.9536 [8.38] | `NOT_RUN` | 6229.926 | 1 / 0 | `NOT_RUN` / `0` |
| `tensormap_and_ringbuffer` | `manual_fine` | 118 (1, 264) | 507.899 | 1565.614 | 48.283 / 1.164 | 2.8057 [38.90] | 0.4937 [19.90] | `NOT_RUN` | 757.060 | 1 / 0 | `PASS` / `2` |
| `percounter` | `normal_auto_coarse` | 9 (1, 0) | 521.821 | 1516.373 | 46.423 / 0.797 | 6.1862 [19.63] | 5.9252 [6.81] | 5.8729 [5.23] | 5975.211 | 0 / 1 | `NOT_RUN` / `0` |
| `percounter` | `normal_auto_tiled` | 118 (1, 0) | 435.591 | 1658.094 | 51.943 / 0.974 | 0.8006 [18.60] | 0.3994 [3.05] | **0.3410** [2.37] | 439.357 | 0 / 1 | `NOT_RUN` / `2` |
| `percounter` | `manual_coarse` | 9 (1, 9) | 513.881 | 1543.841 | 47.225 / 1.159 | 6.1803 [17.75] | 5.9363 [5.07] | 5.8834 [4.57] | 5974.503 | 0 / 1 | `NOT_RUN` / `0` |
| `percounter` | `manual_fine` | 118 (1, 264) | 480.556 | 1770.410 | 52.008 / 0.737 | **0.7643** [13.38] | **0.4023** [3.21] | 0.3427 [3.85] | **438.640** | 0 / 1 | `NOT_RUN` / `2` |
| `host_build_graph` | `normal_auto_coarse` | 9 (1, 0) | 523.486 | 1611.796 | 53.103 / 0.744 | 6.0923 [167.07] | 5.8481 [176.26] | 5.7690 [175.50] | 5999.942 | 0 / 1 | `NOT_RUN` / `0` |
| `host_build_graph` | `normal_auto_tiled` | 118 (1, 0) | 492.366 | 1769.448 | 51.457 / 0.672 | 0.8469 [22.28] | 0.4693 [4.82] | 0.3646 [3.10] | 520.020 | 0 / 1 | `PASS` / `2` |
| `host_build_graph` | `manual_coarse` | 9 (1, 9) | 521.194 | 1629.868 | 52.028 / 0.800 | 6.1494 [220.94] | 5.8994 [218.55] | 5.8154 [217.47] | 6002.695 | 0 / 1 | `NOT_RUN` / `0` |
| `host_build_graph` | `manual_fine` | 118 (1, 264) | 532.018 | 1907.442 | 49.054 / 0.689 | 0.8254 [15.97] | 0.4620 [7.86] | 0.3626 [2.50] | 520.837 | 0 / 1 | `PASS` / `2` |

> **严格 `NOT_RUN` 标注说明**：`tensormap_and_ringbuffer` 不发射 `aicore_wall_us` 指标故标记 `NOT_RUN`；`percounter` 无通用 AICore PMU hook 故 `pmu_status` 标记 `NOT_RUN`；7 组粗粒度/standalone 变体未配置 DFX 采集故 `dfx` 标记 `NOT_RUN`。

### Honest Disclosure of `4f773d96` `shared(1)` Metadata

- Receipt `4f773d967282090428c0cdf94e6373d3` 在 `ail-npu-megakernel` 窗口（`16:51:07.452Z`–`17:09:04.982Z`）记录了 `deviceWindow.occupancy = "shared(1)"`（外部进程 `pid=2978571`, `python`, `330 MiB`, `externalOccupancyStreak = 9`, `lastProbe.at = 17:09:03.756Z`）。
- 经 Challenger M4-R2 交叉核实 `[STRACE]` 文件与探针时间戳：**全部 13 组计时的 `[STRACE]` 测量循环已于 `17:08:10.002Z` 全部结束**，而 9 次连续探测（约 `17:08:43Z`–`17:09:03.756Z`）发生在计时结束约 **`~33–35s` 之后的 DFX 尾端拷贝/清理窗口**（且 DFX 对齐日志 PID `2961538 < 2978571` 亦证实该外部进程在全部计时阶段尚未产生）。因此 13 组稳态计时与冷启动样本均无并发计算竞争；为保证透明审计，特此披露该 `shared(1)` 元数据事实（最终是否需完全 `"free"` Receipt 由 `P1-R6` 复测环境决定）。

### `MK2-R5`: Minimal Compiler Research Questions (`RQ1`–`RQ4` + M5 Synthesis `RQ5`)

- **机器输出研究问题（`mk2_report.json::mk2_r5_research_questions`，`RQ1`–`RQ4`）**：
  1. **`RQ1_granularity_vs_gm_spill_and_dispatch`**：在 Simpler 任务边界强制 `OUT_OF_ORDER_STORE_BARRIER` GM spill 下，如何构建分析式代价模型权衡并行度饱和与分发开销 / GM 读写字节，在粗粒度（`9` 任务 `TMR Dev 5.941ms`）与细粒度并行（`118` 任务 `TMR Dev 0.5118ms`, `percounter Dev 0.4023ms`）间自动选取 Pareto 最优任务切分？
  2. **`RQ2_scheduler_selection_and_calendar_training`**：编译器如何静态分类固定形状/桶化 DAG（如 `T=1` Decode）以选择 `percounter` 静态 Calendar（`Host 0.7643ms / Dev 0.4023ms`）并摊销冷启动 `CalendarTraining`（Cold R0 Host `20.65ms`），同时将动态控制流/负载失衡工作负载路由至 `HBG` 常驻动态调度（`Host 0.8254ms / Dev 0.4620ms`）？
  3. **`RQ3_intra_task_fusion_for_c2v_and_delta_rule`**：自动 Pass 能否将连续低内存占用的 AIV 阶段（如 `short_conv -> qk_norm`）或 Cube->Vector C2V 流水线融合在单任务 UB/L1 内消除 `156.8 KiB` 跨任务 GM spill，同时保留 48-head `delta_rule` 在全 AIV 核上的并行切分？
  4. **`RQ4_static_alias_and_war_verification`**：如何设计最小区域静态验证器证明 `InOut` 状态切片（`conv_state [3,10240]`、`recurrent_state [48,128,128]`）的 L2 超矩形不相交性，并在 `AUTO`（`360` 两两冒险边）与 `MANUAL`（`264` 显式非传递切片边，展开 `rms_tids[0..2]` 避免 `phase_fence_barrier_0`）间自动校验或合成缺失 WAR 边？
- **M5 补充研究方向（`RQ5` 综合，基于 `capabilities` 与 DFX 实测缺口）**：
  5. **`RQ5_persistent_multistep_loop_and_percounter_observability`**：鉴于三类 Runtime 当前均为每 Token `1` 次 Host Launch（`persistent_multi_step_loop_kernel = False`）且 `percounter` 缺少通用 `pmu.csv` 观测钩子，未来是否可在 `percounter`/`HBG` 上探索跨 Decode 步的设备侧持续自驱动循环与轻量周期计数观测，以进一步压缩 Host `0.764ms` -> `Dev 0.402ms` 之间的 ~`0.36ms` Host 往返差距？

---

## 4. Conclusion and human decision / 结论与人工决策

- **Research conclusion**: **`READY_FOR_REVIEW`** — `MK2-R0` ~ `MK2-R5` 研究任务全部按契约完成，13 组 `T=1` GDN Decode NPU 基准在稳态下实现 `0/0` H2D/D2H 并全部通过独立 Golden 校验；核心结论证实：**Task 粒度并行化带来最大加速（`TMR`: `5.941ms -> 0.4937ms` 设备中位，~`12.0x`），在此基础上调度器从 `TMR` 切换至 `percounter` / `HBG` 进一步消除 AICPU 调度与 Host 启动瓶颈（Host 中位 `2.8057ms -> 0.7643ms / 0.8254ms`，~`3.4–3.7x`；Dev `0.4937ms -> 0.4023ms / 0.4620ms`）**；同时如实界定当前仍受跨任务 GM Spill 限制，尚未构成跨任务 Kernel Fusion 或跨任务片上中间复用。
- **Independent reviewer status**:
  - M4-R2 Challenger **`CONFIRM`**（`Risk: LOW`）与 Auditor **`CLEAN`** 已完成；
  - **`P1-R6`（最终集成 `HEAD` 独立复测）**: **`NOT_RUN / PENDING_REVIEWER`**（待 `P1-R6` Independent Reviewer 在最终集成 `HEAD` 上执行 `ail-npu-megakernel` 并绑定 Receipt）。
- **建议的后续最小范围（仅作研究路线建议，未启动实现）**：
  1. 优先探索 `RQ3`（单任务内 C2V / 低占用 AIV 算子局部融合）以直接削减 `156.8 KiB` 跨任务 GM spill；
  2. 为 `percounter` 补充最小可观测钩子并评估面向 `T=1` 固定图的静态 Calendar 缓存预热机制（`RQ2`/`RQ5`），暂不提前构建全套通用 Megakernel IR/Pass 框架。
- **Human acceptance: `PENDING`**
