# Milestone review receipt / 四联审阅回执 — AIL v0.4 MK2 (GDN Decode Block Megakernel Research)

> **Status note（研究状态）**: **`ACCEPTED`**（项目负责人已正式接受 **MK2 (`MK2-R0` ~ `MK2-R5`)** 研究成果并完成收口核查。M4 独立源码分析、Task DAG 建模与 13 组真机对照于 `feat/mk2-gdn @ c604168a` 验证通过 Receipt `4f773d967282090428c0cdf94e6373d3`，合入 `feat/p1-integration` 后在最终测试代码 Revision **`5477853e`** 上由 `P1-R6` Independent Reviewer 完成统一复测 `ail-npu-megakernel`，获得 Receipt **`ea71cdea27ea7ce89ce279cc302ea414`** [`executionId=8bfb853c26e98df36f0657444850a688`] 且 `agent-gates verify-requirements` 返回 **`satisfied=true`**。**最终验收文档 Revision 为本 `docs:` 收口提交**。由于两轮实机基准窗口均出现外部进程记录，13 组性能数据统一标注为**探索性数据（Exploratory Data）**，跨任务 Kernel Fusion 与跨任务片上数据复用**尚未实现**。`P0-DT` 与 `MULTI-CARD-LIVE` 维持 **`NOT_RUN / BLOCKED`**）。**Human acceptance: `ACCEPTED`**（2026-12-03）。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: MK2 (`MK2-R0` ~ `MK2-R5`) — 以 **Qwen3.8-27B GDN Single-Step Decode Block（`T=1`）** 为研究对象，完成 Simpler A5 三种调度器源码分析、Block 级 Task DAG 建模、A/B/C/D 四类编排与粗/细两种合法任务粒度的 `tensormap_and_ringbuffer`（`TMR`）/ `percounter` / `host_build_graph`（`HBG`）真机公平对照、Megakernel 能力边界界定及最小自动编译器研究问题凝练。
- **Base commit (`main`)**: `602ef7390fd0bbc35b5edb36ac19e20ac61a3f61`
- **MK2 verified branch commit**: `feat/mk2-gdn` (`AIL-wt-mk2`) @ `c604168ac762da5cf8738b8f2ba29df10d7b6eeb`（合并入 `feat/p1-integration` @ `c52db4d`）
- **Final tested code commit (`P1-R6`)**: `feat/p1-integration` @ `5477853eac8bed7f76c647203674612bacb91e9e`（`5477853e`，Receipt `ea71cdea27ea7ce89ce279cc302ea414` 与 `verify-requirements satisfied=true` 绑定此代码修订）。
- **Final acceptance docs commit**: 本轮收口独立 `docs:` 提交（纯文档补齐与收口，未改动 `experiments/megakernel/`、`ail/` 或 `tests/`）。
- **AgentGates gate extension**: `AgentGates` 分支 `feat/p1-mk2-gates` @ `dd689d6b6fafdf1d663b8b811dd7d1fffdf680cd`（`ail-npu/manifest.json` SHA-256 = `40e62267c12743dadbf701ad28658bbee4e60176a53998a9c3b402e4f4263bee`）。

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

### Summary Matrix (`MK2-R0` ~ `MK2-R5` & Final `P1-R6` on `5477853e`)

| Case ID | Class | Target | Revision | Command / Raw Evidence | Outcome | Numeric Result / Reason |
|---|---|---|---|---|---|---|
| `MK2-R0` | probe | Host Source | `c604168a` | `docs/mk2_scheduler_analysis.md` vs `$AIL_DEPS_DIR/pypto/runtime/src/{a5,common}` | `PASS` | 10 Q&As 完整解答；**251/251** C++ 符号及 **99/99** `file:line` 引用全部实证存在 |
| `MK2-R1` | probe | Host CPU | `c604168a` | `pytest tests/probes/test_mk2_gdn.py tests/probes/test_mk0_mk1.py -m cpu -v` & `run_mk2 --cpu-only` | `PASS` | `15/15` CPU pytest 通过；`13/13` 代码生成通过；`manual_fine` `rt_submit_dummy_count=0`, `118` tasks, `264` explicit edges |
| `MK2-R2..R4` (M4-R2) | probe | PR `npu:0` | `c604168a` | `agent-gates run-pool --gate ail-npu-megakernel`; Receipt `4f773d967282090428c0cdf94e6373d3`, `$AIL_EVIDENCE_DIR/p0.1/gate_runs/megakernel_20261202T165107Z_2615826/mk2_report.json` | `PASS` (探索性) | `ail-npu-cpu` `40/40`, `ail-npu-build` `PASS`, `ail-npu-device` `5/5`, `ail-npu-megakernel` **`17/17 PASS`**, **13/13** NPU 基准通过；存在 `shared(1)` 尾窗外部进程披露（见下表及披露） |
| `P1-R6` (`ail-npu-megakernel`) | required | Host + PR `npu:0` | `5477853e` | `agent-gates run-pool --gate ail-npu-megakernel --verify-requirements`; `executionId=8bfb853c26e98df36f0657444850a688`, Receipt `ea71cdea27ea7ce89ce279cc302ea414`, `$AIL_EVIDENCE_DIR/p0.1/gate_runs/megakernel_20261202T175653Z_4046525/mk2_report.json` | `PASS` (探索性) | `ail-npu-cpu` `54/54`, `ail-npu-build` `PASS`, `ail-npu-device` `5/5`, `ail-npu-megakernel` **`17/17 PASS`**, **13/13** 完整 GDN Decode Block NPU 基准通过；`verify-requirements`: `satisfied=true`；窗口开窗 `free` 但运行中段观测到外部 PID `197332` 加入 |
| `P0-DT` / `MULTI-CARD-LIVE` | probe | DT / Multi-Card PR | — | `agent-gates probe-devices` | `NOT_RUN / BLOCKED` | 主机无 `Ascend950DT` 设备且 `npu:1/2` 处于 `Alarm`，未执行 DT 与多卡切换 |

### Experimental Scope, Shapes, Weights, and Exploratory Classification (`13/13` Cases)

- **计算范围（全部 13 组一致）**：均执行 **完整单步 `T=1` Qwen3.8-27B GDN Decode Block Mixer**（覆盖全部 9 个计算节点：`in_proj_qkv`、`in_proj_z`、`in_proj_a`、`in_proj_b`、`short_conv`、`qk_norm_gates`、`delta_rule`、`gated_rmsnorm`、`out_proj`），**不是** GDN 子图；禁止将任何局部子图性能冒充为完整 GDN Block 性能。
- **维度与 Shape（全部 13 组一致）**：采用**完整 `27B` 模型维度**（`hidden_size=5120`, `linear_num_key_heads=16`, `linear_num_value_heads=48`, `key_head_dim=128`, `value_head_dim=128`, `conv_kernel=4`, `decode_tokens=1`，`conv_state [3, 10240] FP32`，`recurrent_state [48, 128, 128] FP32`）。
- **权重来源（重要区分）**：MK2 13 组基准均使用与真实 Layer 0 同 Shape/Dtype 的**确定性合成 BF16 权重**（`make_synthetic_gdn_weights(seed=20261202)`，共 `9` 个 BF16 Tensor、`231,752,128` bytes），**未直接加载真实 `linear_attn_layer0.pt` 权重**；真实 Layer 0 权重（`SHA-256 81cf899c...`）已在 P1 E2E（`tests/p1/test_gdn_block_resident.py`，Receipt `088011ca`）完成全部数值与常驻验证。
- **探索性数据标记（Occupancy Disclosure）**：
  - `P1-R6` Receipt `ea71cdea27ea7ce89ce279cc302ea414` 在 `17:56:53Z` 打开设备窗口时为 `occupancy="free"`，但运行中段在设备上观测到外部进程 PID `197332`（参见 `runtimeHealth` 事件与 `4f773d96` 尾窗 `shared(1)` PID `2978571`）；两组均值互为 `0.1–0.4%` 以内且结论一致，但因存在外部进程共享设备窗口记录，**两份基准报告中的性能数据均正式标记为探索性数据（Exploratory Data）**，不作为独占卡正式 SLA 基线；**后续正式性能优化实验必须在全程独占设备（`occupancy="free"` 且全窗无外部入侵）条件下执行**。

### Complete 13-Case NPU Resident Benchmark (`P1-R6` `ea71cdea` @ `5477853e`, Exploratory Data)

- **固定测试配置**：`QWEN3_8_27B_GDN_CONFIG`, `T=1`, `seed=20261202`, 合成 BF16 权重, 非零初始 `conv_state` & `recurrent_state`, `warmup=5, rounds=20`（`1` Cold Round 0 + `4` Warmup + `20` Steady-State），证据文件：`$AIL_EVIDENCE_DIR/p0.1/gate_runs/megakernel_20261202T175653Z_4046525/mk2_report.json`（早期 `c604168a` Receipt `4f773d96` 数据一致，偏差 `<= 1.4%`）。
- **所有 13 组共同精度与常驻性指标**：`status=PASS`, `steady_state_copy_bytes_h2d=0`, `steady_state_copy_bytes_d2h=0`, `NaN/Inf=0`；**Step-1 `out_t`**：`max_abs_err=3.5551e-4`, `rel_l2_err=2.2871e-3`, `cosine_sim=0.99999738`；**Step-25**：`out_t rel_l2_err=2.4558e-3` (`cos=0.99999703`)，`recurrent_state rel_l2_err=4.8759e-7` (`cos=1.00000000`)，`conv_state rel_l2_err=4.6179e-7` (`cos=1.00000000`)。

| # | Runtime | Variant (Scope/Dims/Weights) | Tasks (Launches, Hazards, ExpEdges) | Compile (ms) | Init (ms) | H2D / D2H (ms) | Host Med (ms) [IQR us] | Dev Med (ms) [IQR us] | AICore Med (ms) [IQR us] | Cold R0 Dev (us) | `dlopen` (aicpu/host) | DFX (`pmu` / `swim`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `tensormap_and_ringbuffer` | `standalone` (Full 9-op / 27B / Synth) | 9 (9, 12, 0) | 1340.839 | 10011.191 | 46.162 / 1.192 | 27.8142 [75.32] | 7.8030 [15.32] | `NOT_RUN` | 8143.042 | 9 / 0 | `NOT_RUN` / `0` |
| 2 | `tensormap_and_ringbuffer` | `normal_auto_coarse` (Full 9-op / 27B / Synth) | 9 (1, 12, 0) | 539.678 | 1363.953 | 41.829 / 1.341 | 8.3640 [79.67] | 5.9489 [10.74] | `NOT_RUN` | 6247.986 | 1 / 0 | `NOT_RUN` / `0` |
| 3 | `tensormap_and_ringbuffer` | `normal_auto_tiled` (Full 9-op / 27B / Synth) | 118 (1, 360, 0) | 434.912 | 1514.275 | 45.949 / 1.071 | 2.6977 [61.83] | 0.5054 [37.74] | `NOT_RUN` | 792.114 | 1 / 0 | `PASS` / `2` |
| 4 | `tensormap_and_ringbuffer` | `manual_coarse` (Full 9-op / 27B / Synth) | 9 (1, 12, 9) | 469.542 | 1393.463 | 49.218 / 1.009 | 8.2170 [79.31] | 5.9536 [10.49] | `NOT_RUN` | 6284.648 | 1 / 0 | `NOT_RUN` / `0` |
| 5 | `tensormap_and_ringbuffer` | `manual_fine` (Full 9-op / 27B / Synth) | 118 (1, 360, 264) | 512.324 | 1600.553 | 46.545 / 0.999 | 2.7873 [113.88] | 0.5015 [28.04] | `NOT_RUN` | 748.245 | 1 / 0 | `PASS` / `2` |
| 6 | `percounter` | `normal_auto_coarse` (Full 9-op / 27B / Synth) | 9 (1, 12, 0) | 508.945 | 1527.342 | 53.288 / 1.078 | 6.1709 [14.10] | 5.9220 [5.24] | 5.8692 [5.09] | 5968.039 | 0 / 1 | `NOT_RUN` / `0` |
| 7 | `percounter` | `normal_auto_tiled` (Full 9-op / 27B / Synth) | 118 (1, 360, 0) | 499.861 | 1637.254 | 48.727 / 0.893 | **0.7522** [13.78] | **0.3979** [5.16] | **0.3403** [2.46] | **432.249** | 0 / 1 | `NOT_RUN` / `2` |
| 8 | `percounter` | `manual_coarse` (Full 9-op / 27B / Synth) | 9 (1, 12, 9) | 445.142 | 1528.327 | 49.049 / 0.805 | 6.1500 [15.02] | 5.9277 [3.84] | 5.8723 [6.30] | 5976.109 | 0 / 1 | `NOT_RUN` / `0` |
| 9 | `percounter` | `manual_fine` (Full 9-op / 27B / Synth) | 118 (1, 360, 264) | 526.314 | 1812.955 | 43.492 / 0.795 | 0.7718 [11.51] | 0.4027 [1.81] | 0.3449 [1.38] | 443.938 | 0 / 1 | `NOT_RUN` / `2` |
| 10 | `host_build_graph` | `normal_auto_coarse` (Full 9-op / 27B / Synth) | 9 (1, 12, 0) | 517.474 | 1618.852 | 49.622 / 0.914 | 6.1240 [197.97] | 5.9043 [185.40] | 5.8216 [186.86] | 6013.269 | 0 / 1 | `NOT_RUN` / `0` |
| 11 | `host_build_graph` | `normal_auto_tiled` (Full 9-op / 27B / Synth) | 118 (1, 360, 0) | 508.308 | 1760.247 | 51.818 / 0.688 | 0.8532 [9.66] | 0.4691 [4.70] | 0.3640 [2.13] | 514.808 | 0 / 1 | `PASS` / `2` |
| 12 | `host_build_graph` | `manual_coarse` (Full 9-op / 27B / Synth) | 9 (1, 12, 9) | 522.696 | 1654.271 | 48.292 / 0.898 | 6.1437 [103.05] | 5.9293 [89.37] | 5.8481 [89.32] | 6021.332 | 0 / 1 | `NOT_RUN` / `0` |
| 13 | `host_build_graph` | `manual_fine` (Full 9-op / 27B / Synth) | 118 (1, 360, 264) | 550.409 | 1896.806 | 48.026 / 0.744 | 0.8409 [21.15] | 0.4633 [6.95] | 0.3617 [1.44] | 513.448 | 0 / 1 | `PASS` / `2` |

> **严格 `NOT_RUN` 标注说明**：`tensormap_and_ringbuffer` 不发射 `aicore_wall_us` 指标故标记 `NOT_RUN`；`percounter` 无通用 AICore PMU hook 故 `pmu_status` 标记 `NOT_RUN`；7 组粗粒度/standalone 变体未配置 DFX 采集故 `dfx` 标记 `NOT_RUN`。

### Memory & Traffic Accounting (Capacity vs Logical R/W vs Hardware Measured GM/HBM)

为避免概念混淆，明确区分以下三类数值（基于 `mk2_report.json::dags` 建模与实机采集能力）：

| 核算口径 | `Coarse` (`9` tasks) | `Fine / Tiled` (`118` tasks) | 语义与证据边界 |
|---|---:|---:|---|
| **1. 中间临时 Buffer 容量** (`temp_activation` allocation) | **`160,512` B (`156.8 KiB`)** | **`160,512` B (`156.8 KiB`)** | 仅统计跨任务临时激活池按唯一生产者切片分配容量；另常驻 `weight` = `231,752,128` B (`221.02 MiB`)、`state_inout` = `3,268,608` B (`3.12 MiB`)、`input/output` = `20,480` B (`20.0 KiB`)。 |
| **2. 单步逻辑读写字节数** (`temp_activation` W / R / R+W) | W `156.8 KiB` + R `156.8 KiB` = **`313.5 KiB`** | W `156.8 KiB` + R `296.8 KiB` = **`453.5 KiB`** | 细粒度存在消费者跨切片 fan-out 重读（`q`/`k`/gate/输入广播），逻辑读字节增加 `+140.0 KiB`；`input` 逻辑读亦由 `40.0 KiB` 增至 `340.0 KiB`。 |
| **2b. 单步总逻辑读写字节数** (含权重+状态+I/O) | **`238,661,568` B (`227.61 MiB`)** | **`239,112,640` B (`228.04 MiB`)** | `weight` R `221.02 MiB` + `state_inout` (R+W) `6.23 MiB` + `temp_activation` + `input/output`。仅反映语义级任务签名区域字节，不含硬件缓存命中、对齐填充或分形搬运放大。 |
| **3. 实测 GM / HBM 硬件流量** (`PMU read/write bytes`) | **`NOT_RUN`** | **`NOT_RUN`** | 当前 Ascend950 PR 实验环境未采集通用 HBM 读写硬件计数器；**绝不将 `156.8 KiB` 容量或 `228 MiB` 逻辑字节当作实测硬件流量**。 |

### Honest Disclosure of Device Occupancy (`ea71cdea` & `4f773d96`)

- **`P1-R6` Receipt `ea71cdea27ea7ce89ce279cc302ea414`（`5477853e`, `megakernel_20261202T175653Z_4046525`）**：开窗时 `deviceWindow.occupancy = "free"`，运行中段 `runtimeHealth` 检测到外部进程 PID `197332` 加入同一物理卡 `npu:0`。
- **早期 Receipt `4f773d967282090428c0cdf94e6373d3`（`c604168a`, `megakernel_20261202T165107Z_2615826`）**：窗口记录 `deviceWindow.occupancy = "shared(1)"`（外部进程 PID `2978571` 于 13 组计时结束 ~`33–35s` 后的 DFX 清理阶段加入），实测数值与 `ea71cdea` 中位仅差 `0.1–1.4%`。
- **结论定位**：鉴于两次基准窗口均出现外部进程活动记录，上述 13 组吞吐/时延指标均定位为**探索性数据（Exploratory Data）**；后续开展 MK3/正式性能优化对照实验时，必须满足**全程独占设备条件（`occupancy="free"` 且全窗口零外部进程入侵）**。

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

- **Research conclusion**: **`ACCEPTED`** — 项目负责人已正式接受 `MK2-R0` ~ `MK2-R5` 全部研究成果（`5477853e` `P1-R6` Receipt `ea71cdea27ea7ce89ce279cc302ea414` + `verify-requirements satisfied=true`）。13 组完整 27B 维度（合成 BF16 权重）`T=1` GDN Decode Block NPU 基准在稳态下实现 `0/0` H2D/D2H 并全部通过独立 Golden 校验；核心结论证实：**Task 粒度并行化带来最大加速（`TMR`: `5.9489ms -> 0.5015ms` 设备中位，~`11.9x`），在此基础上调度器从 `TMR` 切换至 `percounter` / `HBG` 进一步消除 AICPU 调度与 Host 启动瓶颈（Host 中位 `2.7873ms -> 0.7522–0.7718ms / 0.8409–0.8532ms`，Dev `0.5015ms -> 0.3979–0.4027ms / 0.4633–0.4691ms`）**；同时保留以下硬结论：
  1. 当前**跨任务 Kernel Fusion (`False`)** 与**跨任务片上中间数据复用 (`False`)** 尚未实现，受 Simpler `OUT_OF_ORDER_STORE_BARRIER` GM 写回语义限制；
  2. 严格区分 `156.8 KiB` 中间 Buffer 容量、`313.5 KiB`（Coarse）/ `453.5 KiB`（Fine）临时逻辑读写字节（总逻辑读写 `227.61` / `228.04 MiB`）与实测 GM/HBM 硬件流量（`NOT_RUN`）；
  3. 本轮受外部进程活动影响的性能数据统一作为**探索性数据**，后续 MK3 及正式性能优化对比必须在独占设备（`occupancy="free"`）条件下重新测量；
  4. `P0-DT` 与 `MULTI-CARD-LIVE` 维持 **`NOT_RUN / BLOCKED`**。
- **Independent reviewer status**:
  - M4-R2 Challenger **`CONFIRM`**（`Risk: LOW`）与 Auditor **`CLEAN`** 已完成；
  - **`P1-R6`（最终测试代码 Revision `5477853e` 独立复测）**: **`PASS`**（Receipt `ea71cdea27ea7ce89ce279cc302ea414`, `executionId=8bfb853c26e98df36f0657444850a688`, `verify-requirements satisfied=true`）。
- **Human acceptance: `ACCEPTED`（2026-12-03；合入本地 `main`，后续聚焦 MK3 跨任务片上复用 / `OUT_OF_ORDER_STORE_BARRIER` / Core Affinity / Task Fusion 研究）**
