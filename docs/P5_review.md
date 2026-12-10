# Milestone review receipt / 四联审阅回执 — AIL v0.4 P5（PyPTO Program 粒度合并、零拷贝槽位池与真批处理解码）

> **Status note（审阅状态）**: **`READY_FOR_REVIEW`（P5 已完成 `Code HEAD` 全套 CPU 回归、外部 `AgentGates ail-npu-cpu` 门禁、独占 Ascend950PR Card 2 真机全套核验与冷启动独立审阅 `APPROVE`；`Human acceptance: PENDING`，双仓 `main` 均保持洁净未合入、未推送远端、未开启 P6。）**
> - **Code HEAD（全部 `ail/`、`tests/` 与 `Makefile` 最终验证提交）**: `d742e87639bc13c00b4a6dcd1acbd1f5745634eb`（分支 `feat/p5-opt`）
> - **AIL Base (`main` & `origin/main`)**: `d0a6c614f7af0b9c03b1d408b6d43db00892c38b`（P4 `ACCEPTED` 基线）
> - **硬件与范围边界**：真机验证在 `AgentGates` `device_runtime.open_device_window("2", exclusive=True)` 独占窗口内使用授权 `Ascend950PR` Physical Card 2（`npu:2`）与真实 `Qwen/Qwen3.8-27B` BF16 64 层权重执行；`Ascend950DT`（`P0-DT`，`dt_device_count = 0`）与同精度 `vLLM Ascend` 基线对齐（`VLLM-ASCEND-MATCHED`）均严格标注为 **`NOT_RUN`**。新特性标志 `use_llla_block_decode` 与 `use_batched_llla_decode` 当前保持 `False` 默认值（opt-in 启用），100% 兼容 P2/P3/P4 冻结契约与 `9/10` CID 断言。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: AIL v0.4 `P5`（依据 `docs/architecture.md` §3.2、§6 与 §8 P5 里程碑）— 实现两阶段硬件协同性能升级：
  1. **P5-1（Program 粒度合并）**：4 层 `LLLA`（`3 × linear_attention + 1 × full_attention`）内联单 Program Decode 与融合 `final_norm + lm_head`，将单请求 64 层 Decode 发射次数由 **`67` 次收敛至 `18` 次**（`1` embed + `16` LLLA blocks + `1` fused norm+lm_head）。
  2. **P5-2 / P5-3（真批处理解码与零拷贝槽位池）**：新增只读视图 `PyPTOBackend.alloc_buffer_view`（基于 `ChipWorker.view_tensor` + `simpler.Worker` 偏移拷贝）与 `[max_slots, ...]` 连续槽位状态池 `ContiguousSlotStatePool`，并实现 `PyPTOBatchedLLLAExecutor` 与 `PyPTOQwen38Runner.decode_batch_step()`，在 `1 <= active_b <= max_slots <= 16` 下以 **每批总计 `18` 次发射** 完成异构序列位置并发解码（零层间 H2D/D2H 激活拷贝），并将 `use_llla_block_decode` / `use_batched_llla_decode` 可选参数接入 `PyPTOQwen38ServingAdapter`、`PyPTOQwen38BatchedServingAdapter` 与 `ail/serving/app.py`。
- **Model & Weight Baseline**：`Qwen/Qwen3.8-27B` BF16 文本主体（64 层 `LLLA × 16`，权重路径 `$AIL_WEIGHTS_DIR/qwen3_8_27b/`），仅使用 `percounter` 生产执行路径。
- **Branch & Worktree**：
  - 独立开发与验证工作树：`$AIL_WORKTREES/p5-opt`（分支 `feat/p5-opt`，基于 `main @ d0a6c61` 派生，尚未合入 `main`、未推送远端）。
  - `ail/` 对外部 `AgentGates` 保持零依赖；新增 P5 模块无 `typing.Any`、无 `typing.cast`、无 `# type: ignore`、无个人绝对路径（已通过 AST 与文本扫描门禁校验）。

### 1.1 Commit Chain & Changed Interfaces (`d0a6c61..d742e87`)

Code diff 统计：`git diff --shortstat d0a6c614f7af0b9c03b1d408b6d43db00892c38b..d742e87639bc13c00b4a6dcd1acbd1f5745634eb` = **`13 files changed, 6486 insertions(+), 104 deletions(-)`**（外加本审阅回执与 `docs/architecture.md` 文档提交）：

1. **`9e1bd9e` (`refactor(pypto)`)**：`support inline mode in composite decode layer builders`
   - `ail/backends/pypto/layer_composite.py`（`+187/-36`）：将 `make_attn_decoder_layer_decode_kernel` 与 `make_gdn_decoder_layer_decode_kernel` 核心构图体抽取为带 `name_prefix` 的 `@pl.jit.inline` 子图并暴露 `make_*_decoder_layer_decode_inline` 供 LLLA 块级编排复用，同时完整保留原有单层 `@pl.jit` 入口签名与 P2 `res1` BF16 舍入数值 AST 契约。
2. **`70d2cc9` (`feat(p5)`)**：`add 4-layer LLLA block decode, zero-copy slot pool, and batched LLLA decode`
   - `ail/backends/pypto/handles.py`（`+2/-0`）：`_BufferRecord` 增加 `is_view: bool` 与 `parent_handle_id: str | None`。
   - `ail/backends/pypto/backend.py`（`+132/-...`）：新增 `alloc_buffer_view`、视图感知的 `free_buffer` 与 `buffer_bytes_by_role`，以及 `_worker_copy_h2d` / `_worker_copy_d2h`（针对 `ChipWorker.copy_to`/`copy_from` 拒绝 `view_tensor` 内部指针的硬件边界，经由 `simpler.Worker` 的 `owner_buf` + `dst_offset`/`src_offset` 原语执行，同时复用 CPU fake worker 路径）。
   - `ail/backends/pypto/p5_program_granularity.py`（`+1194`）：实现 `LLLA_PATTERN`、`partition_llla_blocks`、`make_fused_final_norm_lm_head_kernel`、`make_llla_block_decode_kernel` 与 `PyPTOLLLABlockExecutor`。
   - `ail/backends/pypto/p5_batched_decode.py`（`+2675`）：实现 `ContiguousSlotStatePool`、`make_batched_fused_final_norm_lm_head_kernel`、`make_batched_gdn_layer_decode_inline`、`make_batched_attn_layer_decode_inline`、`make_batched_llla_block_decode_kernel` 与 `PyPTOBatchedLLLAExecutor`。
   - `ail/backends/pypto/qwen3_8_runner.py`（`+414/-...`）：新增 `use_llla_block_decode: bool = False`、`alloc_slot_state_pool`、`prepare_batched_decode` 与 `decode_batch_step`。
   - `ail/backends/pypto/batched_adapter.py`、`ail/backends/pypto/serving_adapter.py`、`ail/serving/app.py`：接入 `use_llla_block_decode: bool = False` 与 `use_batched_llla_decode: bool = False`（基于 `ContiguousSlotStatePool` 与 `decode_batch_step` 替换批处理解码循环），新增 CLI `--use-llla-block-decode`。
3. **`d742e87` (`test(p5)`)**：`add CPU and Ascend950PR NPU tests for LLLA granularity and batched decode`
   - `Makefile`、`tests/p2/test_weights_p2_cpu.py`、`tests/p5/test_p5_program_granularity.py`、`tests/p5/test_p5_batched_decode.py`：纳入 `tests/p5` 到 `make test-cpu`，为 `_CpuFakeWorker` 增加基于唯一指针序列的 `view_tensor` 模拟，新增 9 项 CPU 契约/Lowering/偏移拷贝/并发测试与 7 项 Card 2 PR 真机等价性与基准测试。

### 1.2 Scope Deviations & Contract Notes

- **Opt-in 默认开关策略**：为严守 `.agents/rules/10-agent-human-review.md` 与冻结 P2/P3/P4 `9/10` CID 回归契约，本里程碑将 `use_llla_block_decode` 与 `use_batched_llla_decode` 默认保留为 `False`（不静默修改既有默认并发/单请求测试契约）。是否将其升格为 P5 验收后的新默认生产路径，作为明确待决策项提交项目负责人。
- **未执行对比项边界**：`Ascend950PR Card 2` 上已严格对照同卡同权重的 `67`-launch P2-R5 生产基线与 `B=1` 基准；`Ascend950DT`（`dt_device_count=0`）及同精度 `vLLM Ascend` 外部基线均如实保留 **`NOT_RUN`**。

---

## 2. Design and invariants / 设计与不变量

### 2.1 Execution Paths / 实际执行路径

```text
[路径 A: 单请求 P5-1 (`use_llla_block_decode=True`, 18 launches/token)]
PyPTOQwen38Runner.decode_step
  -> token_io.embed_tokens_vt()                           [1 launch]
  -> 16 × PyPTOLLLABlockExecutor.forward_block()          [16 launches: 3×GDN + 1×Attn 内联]
     (io.hidden_a <-> io.hidden_b 设备常驻乒乓激活, 0 H2D/D2H)
  -> PyPTOLLLABlockExecutor.fused_final_norm_lm_head()    [1 launch: RMSNorm + LM Head]
  -> PyPTOBackend (percounter) -> Simpler ChipWorker -> Ascend950PR Card 2

[路径 B: 连续批处理 P5-2 (`use_batched_llla_decode=True`, 18 launches/batch_step)]
ContinuousBatchingEngine
  -> PyPTOQwen38BatchedServingAdapter (借用 ContiguousSlotStatePool 零拷贝视图槽位)
       |- PrefillChunkItem -> runner.prefill_chunk() (直接原地写入槽位视图, 0 拷贝)
       `- DecodeBatchItem[] -> runner.decode_batch_step(pool=pool)
            -> embed_tokens_batch_vt                      [1 launch, B <= max_slots <= 16]
            -> 16 × PyPTOBatchedLLLAExecutor.forward_block [16 launches, slot_ids/seq_lens 异构掩码]
            -> fused_final_norm_lm_head_batch             [1 launch, logits[0:active_b]]
  -> PyPTOBackend (percounter) -> Simpler ChipWorker -> Ascend950PR Card 2
```

### 2.2 Dependency Direction & Consumer Ownership / 依赖方向与消费关系

| 层级 | 新增/变更模块 | 仅允许依赖 | 当前直接消费者 |
|---|---|---|---|
| Backend Runtime | `ail/backends/pypto/{handles,backend}.py` | `ail/contracts`、标准库、`torch`、`pypto`、`simpler`（via `ChipWorker`） | `ContiguousSlotStatePool`、`PyPTOQwen38Runner`、`tests/p5/test_p5_batched_decode.py` |
| Backend Kernels & Executors | `ail/backends/pypto/{layer_composite,p5_program_granularity,p5_batched_decode}.py` | `ail/backends/pypto`、`ail/contracts`、`ail/models`、`pypto`、`torch` | `PyPTOQwen38Runner`、`tests/p5/test_p5_{program_granularity,batched_decode}.py` |
| Runner & Adapters | `ail/backends/pypto/{qwen3_8_runner,serving_adapter,batched_adapter}.py` | `ail/contracts`、`ail/models`、`ail/backends/pypto`、`torch` | `ail/serving/app.py`、`ContinuousBatchingEngine`、`S0RequestEngine` |
| Serving Wiring | `ail/serving/app.py` | `ail/contracts`、`ail/runtime`、`ail/backends/pypto/*_adapter` | 生产 CLI 与 `tests/p5/test_p5_batched_decode.py` |

### 2.3 State Lifecycle, Synchronization & Compile vs Runtime Boundary / 状态与不变量

- **单一物理 Owner 与零拷贝 View 生命周期**：`alloc_buffer_view()` 仅从根 `parent` 分配借用连续子切片并记录根 `parent_handle_id`；`buffer_bytes_by_role()` 跳过 `is_view=True` 条目，严防 HBM 占用重复统计；`free_buffer(view)` 仅失效当前视图，而 `free_buffer(parent)` 自动联级失效并清理所有现存子视图。
- **`ChipWorker` 视图偏移控制面拷贝**：`PyPTO` `ChipWorker.copy_to/copy_from` 按设计拒绝接收 `view_tensor` 返回的内部地址；`PyPTOBackend._worker_copy_h2d` 与 `_worker_copy_d2h` 统一先校验父分配存活，并在持有 `device_tensor.buffer` 与 `worker._impl`（`simpler.Worker`）时通过 `dst_offset` / `src_offset` 直接定位 owner `Buffer` 执行（覆盖 `copy_h2d`、`copy_d2h` 与 `reset_buffer`）。
- **槽位隔离与越界保护**：`ContiguousSlotStatePool` 跟踪 `_borrowed` 与 `_dirty_slots`，归还槽位后再借用强制清零（含 Conv/GDN 递归状态及 KV）；批处理内核对 `b >= active_b` 统一对输出激活与写入加掩码保护（GQA 使用 `b_safe = min(b, max(ab_idx - 1, 0))` 防止非法槽位读取并跳过 KV/GDN 写回）。
- **编译期 Task Scope vs 运行期 Task DAG**：P5 仅将 `4` 层内联计算体合并为更粗粒度的静态 `@pl.jit` Task Scope（单请求每块与批处理每块分别预注册为固定 `percounter` Callable，全局 CID 占用仅 `11/64` 与 `13/64`）；运行期仍由 `Simpler` `ChipWorker` 按固定形态 `TaskArgs` 执行，不引入动态构图或跨层设备流控制契约之外的同步机制。

### 2.4 Independent Review Findings & Closure / 独立冷启动审阅结论

> 冷启动独立审阅（**`Gemini 4 Hydrogen High` / 只读 `--mode plan`**）基于精确 `Code HEAD = d742e87639bc13c00b4a6dcd1acbd1f5745634eb` 审计全量 diff（`d0a6c61..d742e87`）、独立重跑 `make test-cpu` 并核验全部 Card 2 原始日志与 JSON 报告（`$AIL_EVIDENCE/p5/independent_review/review_report_r1.md`）：**0 Critical、0 Important、4 Non-blocking Minor**，最终裁决 **`VERDICT: APPROVE`**。

| 编号 | 级别 | 问题描述 | 处理状态 |
|---|---|---|---|
| **R1-Minor-1** | Minor (Non-blocking) | `PyPTOQwen38BatchedServingAdapter.from_weights_dir` 中 `return cls(...)` 位于 `try/except` 块外，若 `use_batched_llla_decode=True` 时 `alloc_slot_state_pool` 失败，`backend.close()` 需由调用方或后续纳入 `try` 块自动关闭 | 如实记录（非阻塞） |
| **R1-Minor-2** | Minor (Non-blocking) | `ContiguousSlotStatePool` 仅在 `borrow_slot_state`/`mark_slot_dirty` 记录 `_dirty_slots`，若外部直接绕过 adapter 向未借用 `slot_id` 写入后再 `borrow`，首次借用不会补零（现有集成路径均先 `alloc_slot` 再执行） | 如实记录（非阻塞） |
| **R1-Minor-3** | Minor (Non-blocking) | `qwen3_8_runner.prepare_batched_decode` 编译前按 `active_registered_handles` 预检预算，编译后由 `_assert_callable_budget_after_prepare` 兜底检查 `worker_occupied_cids < 64`，前后口径可进一步统一 | 如实记录（非阻塞） |
| **R1-Minor-4** | Minor (Non-blocking) | `layer_composite.py` `_attn_decoder_layer_decode_inline` 中既有 `_ = _l0` 占位符在编译时产生 `[UnusedVariableCheck]` 告警（与 P5 前既有行为一致，不影响数值与执行） | 如实记录（非阻塞） |

---

## 3. Reproduction and evidence / 复现与证据

- **软件栈与运行环境**（核自 `upstream.lock`）：Ubuntu `24.04.5 LTS`、Python `3.12.3`（`$AIL_VENV`）、`torch 2.10.0+cpu`、CANN `9.3.0`（`V100R001C13B066`）、`PTOAS v0.79`、`hw-native-sys/pypto@79e2fb55`、`simpler@dcb6a367`、`pto-isa@45435c06`、`pypto-lib@c8a48d12`。
- **真机环境**：`Ascend950PR` Physical Card `2`（`npu:2`，`AgentGates device_runtime.open_device_window("2", exclusive=True)` 独占窗口；测试前后 `npu-smi info` 均确认 `0` 进程残留，退出后 HBM 回到 `5464 / 131072 MiB`）。

| Case ID | Class | Target | Revision | Command / Raw Evidence | Outcome | Numeric Result / Reason |
|---|---|---|---|---|---|---|
| `CPU-FULL` | required | Host CPU | `d742e87` | `make test-cpu AIL_PYTHON=$AIL_VENV/bin/python` | **`PASS`** | **`258 passed, 135 deselected in 106.62s`**（`0 failed, 0 skipped`） |
| `CPU-INDEP-RERUN` | required | Host CPU | `d742e87` | 冷启动审阅独立执行 `make test-cpu`（`$AIL_EVIDENCE/p5/independent_review/review_report_r1.md`） | **`PASS`** | **`258 passed, 135 deselected in 105.67s`** |
| `AIL-NPU-CPU` | required | Host CPU Gate | `d742e87` | `agent_gates.cli run --adapter ail-npu --source $AIL_WORKTREES/p5-opt --gate ail-npu-cpu` -> `$AIL_EVIDENCE/p5/ail_npu_cpu_final.json` | **`PASS`** | `runId=80422f54ba3eec65d252d0a212b32ec1`, `testsCollected=249, testsPassed=249, skipped=0, failed=0, historicalPassReuse=false` |
| `P5-CARD2-NPU-FULL` | required | PR `npu:2` | `d742e87` | `pytest tests/p5/test_p5_program_granularity.py tests/p5/test_p5_batched_decode.py -m npu` -> `$AIL_EVIDENCE/p5/p5_final_card2.log` | **`PASS`** | **`7 passed, 9 deselected in 572.99s`**（含小规格核对 + 两次真实 64 层 27B BF16 全量基准与等价测试） |
| `P5-1-64L-NPU` | required | PR `npu:2` | `d742e87` | 同上（`$AIL_EVIDENCE/p5/p5_1_64l_report.json`） | **`PASS`** | 发射 `67 -> 18`；`8/8` 步 `rel_l2=0.0, argmax 8/8`；`88.77 ms (11.27 tok/s) -> 68.39 ms (14.62 tok/s)`（**`1.298x`**）；`11/64` CIDs |
| `P5-2-64L-BATCH-NPU` | required | PR `npu:2` | `d742e87` | 同上（`$AIL_EVIDENCE/p5/p5_2_batched_64l_report.json`） | **`PASS`** | `18` 发射/批；`B=4` 异构 `24/24` 点 `rel_l2=0.0, argmax 24/24`；`B=1` `15.92 tok/s` -> `B=4` **`58.52 tok/s`** (**`3.675x`**) -> `B=8` **`105.55 tok/s`** (**`6.628x`**)；`13/64` CIDs |
| `INDEP-REVIEW-R1` | required | Repo + Evidence | `d742e87` | 冷启动 `agy --model gemini-4-hydrogen-high --mode plan` -> `$AIL_EVIDENCE/p5/independent_review/review_report_r1.md` | **`APPROVE`** | 0 Critical / 0 Important / 4 Non-blocking Minor |
| `P0-DT` | probe | Ascend950DT | — | `upstream.lock` 硬件探测 | **`NOT_RUN`** | `dt_available=false`, `dt_device_count=0`，非阻塞 |
| `VLLM-ASCEND-MATCHED` | probe | PR `npu:2` | — | 同精度外部服务对照基线 | **`NOT_RUN`** | 本轮聚焦 P5-1/P5-2 核内粒度与批处理吞吐闭环，未开展外部 `vLLM Ascend` 同卡对照 |

### 3.1 Real 64-Layer Performance & `[STRACE]` Progression (`Qwen/Qwen3.8-27B` BF16, Card 2 `npu:2`)

| 路径 / 批量 | 每步发射 | 编译耗时 (ms) | Clean Latency mean / med (ms) | 聚合吞吐 (tok/s) | 单请求 (tok/s) | `[STRACE]` Host / Device / AICore (ms) | `[STRACE]` Dispatch / Sync (ms) | CID 占用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P2-R5 基线 (`B=1`, `67`-launch) | `67` | `19,364.93` | `88.77 / 88.91` | `11.27` | `11.27` | `108.39 / 54.25 / 39.41` | `18.33 / 11.53` | `9 / 64` |
| **P5-1 LLLA + Fused Head (`B=1`)** | **`18`** | `5,964.42` | **`68.39 / 69.05`** | **`14.62`** (**`1.298x`**) | `14.62` | `64.51 / 40.86 / 39.08` | `6.49 / 3.66` | `11 / 64` |
| **P5-2 Batched LLLA (`B=1`)** | **`18`** | `5,940.74` | `62.80 / 62.74` | `15.92` (`1.00x`) | `15.92` | — | — | `13 / 64` |
| **P5-2 Batched LLLA (`B=4`)** | **`18`** | — | `68.36 / 68.11` | **`58.52`** (**`3.675x`**) | `14.63` | `71.31 / 46.66 / 45.75` | `6.43 / 3.37` | `13 / 64` |
| **P5-2 Batched LLLA (`B=8`)** | **`18`** | — | `75.79 / 75.01` | **`105.55`** (**`6.628x`**) | `13.19` | `79.10 / 53.63 / 52.72` | `6.39 / 3.32` | `13 / 64` |

---

## 4. Conclusion and human decision / 结论与人工决策

- **Foundation status**：**`READY_FOR_REVIEW`**
  - P5-1（`4` 层 LLLA Decode + 融合 `final_norm + lm_head`）与 P5-2/P5-3（`alloc_buffer_view`、`simpler.Worker` 偏移拷贝、`ContiguousSlotStatePool`、真批处理 `18`-launch Decode 与 serving 可选透传）已全部实现，并在精确 `Code HEAD @ d742e87` 上通过 Host CPU（`258/258`）、`AgentGates ail-npu-cpu`（`PASS`）、`Ascend950PR Card 2` 全套真机测试（`7/7`）与冷启动独立审阅（`VERDICT: APPROVE`）。
- **Probe / Non-blocking disclosures**：
  - `Ascend950DT`（`P0-DT`）与同精度 `vLLM Ascend` 基线对照（`VLLM-ASCEND-MATCHED`）保留为 **`NOT_RUN`**。
  - 冷启动独立审阅列出 4 项 Non-blocking Minor 观察项（`from_weights_dir` `try` 块包裹边界、未借用槽位直接写入标记、预算预检口径统一、既有占位变量 `_ = _l0` 告警）。
- **Independent Reviewer**：
  - Identity：**Cold-Start Independent Reviewer (Round 1) / `Gemini 4 Hydrogen High`**（`agy --model gemini-4-hydrogen-high --mode plan`）。
  - Reviewed Revision：`d742e87639bc13c00b4a6dcd1acbd1f5745634eb`（覆盖 `d0a6c61..d742e87`）。
  - Rerun & Verdict：独立重跑 `make test-cpu` **`258 passed, 135 deselected in 105.67s`** 并核验 `ail_npu_cpu_final.json`、`p5_final_card2.log`、`p5_1_64l_report.json` 与 `p5_2_batched_64l_report.json`，裁决 **`VERDICT: APPROVE`**。
- **Recommended next scope / 待人工决策事项**：
  1. **P5 验收签批与合入主线**：若认可当前 `READY_FOR_REVIEW` 成果及 `P0-DT`/`VLLM-ASCEND-MATCHED` 诚实披露，请回复签批 **`ACCEPTED`**，并明确是否授权将 `feat/p5-opt` 合入本地 `main`、推送 `origin/main` 与清理临时 Worktree。
  2. **P5 优化开关默认策略**：当前 `use_llla_block_decode` 与 `use_batched_llla_decode` 默认保持 `False`（避免静默改变既有 P2/P3/P4 `9/10` CID 测试断言）；请决定继续保持 opt-in 默认值，或在后续专项 PR 中将生产默认入口切换至 `True`（同步调整 `9/10` CID 断言及开展 `vLLM Ascend` 对照压测）。
  3. **下一阶段授权（P6 或先补 `vLLM Ascend` 对照）**：请决定是否按 `docs/architecture.md` §8 启动 P6（协同推理算法实验），或先补测同精度 `vLLM Ascend` 对照与端到端 HTTP/SSE 高并发批处理基准。
- **Human acceptance**: `PENDING`（待项目负责人审阅后签批）
