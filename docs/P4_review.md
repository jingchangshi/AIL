# Milestone review receipt / 四联审阅回执 — AIL v0.4 P4（Hybrid Cache、Continuous Batching 与 Chunked Prefill）

> **Status note（审阅状态）**: **P4 已获项目负责人正式 `ACCEPTED`（`2026-12-08T23:16:46+08:00`），并已本地 `ff-only` 合入 `AIL main`；Human acceptance: `ACCEPTED` (`2026-12-08T23:16:46+08:00`)**
> - **Code HEAD（全部 `ail/`、`tests/` 最终验证提交）**: `2650ea6740f8921add83cb9a4c699df7b3ae5205`（分支 `feat/p4-batching`）
> - **AIL Base (`main` & `origin/main`)**: `f6fac63ab569d96080040cdbb0159e3b54b4147e`
> - **AgentGates Baseline (`main` & `origin/main`)**: `8d6e95d24a1ab3d0707386f706f46c9604463f03`（含 `ail-npu-serving` 门禁）
> - **硬件与范围边界**: 真机端到端验证通过外部 `AgentGates run-pool`（`--gate ail-npu-serving --device-pool 2,1,0 --verify-requirements`）在授权 `Ascend950PR` Physical Card 2（`npu:2`，`occupancy="free"`，`externalOccupancyStreak=0`）上独占执行真实 `Qwen/Qwen3.8-27B` BF16 64 层权重；`Ascend950DT` 保持 **`NOT_RUN`**（非阻塞扩展）；离线 `.ail_venv` 未安装官方 `openai` Python SDK，`OPENAI-PY-SDK` 记为 **`NOT_RUN`**。未合入 `main`、未推送 `feat/p4-batching`、未启动 P5。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: AIL v0.4 `P4`（依据 `docs/architecture.md` §2、§5 与 §8 P4 里程碑）— 实现两级 Hybrid Cache（Paged KV 页表 + 请求隔离 GDN/Conv 常驻槽位）、连续批处理调度引擎（`ContinuousBatchingEngine`）、Chunked Prefill 与 Decode 交错调度、前缀快照缓存与多槽位状态克隆（`copy_state`），并适配复用 P3 OpenAI HTTP/SSE 服务。
- **Model & Weight Baseline**: `Qwen/Qwen3.8-27B` BF16 文本主体（64 层 `LLLA x 16`，Revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`，权重路径 `$AIL_WEIGHTS_DIR/qwen3_8_27b/`），复用 `percounter + PyPTOCompositeLayerExecutor` 默认生产路径（`9 / 64` CIDs）。
- **Branch & Worktree**:
  - 独立开发与验证工作树：`$AIL_WORKTREES/p4-batching`（分支 `feat/p4-batching`，基于 `f6fac63` 派生，尚未合入 `main`、未推送远端）。
  - `ail/` 对外部 `AgentGates` 保持零依赖，P4 新增服务与运行时代码全部使用 Python 3.12 标准库零新增外部依赖，源码与测试变更中零 `Any`、零 `typing.cast`、零 `# type: ignore`、零个人主目录绝对路径。

### 1.1 Commit Chain & Changed Interfaces (`f6fac63..2650ea6`)

Code diff 统计：`git diff --shortstat f6fac63ab569d96080040cdbb0159e3b54b4147e..2650ea6740f8921add83cb9a4c699df7b3ae5205` = **`16 files changed, 3682 insertions(+), 51 deletions(-)`**（外加本审阅回执与里程碑状态文档提交）：

1. **`3639105` (`feat(p4)`)**：`add HybridCacheManager, ContinuousBatchingEngine, and PyPTO batched adapter`
   - `ail/contracts/cache.py`、`ail/contracts/runtime.py`、`ail/contracts/__init__.py`：新增 `HybridCacheConfig`、`CacheHandle`、`HybridCacheStats`、`PrefillChunkItem`、`DecodeBatchItem`、`BatchPlan`、`BatchStepOutput`、`BatchedTextModelRunner`、`ServingRunnerMetaProtocol` 与 `ServingEngineProtocol`。
   - `ail/runtime/hybrid_cache.py`：实现 `HybridCacheManager`（页表分配与引用计数 `_page_refcounts`、独占 `gdn_slot`/`conv_slot`、基于 `(model_id, model_revision, dtype, prefix_tokens)` 的 LRU 前缀快照、in-flight 延迟释放、`invalidate()` 单请求隔离）。
   - `ail/runtime/batch_engine.py`、`ail/runtime/__init__.py`：实现 `ContinuousBatchingEngine`（FIFO 背压排队、Chunked Prefill 与 Decode 交错、`mark_in_flight`/`commit` 严格设备边界提交、断连合作式取消及单请求采样/NaN 隔离）。
   - `ail/backends/pypto/qwen3_8_runner.py`、`ail/backends/pypto/batched_adapter.py`：新增 `PyPTOQwen38Runner.copy_state()` 与实现 `BatchedTextModelRunner` 的 `PyPTOQwen38BatchedServingAdapter`（管理多 `HybridDeviceState` 槽位与实卡 HBM/CID 监控）。
   - `ail/serving/server.py`、`ail/serving/app.py`：HTTP 服务端通过 `ServingEngineProtocol` 同时兼容 S0/S2 引擎，新增 `create_qwen38_batched_serving_server()`。
2. **`b50fbc6` (`test(p4)`)**：`add Hybrid Cache, equivalence, chunked interleaving, and batched NPU tests`
   - 新增 `tests/serving/test_p4_batching_cpu.py` 与 `tests/serving/test_p4_batching_real_a5.py`，更新 `tests/unit/test_contracts.py`（纳入 `ail/contracts/cache.py` AST 卫生扫描）。
3. **`573276b` (`fix(runtime)`)**：`close factory-created runners on worker thread to release ChipWorker`
   - 解决真机跨测试同进程运行 `test_p3_serving_real_a5.py` + `test_p4_batching_real_a5.py` 时暴露的跨线程清理缺陷：在 `S0RequestEngine`（`ail/runtime/engine.py`）与 `ContinuousBatchingEngine`（`ail/runtime/batch_engine.py`）中记录 `_runner_created_on_worker`，确保 `runner_factory()` 初始化的 Runner 无论正常退出还是启动失败均在原 worker 线程调用 `runner.close()`（与 `simpler.ChipWorker.finalize()` 线程亲和约束一致），并在 `test_p3_serving_cpu.py` 与 `test_p4_batching_cpu.py` 补充回归测试。
4. **`cc2370e` (`fix(runtime)`)**：`pre-allocate resident active slots at ContinuousBatchingEngine startup`
   - 在 `ContinuousBatchingEngine._worker_loop` 启动阶段预分配全部常驻槽位，避免懒分配导致运行期 HBM 阶跃（使稳态 HBM 泄漏检测 `<= 64 MiB` 从首请求即成立且失败快速暴露于 `wait_ready()`）。
5. **`60e3812` (`fix(p4)`)**：`harden poison draining, deferred reset, snapshot rollback, cache lock, and state cleanup`
   - 闭环 Round 1 独立审阅全部 4 项 Important 与 4 项 Minor 发现：`HybridCacheManager` 引入 `threading.RLock()` 与 `discard_prefix_snapshot()`；`ContinuousBatchingEngine` 修复 `_release_slot_safe` 置毒排空与防忙等、延迟 `reset_slot` 失败跳过 `cache.commit()`、前缀快照 `alloc_slot`/`copy_slot_state` 异常回滚与置毒、启动预分配包含 `max_prefix_snapshots` 槽位；`batched_adapter.alloc_slot()` 覆盖无效旧状态前调用 `free_state()`；`qwen3_8_runner.copy_state()` 拷贝前先置 `dst_state.is_valid = False`；`openai_protocol.parse_completion_request` 改用 `ServingRunnerMetaProtocol` 注解。
6. **`2650ea6` (`test(p4)`)**：`add R1 review fault-injection tests and real-NPU prefix-caching coverage`
   - 在 `tests/serving/test_p4_batching_cpu.py` 补充 Round 1 全部故障注入与并发 `stats()` 压测并修正混合 `/v1/chat/completions` + `/v1/completions` 并发用例；在 `tests/serving/test_p4_batching_real_a5.py` 开启 `enable_prefix_caching=True` 与 `prefix_hits >= 1` 真机端到端验证。

### 1.2 Scope Deviations & Architectural Notes

- **多槽位并发调度 vs. 跨请求融合 Ragged Kernel**：P4 通过 `ContinuousBatchingEngine` + `HybridCacheManager` + `PyPTOQwen38BatchedServingAdapter` 在设备侧管理多份物理隔离的 `HybridDeviceState`（含 GDN 卷积/递归状态与 Attn KV 缓存），实现多请求 Chunked Prefill / Decode 交错、前缀快照复用与请求级取消/异常隔离；不改造底层 `percounter` 固定形状 PyPTO Composite Layer Program，跨请求 packed kernel 融合与设备侧 DAG 调度属于后续 P5 范畴。

---

## 2. Design and invariants / 设计与不变量

### 2.1 Execution Path / 端到端真实执行路径

```text
HTTP/SSE Clients (POST /v1/chat/completions, /v1/completions; GET /healthz, /metrics, /v1/models)
  -> _AILRequestHandler (ail/serving/server.py) & parse_completion_request(ServingRunnerMetaProtocol)
  -> ContinuousBatchingEngine (ail/runtime/batch_engine.py, single worker thread `ail-s2-worker`)
       <-> HybridCacheManager (ail/runtime/hybrid_cache.py, RLock-protected KV pages + GDN/Conv slots + Prefix LRU)
  -> PyPTOQwen38BatchedServingAdapter (ail/backends/pypto/batched_adapter.py, BatchedTextModelRunner)
  -> PyPTOQwen38Runner (`percounter` + `use_layer_composite=True`, 9/64 CIDs, prefill_chunk + decode_step + copy_state)
  -> PyPTODecoderLayerRunner -> PyPTOCompositeLayerExecutor + TokenIO
  -> PyPTOBackend -> Simpler ChipWorker (CANN 9.3.0, thread-affine teardown) -> Ascend950PR Physical Card 2
```

### 2.2 Dependency Direction & Component Ownership / 依赖方向与消费关系

| 层级 | 新增/变更模块 | 仅允许依赖 | 当前直接消费者 |
|---|---|---|---|
| Contracts | `ail/contracts/{cache,runtime,__init__}.py` | Python 标准库、`ail/contracts/backend.py` (`HostArray`) | `ail.runtime`、`ail.serving`、`ail.backends.pypto.batched_adapter` |
| Backends | `ail/backends/pypto/{qwen3_8_runner,batched_adapter}.py` | `ail.contracts`、`ail.models`、`ail.backends.pypto`、`torch` | `ail.serving.app`（`create_qwen38_batched_serving_server`） |
| Runtime | `ail/runtime/{hybrid_cache,batch_engine,engine,__init__}.py` | `ail.contracts`、`torch`、标准库（`hybrid_cache.py` 纯标准库） | `ail.serving.server`、`ail.serving.app`、`tests/serving/test_p4_batching_cpu.py` |
| Serving | `ail/serving/{openai_protocol,server,app}.py` | `ail.contracts`、`ail.runtime`、`http`（仅 `app.py` 组合后端） | `tests/serving/test_p4_batching_{cpu,real_a5}.py` |

### 2.3 State Lifecycle, Synchronization & Compile vs Runtime Boundary / 状态与同步不变量

- **线程亲和 `ChipWorker` 生命周期与常驻槽位预分配**：`S0RequestEngine` 与 `ContinuousBatchingEngine` 对 `runner_factory()` 创建的 Runner 均在原 worker 线程 `finally`/`except` 退出阶段关闭，消除跨线程 `ChipWorker.finalize()` `RuntimeError`；`ContinuousBatchingEngine` 在就绪前预分配全部 `max_active_slots + max_prefix_snapshots` 槽位。
- **两级混合缓存隔离与原子提交**：KV 页表按页引用计数共享（前缀快照命中与驱逐均通过 `RLock` 保护），GDN 卷积/递归状态严格绑定请求独占物理槽位（通过 `copy_state` 从只读前缀快照槽位显式克隆至请求新槽位）；`mark_in_flight()` 在设备步骤执行期间锁定槽位，仅在设备返回后执行 `commit()` 与 `reset_slot()`。
- **故障与中毒隔离**：单请求采样异常或 NaN 仅触发 `invalidate()` 并失败当前请求；`execute_batch_plan()` 异常、`reset_slot()` 异常、延迟 `reset_slot()` 异常或前缀快照 `alloc_slot`/`copy_slot_state` 异常均执行 `_retire_device_poisoned()`（含快照回滚、`free_slot()` 与排队 `_fail_queued_locked()`），并让 `_worker_loop` 休眠避免 100% CPU 空转。
- **编译期 Task Scope vs 运行期 Task DAG**：P4 调度层仅通过 `BatchedTextModelRunner.execute_batch_plan(BatchPlan)` 驱动已有 `percounter` 9-CID 静态计算图，不改变编译期 Task Scope 与 Simpler 运行期 Task DAG。

### 2.4 Independent Review Findings & Closure / 独立冷启动审阅闭环记录

> Round 1 冷启动独立审阅（`Gemini 4 Hydrogen High`）基于 `cc2370e` 提出 **0 Critical、4 Important、4 Minor**（裁决 `CHANGES_REQUIRED`）；完成 `60e3812` 与 `2650ea6` 修复并重跑全量 CPU 与 Card 2 真机门禁后，Round 2 冷启动独立审阅（基于 `2650ea6`）确认 Round 1 全部 8 项问题 **`CLOSED`**，裁决 **`VERDICT: APPROVE`**（**0 Critical、0 Important**，附 2 项不阻塞合入的 Minor 观测项如下表实录）。

| 编号 | 级别 | 问题描述 | 修复摘要与验证（`60e3812` / `2650ea6`） | Round 2 核验 |
|---|---|---|---|---|
| **R1-Important-1** | Important | `_release_slot_safe` 置毒未排空 `_waiting`/活跃请求导致 `_worker_loop` 空转 | `_release_slot_safe` 返回置毒原因触发 `_retire_device_poisoned`，`_worker_loop` 首部检查 `_poisoned` 排空并休眠等待；`_ResetFailRunner` 注入测试通过 | `CLOSED` |
| **R1-Important-2** | Important | 延迟 `reset_slot` 失败 `break` 后落入 `cache.commit()` 抛 `KeyError` | 引入 `deferred_reset_failed` 标志并在 `for` 后 `if deferred_reset_failed or self._poisoned: continue`；`_DeferredResetFailRunner` 测试通过 | `CLOSED` |
| **R1-Important-3** | Important | 前缀快照 `alloc_slot`/`copy_slot_state` 无异常保护与回滚 | 启动预分配含快照槽位；拷贝加 `try/except`，失败执行 `discard_prefix_snapshot()`、`free_slot()`、`_retire_device_poisoned()` 并 `break`；`_CopyFailRunner` 测试通过 | `CLOSED` |
| **R1-Important-4** | Important | `HybridCacheManager.stats()` 跨线程遍历修改中字典竞态 | `HybridCacheManager` 引入 `threading.RLock()` 同步全部公共方法；4 读线程 200 轮并发写读压测无异常 | `CLOSED` |
| **R1-Minor-1** | Minor | `PyPTOQwen38BatchedServingAdapter.alloc_slot()` 覆盖无效旧状态前未释放设备缓冲 | 检测到无效旧状态时先 `pop` 并调用 `free_state()`；单测验证旧状态被回收 | `CLOSED` |
| **R1-Minor-2** | Minor | `PyPTOQwen38Runner.copy_state()` 中途异常时未标记 `dst_state.is_valid = False` | 拷贝前先置 `is_valid=False`，异常保留原因并重抛，全量成功后恢复 `True`；单测验证通过 | `CLOSED` |
| **R1-Minor-3** | Minor | `parse_completion_request` 参数注解仍为 `TextModelRunner` | 已更新为 `ServingRunnerMetaProtocol`，`ail/serving/` 无残留 `TextModelRunner` | `CLOSED` |
| **R1-Minor-4** | Minor | 真机未测 `enable_prefix_caching=True` 及并发测试注释笔误 | 真机开启 `enable_prefix_caching=True` 且 `prefix_hits=1` 实测通过；CPU 并发压测修正为奇偶混发 `/v1/chat/completions` + `/v1/completions`（56 完成 `0` 失败） | `CLOSED` |
| **R2-Minor-1** | Minor (Non-blocking) | `_admit_waiting` 槽位准备异常置毒时若已有 `_active` 兄弟请求，留待下一轮设备调用才触发 `_retire_device_poisoned` | Round 2 标注为不阻塞合入观测项，后续可顺手加固 | `OPEN (Non-blocking)` |
| **R2-Minor-2** | Minor (Non-blocking) | `test_p4_ast_dependency_boundaries_and_hygiene` 的 `p4_files` 元组未显式列入 `openai_protocol.py` 与 `qwen3_8_runner.py` | Round 2 已通过全量 diff 检索确认二者零违规且标注为不阻塞合入观测项 | `OPEN (Non-blocking)` |

---

## 3. Reproduction and evidence / 复现与证据

- **软件栈与运行环境**（与 `upstream.lock` 一致）：Python `3.12.3`（`.ail_venv`）、`torch 2.10.0+cpu`、CANN `9.3.0`（`V100R001C13B066`）、`PTOAS v0.79`、`hw-native-sys/pypto@79e2fb55`、`simpler@dcb6a367`、`pto-isa@45435c06`、`pypto-lib@c8a48d12`。
- **真机环境**：`Ascend950PR` Physical Card `2`（`npu:2`，`AgentGates run-pool --device-pool 2,1,0 --verify-requirements`，`occupancy="free"`，`externalOccupancyStreak=0`）。

| Case ID | Class | Target | Revision | Command / Raw Evidence | Outcome | Numeric Result / Reason |
|---|---|---|---|---|---|---|
| `MAIN-NPU-SERVING` | required | PR `npu:2` | `f6fac63` (`main`) | `agent_gates.cli run-pool --workspace ail --adapter ail-npu --gate ail-npu-serving --device-pool 2,1,0 --verify-requirements` -> `$AIL_EVIDENCE/p3/run_pool_serving_main.json` (`runId=13b3faaf969c2bfa95c06db6781f3398`) | **`PASS`** | 4 项门禁全 `PASS`（`testsCollected=1, testsPassed=1, testsSkipped=0, testsFailed=0` in `265.78s`）；`base_hbm_mb=57928.0 -> end_hbm_mb=57928.0`、`vm_hwm_mb=3281.5`、`cids=9` |
| `CPU-FULL` | required | Host CPU | `2650ea6` | `make test-cpu AIL_PYTHON=$AIL_VENV/bin/python`（Round 2 独立复测） | **`PASS`** | **`249 passed, 128 deselected in 99.06s (0:01:39)`**（`failed=0, skipped=0`；含 `test_contracts.py` `14/14`、`test_p3_serving_cpu.py` `7/7`、`test_p4_batching_cpu.py` `8/8`） |
| `P4-CPU-BATCHING` | required | Host CPU | `2650ea6` | 含于上述 `make test-cpu`（`tests/serving/test_p4_batching_cpu.py`） | **`PASS`** | **`8 passed`**（AST/DAG 边界、KV 页表引用计数与回滚、跨版本快照键、Packed vs 独立边界长度等价、`max_prefill_chunks_per_turn` 交错、56 次混合 HTTP/SSE 压测与取消、worker 线程关闭与 R1 故障注入） |
| `P4-NPU-SERVING-CARD2` | required | PR `npu:2` | `2650ea6` | `agent_gates.cli run-pool --workspace ail --adapter ail-npu --gate ail-npu-serving --source $AIL_WORKTREES/p4-batching --device-pool 2,1,0 --verify-requirements` -> `$AIL_EVIDENCE/p4/run_pool_p4_batching.json` (`runId=f728dd0ed2599995e5d75b452a8e556f`, `$AIL_EVIDENCE/p0.1/gate_runs/serving_20261208T131053Z_1802583/pytest_serving.log`) | **`PASS`** | 4 项门禁全 `PASS`（`testsCollected=2, testsPassed=2, testsSkipped=0, testsFailed=0` in `554.51s`）；P3 回归 `base_hbm_mb=62752.0 -> end_hbm_mb=62727.0` (`-25.0 MiB`), `vm_hwm_mb=3281.1`, `cids=9`；P4 3 并发等价 + 前缀缓存 + 断连取消 `base_hbm_mb=62491.0 -> end_hbm_mb=62487.0` (**`-4.0 MiB` <= 64 MiB**), **`prefix_hits=1`**, `vm_hwm_mb=3290.9`, `cids=9` |
| `INDEP-REVIEW-R1` | required | Repo + Evidence | `cc2370e` | 冷启动 `agy gemini-4-hydrogen-high --mode=plan` -> `$AIL_EVIDENCE/p4/independent_review/review_report_r1.md` | `CHANGES_REQUIRED` | 0 Critical、4 Important、4 Minor（已于 `60e3812` / `2650ea6` 全部闭环） |
| `INDEP-REVIEW-R2` | required | Repo + Evidence | `2650ea6` | 冷启动 `agy gemini-4-hydrogen-high --mode=plan` -> `$AIL_EVIDENCE/p4/independent_review/review_report_r2.md` | **`APPROVE`** | 独立复测 `make test-cpu` **`249 passed`**，确认 R1 8/8 `CLOSED` 并核验 `f728dd0ed2599995e5d75b452a8e556f` 真机证据，0 Critical / 0 Important / 2 Non-blocking Minor |
| `OPENAI-PY-SDK` | probe | Host CPU | — | 离线 `.ail_venv` 依赖检查 | **`NOT_RUN`** | 离线环境未安装 `openai` Python 包；以标准库 `http.client` / `socket` 验证 OpenAI 线协议 |
| `P0-DT` | probe | Ascend950DT | — | 主机探测 | **`NOT_RUN`** | 主机 `dt_count=0`，非 P4 阻塞项 |

---

## 4. Conclusion and human decision / 结论与人工决策

- **Foundation status**: **`ACCEPTED`（`2026-12-08T23:16:46+08:00` 人工签批通过，已本地 `ff-only` 合入 `AIL main`）**
  - P4 Hybrid Cache（Paged KV + 隔离 GDN/Conv 槽位 + 前缀快照）、`ContinuousBatchingEngine`（Chunked Prefill 交错与多请求批调度）、PyPTO 多槽位适配层、线程亲和 `ChipWorker` 退场修复及启动常驻槽位预分配均已完成实现，并在 Host CPU（`249/249 PASS`）与独占 `Ascend950PR Card 2` 真机（`AgentGates ail-npu-serving` P3+P4 `2/2 PASS`，含 `prefix_hits=1` 与 `-4.0 MiB` HBM 稳态零泄漏）验证通过。
- **Probe / Non-blocking disclosures**:
  - Round 2 独立审阅遗留 2 项 Non-blocking Minor（`_admit_waiting` 置毒时对既有 `_active` 兄弟请求的前瞻退役优化；AST 列表增补 `openai_protocol.py`/`qwen3_8_runner.py`），不阻塞 P4 语义正确性与稳定性。
  - `Ascend950DT`（`P0-DT`）与 `OPENAI-PY-SDK` 维持 **`NOT_RUN`**；P4 侧重运行时调度与多请求状态槽位隔离，跨请求 fused batched kernel 属于 P5 范畴。
- **Independent Reviewer**:
  - Identity: **Cold-Start Independent Reviewer (Round 2) / `Gemini 4 Hydrogen (High)`**（`agy --model=gemini-4-hydrogen-high --mode=plan`）。
  - Reviewed Revision: `2650ea6740f8921add83cb9a4c699df7b3ae5205`（覆盖 `f6fac63..2650ea6`）。
  - Rerun & Verdict: 独立复测 `make test-cpu` **`249 passed, 128 deselected in 99.06s`** 并核验 `runId=f728dd0ed2599995e5d75b452a8e556f`，裁决 **`VERDICT: APPROVE`**（`$AIL_EVIDENCE/p4/independent_review/review_report_r2.md`）。
- **Recommended next scope / 建议下一步决策**：
  1. **批准 P4 签批并授权主线收口**：若认可上述结果及 2 项 Non-blocking Minor 披露，请人工签批 **`ACCEPTED`**，并明确是否授权将 `feat/p4-batching` `ff-only` 合入本地 `main`（及按需推送 `origin/main` 与清理 `p4-batching` Worktree）。
  2. **推进 P5**：在 P4 验收后按 `docs/architecture.md` §8 启动 **P5（PyPTO Program 粒度、常驻 Buffer、设备 DAG 与 A5 Kernel 性能优化，含 packed multi-request kernel 与跨层消同步研究）**。
- **Human acceptance**: `ACCEPTED` (`2026-12-08T23:16:46+08:00`，验收基线：`feat/p4-batching @ 2650ea6740f8921add83cb9a4c699df7b3ae5205`)
