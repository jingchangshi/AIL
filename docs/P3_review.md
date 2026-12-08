# Milestone review receipt / 四联审阅回执 — AIL v0.4 P3（HTTP/SSE OpenAI 服务、S0 生命周期、取消与状态隔离）

> **Status note（审阅状态）**: **P3 已获项目负责人正式 ACCEPTED（`2026-12-08T17:31:21+08:00`），并已本地 `ff-only` 合入 `AIL main`；Human acceptance: `ACCEPTED` (`2026-12-08T17:31:21+08:00`)**
> - **Code HEAD（全部 `ail/`、`tests/`、`Makefile` 最终验证提交）**: `c3f1aa3f804dcaf580f65abc2fb7de12763fd41c`（分支 `feat/p3-serving`）
> - **AIL Base (`main` & `origin/main`)**: `88a46bbd01ea3d45de22fde781899f08d5833824`
> - **AgentGates Baseline (`main` & `origin/main`)**: `1ee424c972fe7a6ab689a1bdf9f57dd087682ae2`
> - **硬件与范围边界**: 真机端到端验证通过 `AgentGates` `open_device_window("2", exclusive=True)` 在授权 `Ascend950PR` `npu:2`（`soc=Ascend950PR_9579`, `OMP_NUM_THREADS=8`, `MALLOC_ARENA_MAX=2`）上独占执行真实 `Qwen/Qwen3.8-27B` BF16 权重；`Ascend950DT` 保持 **`NOT_RUN`**（非阻塞扩展）；离线 `.ail_venv` 未安装官方 `openai` Python SDK，`OPENAI-PY-SDK` 记为 **`NOT_RUN`**（以纯标准库 `http.client` / `socket` 与 OpenAI 线协议契约回归替代验证）。未触碰 P4（Continuous Batching / Paged KV / Hybrid Cache）、MK3 Compiler、TLA 或 Modal（`$0`）。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: AIL v0.4 `P3`（依据 `docs/architecture.md` §2 与 §8 P3 里程碑）— 实现纯 Python 3.12 标准库零新增外部依赖的 S0 单请求执行引擎、OpenAI 兼容 HTTP/SSE 服务、请求队列/背压、流式 UTF-8 增量解码、断连合作式取消、`runner.reset()` 状态复位隔离及后端中毒健康隔离。
- **Model & Weight Baseline**: `Qwen/Qwen3.8-27B` BF16 文本主体（64 层 `LLLA × 16`，Revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`，权重路径 `$AIL_WEIGHTS_DIR/qwen3_8_27b/`），复用了 P2-PERF 已验收的 `percounter + PyPTOCompositeLayerExecutor` 默认生产路径（`9 / 64` CIDs）。
- **Branch & Worktree**:
  - 独立开发与验证工作树：`$AIL_WORKTREES/p3-serving`（分支 `feat/p3-serving`，基于 `88a46bb` 派生，尚未合入 `main`、未推送远端）。
  - 外部 `AgentGates` `main` 保持洁净（`1ee424c`），`ail/` 对 `AgentGates` 保持零依赖。

### 1.1 Commit Chain & Changed Interfaces (`88a46bb..c3f1aa3`)

Code diff 统计：`git diff --shortstat 88a46bb..c3f1aa3` = **`16 files changed, 3461 insertions(+), 11 deletions(-)`**（外加本审阅回执 `docs/P3_review.md`）：

1. **`406d611` (`feat(p3)`)**：`add runtime contracts, streaming tokenizer, S0 engine, and OpenAI HTTP/SSE serving`
   - `ail/contracts/errors.py`：新增 `RequestRejectedError`、`QueueFullError`、`RequestCancelledError`（均继承 `AILError`）。
   - `ail/contracts/runtime.py`、`ail/contracts/__init__.py`：新增 `RequestStatus`、`FinishReason`、`ChatMessage`、`SamplingParams`、`GenerationRequest`、`TokenEvent`、`RequestResult`、`RunnerHealthSnapshot`、`IncrementalDecoder`、`TextModelRunner`（全部纯类型、零后端/HTTP/torch 依赖）。
   - `ail/models/qwen3_8_gdn/tokenizer.py`：新增多轮对话模板 `format_chat_messages()` 与防多字节 UTF-8 拆分乱码的 `IncrementalTokenDecoder`。
   - `ail/backends/pypto/serving_adapter.py`：新增 `PyPTOQwen38ServingAdapter`，直接按 `PyPTOQwen38Runner.DEFAULT_PRODUCTION_RUNTIME`（`percounter`）构建 `BackendTarget`，实现 `TextModelRunner` 接口、`from_weights_dir()`、`health_snapshot()` 与 `close()`。
   - `ail/runtime/__init__.py`、`ail/runtime/sampling.py`、`ail/runtime/engine.py`：实现 `sample_next_token`（greedy / seeded `top_k` / `top_p` + 非有限值检查）、`RuntimeMetricsSnapshot`、`RequestStream`、`_StopSequenceBuffer` 与 `S0RequestEngine`。
   - `ail/serving/__init__.py`、`ail/serving/openai_protocol.py`、`ail/serving/server.py`、`ail/serving/app.py`：纯标准库 `ThreadingHTTPServer` 实现 `/healthz`、`/metrics`（Prometheus text & JSON）、`/v1/models`、`/v1/chat/completions`、`/v1/completions`、`text/event-stream`（`[DONE]` 与客户端断连自动取消）及 `create_qwen38_serving_server`。
   - `Makefile`：将 `tests/serving` 纳入 `test-cpu` 目标。
2. **`a6602e3` (`test(p3)`)**：`add CPU and Ascend950 Card 2 serving verification suites`
   - 新增 `tests/serving/test_p3_serving_cpu.py` 与 `tests/serving/test_p3_serving_real_a5.py`；同步更新 `tests/unit/test_contracts.py`（纳入 `ail/contracts/runtime.py` AST 扫描，并在 `test_t0_boundary_no_tla_or_future_shells` 中开放已启动的 `ail/runtime` 与 `ail/serving` 目录，同时继续禁止 `ail/backends/tla`、`ail/collaboration`、`ail/compiler`）。
3. **`297a84c` (`fix(p3)`)**：`fix LiveHbmInfo telemetry, HTTP 405 dispatch, engine poison health, and EOS flush`（核销 Round 1 审阅全部 3 项 Important 与 3 项 Minor 发现）。
4. **`da5ef78` (`test(p3)`)**：`enforce live HBM check and add P3 review regression tests`。
5. **`c3f1aa3` (`test(p3)`)**：`use directional HBM leak assertions and log per-request Card 2 telemetry`。

### 1.2 Scope Deviations & Environment Constraints

- 离线 `.ail_venv` 未包含 `fastapi`、`uvicorn`、`httpx`、`pydantic` 或 `openai` 包，P3 严格使用 Python 3.12 标准库实现 HTTP/SSE 服务端（零新增外部 pip 依赖），并在边界与卫生检查中保持新 P3 源码零 `Any`、零 `cast`、零 `# type: ignore`、零个人主目录绝对路径。
- 本轮未在外部 `AgentGates`（`ail-npu`）中新增独立 `ail-npu-serving` 门禁条目，真机 P3 服务测试在工作树内通过 `AgentGates` `open_device_window("2", exclusive=True)` 独占窗口与 CANN 9.3.0 反遮蔽环境直跑验证。

---

## 2. Design and invariants / 设计与不变量

### 2.1 Execution Path / 端到端真实执行路径

```text
HTTP/SSE Client (GET /healthz, /metrics, /v1/models | POST /v1/chat/completions, /v1/completions)
  -> _AILRequestHandler (ail/serving/server.py, ThreadingHTTPServer + Allow/405/503/429/400)
  -> parse_completion_request / format_sse_chunk (ail/serving/openai_protocol.py)
  -> S0RequestEngine.submit() -> FIFO bounded queue -> single thread `ail-s0-worker` (ail/runtime/engine.py)
  -> PyPTOQwen38ServingAdapter (ail/backends/pypto/serving_adapter.py, BackendTarget runtime_kind="percounter")
  -> PyPTOQwen38Runner (`percounter` + `use_layer_composite=True`, 9/64 CIDs)
  -> PyPTODecoderLayerRunner.forward_layers_resident -> PyPTOCompositeLayerExecutor + TokenIO
  -> PyPTOBackend -> Simpler ChipWorker (CANN 9.3.0) -> Ascend950PR Physical Card 2 (npu:2)
```

### 2.2 Dependency Direction & Component Ownership / 依赖方向与消费关系

| 层级 | 新增/变更模块 | 仅允许依赖 | 当前直接消费者 |
|---|---|---|---|
| Contracts | `ail/contracts/errors.py`, `ail/contracts/runtime.py`, `ail/contracts/__init__.py` | Python 标准库、`ail/contracts/backend.py` (`HostArray`) | `ail.runtime`、`ail.serving`、`ail.backends.pypto.serving_adapter` |
| Models | `ail/models/qwen3_8_gdn/tokenizer.py` | Python 标准库 | `ail.backends.pypto.serving_adapter` |
| Backends | `ail/backends/pypto/serving_adapter.py` | `ail.contracts`、`ail.models`、`ail.backends.pypto`、`torch` | `ail.serving.app`（`create_qwen38_serving_server`） |
| Runtime | `ail/runtime/{sampling,engine}.py` | `ail.contracts`、`torch`、标准库（零 `ail.backends`/`ail.serving`/`http` 导入） | `ail.serving.server`、`ail.serving.app` |
| Serving | `ail/serving/{openai_protocol,server,app}.py` | `ail.contracts`、`ail.runtime`、`http`（仅 `app.py` 组合 `serving_adapter`） | `tests/serving/test_p3_serving_{cpu,real_a5}.py` |

### 2.3 State Lifecycle, Synchronization & Compile vs Runtime Boundary / 状态与同步不变量

- **CANN 线程亲和与单线程模型执行**: `S0RequestEngine` 通过 `runner_factory` 在唯一工作线程 `ail-s0-worker` 上创建并独占执行 `PyPTOQwen38ServingAdapter`（`prepare`、`load_weights`、`prefill`、`decode_step`、`reset`、`close`），HTTP 请求处理线程仅通过线程安全队列、`threading.Condition` 与 `RequestStream` 交互，避免跨线程调用 CANN/ACL 上下文。
- **原子复位与结束通知顺序**: `_execute_request()` 在正常完成（`STOP`/`LENGTH`）、合作取消（`CANCELLED`）及非中毒异常退出前，均先调用 `_reset_once()`（执行 `runner.reset()`，若失败则置 `_poisoned=True`）并在 `_cond` 锁内清空 `self._active_stream = None`，再调用 `stream._finish(res, ev)` 唤醒调用方；从而保证客户端收到 HTTP 200 / `[DONE]` 后紧接查询 `/metrics` 或发起下一个请求时，`active_requests == 0` 且设备状态已完全清零。
- **置毒与启动异常隔离**: 若发生 `DevicePoisonedError`、包含 `poisoned` 的 `BackendError`、`runner.reset()` 失败或 `runner_factory()` 启动异常，`S0RequestEngine.metrics_snapshot()` 直接在锁内合并 `_poisoned` / `_closed` / `_startup_error` 与 `runner.health_snapshot()`（不阻塞于 `wait_ready()`），`/healthz`、`/v1/models` 与 `POST` 路由统一返回 HTTP `503` OpenAI JSON 错误体并排空队列，防止空响应断连或状态矛盾。
- **编译期 Task Scope vs 运行期 Task DAG**: P3 调度层（`S0RequestEngine`）仅按请求生命周期与 `TextModelRunner` 契约串行管理 `prefill` / `decode_step` / `reset`，完全不构造也不改动 PyPTO 编译期 Task Scope 与 Simpler 运行期 Task DAG（后者继续完全由 `PyPTOBackend` + `PyPTOCompositeLayerExecutor` 在 `percounter` 下管理 `9` 个预注册 Callable）。

### 2.4 Independent Review Findings & Closure / 独立冷启动审阅闭环记录

> Round 1 冷启动独立审阅（`Gemini 4 Hydrogen High`）基于 `a6602e3` 提出 **0 Critical、3 Important、3 Minor**（裁决 `CHANGES_REQUIRED`）；在提交 `297a84c`、`da5ef78`、`c3f1aa3` 后完成全量 CPU 复测与 Card 2 真机复测，Round 2 冷启动独立审阅全部核销并裁决 **`VERDICT: APPROVE`**（**0 Critical、0 Important、0 Minor**）。

| 编号 | 级别 | 问题描述 | 修复摘要（`297a84c` / `da5ef78` / `c3f1aa3`） | Round 2 核验 |
|---|---|---|---|---|
| **R1-Important-1** | Important | `serving_adapter.py` 读取不存在的 `hbm.hbm_used_bytes`/`hbm_total_bytes` 导致被 `except` 吞错返回 `None`，且 `test_p3_serving_real_a5.py` 以 `if isinstance(..., int)` 静默跳过 HBM 泄漏校验 | 修正为读取 `LiveHbmInfo.used_bytes` / `total_bytes`；CPU 单测注入真实 `LiveHbmInfo` 回归；Card 2 测试强制校验 `base_hbm > 0`、逐请求轨迹 `hbm_samples` 及全程与后半程方向性 `<= 64 MiB` 泄漏阈值 | `CLOSED` |
| **R1-Important-2** | Important | `_AILRequestHandler` 对错误方法返回 `404` 或标准库 HTML `501`，缺失 `405 Method Not Allowed` + `Allow` 头 | 定义 `_ROUTE_METHODS` 统一路由表，覆写 `do_PUT`/`DELETE`/`PATCH`/`HEAD`/`OPTIONS`，对已注册路由的非法方法返回 `405` + `Allow` + OpenAI JSON（`HEAD` 跳过 body），未知路由返回 `404` JSON | `CLOSED` |
| **R1-Important-3** | Important | `S0RequestEngine.metrics_snapshot()` 未合并引擎 `_poisoned`/`_startup_error` 且 `wait_ready()` 抛错，导致 `/healthz`/`/v1/models`/`POST` 在异常时状态矛盾或断连 | `metrics_snapshot()` 锁内安全合并引擎 `_poisoned`/`_closed`/`_startup_error`；`server.py` 对 `/v1/models` 与 `POST` 入口显式捕获并统一输出 `503` OpenAI JSON | `CLOSED` |
| **R1-Minor-1** | Minor | `is_eos` 分支将 `decoder.flush()` 直接拼于 `stop_buf.flush()` 之前且绕过 `stop` 匹配 | 与 `hit_length` 对齐，先将 `decoder.flush()` 推入 `stop_buf.push()`，未命中 `stop` 再执行 `stop_buf.flush()`，并补单测覆盖 | `CLOSED` |
| **R1-Minor-2** | Minor | `/metrics` 参数使用 `"format=json" in query` 宽泛匹配，且 SSE 循环尾部存在不可达死代码 | 改用 `parse_qs(parsed.query).get("format") == ["json"]` 精确匹配，删除 SSE 尾部不可达分支 | `CLOSED` |
| **R1-Minor-3** | Minor | `PyPTOQwen38ServingAdapter.eos_token_ids` 硬编码未透传加载后 tokenizer 配置 | 改为 `return tuple(self._tokenizer.eos_token_ids)` 并以自定义 `eos_token_ids` 单测验证 | `CLOSED` |

---

## 3. Reproduction and evidence / 复现与证据

- **软件栈与运行环境**（与 `upstream.lock` 一致）：Python `3.12.3`（`.ail_venv`）、`torch 2.10.0+cpu`、CANN `9.3.0`（`V100R001C13B066`，反遮蔽 `PYTHONPATH` 确保 `PTOAS v0.79`）、`hw-native-sys/pypto@79e2fb55`、`simpler@dcb6a367`、`pto-isa@45435c06`、`pypto-lib@c8a48d12`、`OMP_NUM_THREADS=8`、`MALLOC_ARENA_MAX=2`。
- **真机环境**：`Ascend950PR` Physical Card `2`（`soc=Ascend950PR_9579`, `ASCEND_RT_VISIBLE_DEVICES=2`, `AIL_LOGICAL_DEVICE_ID=0`, `AIL_NPU_DEVICE_ID=2`），通过外部 `AgentGates` `open_device_window("2", exclusive=True, wait_seconds=60.0)` 独占执行。

| Case ID | Class | Target | Revision | Command / Raw Evidence | Outcome | Numeric Result / Reason |
|---|---|---|---|---|---|---|
| `CPU-FULL` | required | Host CPU | `da5ef78` / `c3f1aa3` | `make test-cpu AIL_PYTHON=$AIL_VENV/bin/python`（Round 2 独立复测） | **`PASS`** | **`240 passed, 127 deselected in 93.27s`**（`failed=0`, `skipped=0`；含 `tests/unit/test_contracts.py` `14/14`） |
| `P3-CPU-SERVING` | required | Host CPU | `c3f1aa3` | 含于上述 `make test-cpu`（`tests/serving/test_p3_serving_cpu.py`） | **`PASS`** | **`6 passed`**（AST/DAG/零 `Any`/`cast`/零个人主目录路径边界、UTF-8 增量解码、采样、`S0RequestEngine` 取消/隔离/置毒、HTTP/SSE `405`/`503` 与 200 次压测） |
| `P3-NPU-SERVING-CARD2` | required | PR `npu:2` | `c3f1aa3` | `pytest tests/serving/test_p3_serving_real_a5.py -v -s --color=no` -> `$AIL_EVIDENCE/p3/p3_serving_real_a5_r3.log` | **`PASS`** | **`1 passed in 280.64s (0:04:40)`**；真实 `percounter + layer_composite`，`cids=9` 退出全释放；非流式 `"391"` 与 SSE 100% 一致；中文 UTF-8 SSE 无 `\ufffd`；Socket 断连取消后重跑英文结果 100% 一致；12 轮混合请求 `failed=0`、`vm_hwm_mb=3279.4`（`< 12288`）、`base_hbm_mb=58990.0` -> `samples=[58990.0, 58990.0, 58989.0, 58989.0, 58988.0, 58996.0, 58994.0, 58994.0, 58958.0, 58957.0, 58958.0, 58957.0]` -> `end_hbm_mb=58957.0`（`-33.0 MiB` 零泄漏） |
| `INDEP-REVIEW-R1` | required | Repo + Evidence | `a6602e3` | 冷启动 `agy gemini-4-hydrogen-high --mode=plan` -> `$AIL_EVIDENCE/p3/independent_review/review_report_r1.md` | `CHANGES_REQUIRED` | 初轮 CPU 复测 `239/239 PASS`，检出 3 Important + 3 Minor（已全部修复闭环） |
| `INDEP-REVIEW-R2` | required | Repo + Evidence | `c3f1aa3` | 冷启动 `agy gemini-4-hydrogen-high --mode=plan` -> `$AIL_EVIDENCE/p3/independent_review/review_report_r2.md` | **`APPROVE`** | 独立复测 `make test-cpu` **`240 passed, 127 deselected in 93.27s`**，确认 Round 1 6 项问题 `CLOSED`，**`0 Critical / 0 Important / 0 Minor`** |
| `OPENAI-PY-SDK` | probe | Host CPU | `c3f1aa3` | `$AIL_VENV/bin/python -c "import openai"` | **`NOT_RUN`** | 离线 `.ail_venv` 未安装官方 `openai` Python SDK（`ModuleNotFoundError`）；以 HTTP/SSE 线协议实测替代 |
| `P0-DT` | probe | Ascend950DT | — | 主机探测（`upstream.lock`） | **`NOT_RUN`** | 主机 `dt_count=0`，非 P3 阻塞项 |

---

## 4. Conclusion and human decision / 结论与人工决策

- **Foundation status**: **`ACCEPTED`（`2026-12-08T17:31:21+08:00` 人工签批通过，已本地 `ff-only` 合入 `AIL main`）**
  - P3 S0 单请求生命周期引擎、OpenAI HTTP/SSE 服务端、流式多字节 UTF-8 解码、断连自动取消与原子状态复位、实时 HBM/CID 监控与置毒隔离均已实现并完成 CPU 全套（`240/240`）与独占 Ascend950 PR Card 2 真实 `Qwen/Qwen3.8-27B` BF16 端到端长跑零泄漏（`base=58990.0 MiB -> end=58957.0 MiB`、`cids=9`、`vm_hwm=3279.4 MiB`）验证。
- **Probe / Non-blocking disclosures**:
  - `OPENAI-PY-SDK`: `NOT_RUN`（离线 `.ail_venv` 无 `openai` 包；HTTP/SSE 响应结构、流式 `data: ...\n\n` 与 `data: [DONE]\n\n` 及 `400`/`404`/`405`/`429`/`503` 错误信封已按 OpenAI 规范通过标准库 `http.client` / `socket` 全量验证）。
  - 外部 `AgentGates`（`ail-npu`）暂未新增独立 `ail-npu-serving` 门禁条目；`Ascend950DT`（`P0-DT`）保持 `NOT_RUN`。
  - 真机日志末尾可见一条 Simpler C++ 宿主环形日志队列溢出诊断（`[HOSTLOG_DROPS] ... queue_full=103748`），出现于 pytest `PASSED` 之后，属既定运行时诊断噪音而非测试或执行异常。
- **Independent Reviewer**:
  - Identity: **Cold-Start Independent Reviewer (Round 2) / `Gemini 4 Hydrogen (High)`**（经由 `agy --model=gemini-4-hydrogen-high --mode=plan` 独立冷启动审计）。
  - Reviewed Revision: `c3f1aa3f804dcaf580f65abc2fb7de12763fd41c`（完整覆盖 `88a46bb..c3f1aa3`）。
  - Rerun & Verdict: 独立复测 `make test-cpu` **`240 passed, 127 deselected, 0 failed, 0 skipped in 93.27s`**，并核验 `p3_serving_real_a5_r3.log` 真机证据，裁决 **`VERDICT: APPROVE`**（`$AIL_EVIDENCE/p3/independent_review/review_report_r2.md`）。
- **Recommended next scope / 建议下一步决策**：
  1. **批准 P3 签批与主线合入**：若接受离线 `.ail_venv` 暂未运行 `openai` SDK 包之披露（或授权在测试客户机以 `openai.OpenAI(base_url=...)` 补充一次黑盒验证），可签发 `ACCEPTED` 并授权将 `feat/p3-serving` `ff-only` 合入 `main`（按需推送 `origin/main` 与清理 `p3-serving` Worktree）。
  2. **可选收口增强**：如需纳入日常回归池，可在 `AgentGates` 新增 `ail-npu-serving` 门禁调用 `tests/serving/test_p3_serving_real_a5.py`。
  3. **后续里程碑（P4）**：在 P3 验收完成后按 `docs/architecture.md` §8 规划并启动 **P4（Hybrid Cache、Continuous Batching、Chunked Prefill）**。
- **Human acceptance**: `ACCEPTED` (`2026-12-08T17:31:21+08:00`，验收基线：`feat/p3-serving @ c3f1aa3f804dcaf580f65abc2fb7de12763fd41c`)
