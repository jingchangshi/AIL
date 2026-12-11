# Milestone review receipt / 四联审阅回执 — AIL v0.4 P6（协同推理算法框架、控制loop与质量-成本 Pareto 实验）

> **Status note（审阅状态）**: **P6 已获项目负责人正式 `ACCEPTED`（`2026-12-11T15:53:34+08:00`），并已本地 `ff-only` 合入 `AIL main` 及推送 `origin/main`；Human acceptance: `ACCEPTED` (`2026-12-11T15:53:34+08:00`)**
> - **Code HEAD（全部 `ail/`、`experiments/`、`tests/` 与 `Makefile` 最终验证提交）**: `f75ab623bb25f3e643cdcad366367f8d9c75aab1`（分支 `feat/p6-collab`，基于 `main @ 95533cd3c0ab477807879693e4d1e04e7ad7f97c`）
> - **Branch & Worktree**: `feat/p6-collab` 已本地 `ff-only` 合入 `AIL main` 并推送 `origin/main`（临时 `$AIL_WORKTREES/p6-collab` 与 `feat/p6-collab` 已清理）
> - **硬件与范围边界**：Host CPU（`263/263`）、`AgentGates ail-npu-cpu`（`249/249 PASS`）、`cpu-sim` 互补/对抗双重机制与 `Ascend950PR` Physical Card `2`（`npu:2`）真实 `Qwen/Qwen3.8-27B` BF16 `npu-real-single-model-dual-profile`（`percounter`，`11/64` CIDs）均在精确 `Code HEAD @ f75ab62` 上实测验证；Card 2 实测期间检测并如实记录了外部多容器共享卡争用（`external_contention_detected = true`），且 `Ascend950DT`（`P0-DT`）与物理双模型/第二模型协同（属 P7）均严格标注为 **`NOT_RUN`**。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: AIL v0.4 `P6`（依据 `docs/architecture.md` §7 与 §8 P6 里程碑）— 实现独立于特定推理后端的协同推理契约、会话前缀同步与回滚控制、任务级验证与路由控制器、Bootstrap 质量-成本 Pareto Frontier 评估器及 6 臂对照实验基准：
  1. **Contract Layer（`ail/contracts/collaboration.py`）**：定义 `CollabBudget`、`ModelRoleSpec`、`SyncResult`、`StepGenerationResult`、`CollabStepRecord`、`TaskState`、`CollabTaskResult`、`ParetoPoint`、`ParetoReport`、`CollabSessionProtocol` 与 `CollabVerifierProtocol`（仅依赖标准库与 `ail.contracts.runtime`，不反向依赖实现层）。
  2. **Collaboration Core（`ail/collaboration/`）**：
     - `EngineModelSession`（`session.py`）：维护文本/Token 游标、最长公共前缀匹配 `_longest_common_prefix` 回滚重算与增量 `sync_prefix`，通过 `ServingEngineProtocol`（兼容 P3/P4 Serving 引擎及 `cpu-sim` 会话）记录每次 `sync_tokens` 与真实设备执行耗时。
     - `ExactNumericVerifier` / `StructuredChoiceVerifier` / `CallableTaskVerifier`（`verifier.py`）：提供规则抽取（`extract_final_answer`）、置信度估计（`estimate_answer_confidence`）与多数投票（`majority_vote_answers`）。
     - `TaskController`（`controller.py`）：按 `ControllerConfig` 统一调度 6 条策略臂——`single_a`、`single_b`、`multi_a`、`multi_b`、`independent_fusion` 与 `dynamic_collab`（Early Exit + Step-Level Escalation），严格强制 `max_steps`、`max_total_tokens`、`max_sync_tokens` 与 `max_wall_seconds` 上限不超支。
     - `evaluate_pareto_frontier`（`pareto.py`）：计算任务成功率、2000 次固定种子 Bootstrap 95% 置信区间（`success_rate_ci_low` / `success_rate_ci_high`）、成功单位成本（`cost_per_success_device_s` / `cost_per_success_tokens`）及非支配前沿；当无基线或策略与基线精确 `(rate, cost)` 打平（`|br-rate|<=1e-12` 且 `|bc-cost|<=1e-12`）时严格维持 `defer_token_level_fusion`，避免假阳性推荐。
  3. **Benchmarks & Tests（`experiments/collaboration/` & `tests/`）**：
     - `build_p6_benchmark_tasks`（`tasks.py`）：确定性 12 题评测集（算术、逻辑、符号边界与多步推理；含真值修正后的 `p6_hard_08` = `11`）。
     - `p6_benchmark.py`：提供 `cpu-sim`（`complementary_regime` + `adversarial_deferral_regime`）与 `npu-real-single-model-dual-profile`（Stratified 6 题 `p6_math_01` / `p6_hard_07` / `p6_math_02` / `p6_hard_08` / `p6_math_03` / `p6_hard_09` + 精确 AIL HBM/CID 遥测）6 臂对照实验入口。
- **Dependency & Hygiene Gate**：`ail/` 与 `experiments/` 对外部 `AgentGates` 保持零依赖；全部 P6 源码经 AST 与文本扫描门禁校验，**零 `typing.Any`、零 `typing.cast`、零 `# type: ignore`、零个人绝对路径**。

### 1.1 Commit Chain & Changed Files (`95533cd..f75ab62`)

Code diff 统计：`git diff --shortstat 95533cd3c0ab477807879693e4d1e04e7ad7f97c..f75ab623bb25f3e643cdcad366367f8d9c75aab1` = **`14 files changed, 2524 insertions(+), 2 deletions(-)`**（外加本审阅回执与 `docs/architecture.md` 文档提交）：

| Commit | Scope | 摘要 |
|---|---|---|
| `27b8fbf` | `feat(p6)` | `ail/contracts/{__init__,collaboration}.py`、`ail/collaboration/{__init__,session,verifier,controller,pareto}.py` |
| `55f50a1` | `feat(p6)` | `experiments/collaboration/{__init__,tasks,p6_benchmark}.py` |
| `705a35a` | `test(p6)` | `Makefile`、`tests/unit/test_contracts.py`、`tests/p6/{test_p6_collaboration_cpu,test_p6_collaboration_real_a5}.py` |
| `67d9b32` | `fix(p6)` | 对齐 `S0RequestEngine` `wait_ready` 超时至 `600s`（兼容 64 层首编/预热窗口） |
| `8a63d2d` | `fix(p6)` | 收紧 Profile B 推理预算并接入 AIL 自有 HBM/CID 遥测（`buffer_bytes_by_role` + `worker_occupied_cids`） |
| `d7fb0de` | `fix(p6)` | Round 1 审阅问题闭环：`p6_hard_08` 真值修复为 `11`、预算防越界、`evaluate_pareto_frontier` 精确打平门控、`fusion_selected_best` 与表层置信度路由 |
| `f75ab62` | `test(p6)` | 新增 Round 1 回归单测（12 题算术真值校验、四大预算硬截断、Pareto 精确打平与表层置信度 Early Exit） |

### 1.2 Scope Deviations & Deferred Items

- **P6 范围内的双模型形态**：依据 `docs/architecture.md` §7/§8，物理第二模型选型（如 V4.1/GLM-5.3 等）与双设备调度属于 **P7**；本阶段真机实验使用单一授权设备（Ascend950PR Card 2）加载真实 `Qwen/Qwen3.8-27B` BF16 权重并通过双 Profile（`Profile A` 短截断浅层快答 vs `Profile B` 结构化深推理预算）在真实 AIL Engine 上验证 `TaskController` 六臂调度、前缀回滚同步、拒绝 Token 开销与 Pareto Frontier，严格不夸大为多卡异构模型实测。
- **Card 2 外部争用说明**：真机复测在 `AgentGates` `device_runtime.open_device_window("2", exclusive=True)` 窗口内运行，但同卡宿主机其他容器预先占用约 `6691 MiB` 共享 HBM（超出 `6500 MiB` 争用阈值，`external_contention_detected = true`），真实耗时数据按事实披露，不将其当作无争用绝对加速证明。

---

## 2. Design and invariants / 设计与不变量

### 2.1 Execution Paths / 实际执行路径

```text
experiments/collaboration/p6_benchmark.py (cpu-sim 或 npu-real-single-model-dual-profile)
  -> TaskController.run_suite() / run_task(policy in {single_a, single_b, multi_a, multi_b, independent_fusion, dynamic_collab})
       |- EngineModelSession.sync_prefix() -> _longest_common_prefix() 检验回滚并提交增量 delta
       |- EngineModelSession.generate_step() -> ServingEngineProtocol.submit() + wait_ready() (超时 600s)
       |     `- [NPU Real] S0RequestEngine -> PyPTOQwen38ServingAdapter -> PyPTOQwen38Runner (percounter, 11/64 CIDs)
       |- Verifier.verify() (ExactNumericVerifier / StructuredChoiceVerifier / CallableTaskVerifier)
       `- TaskState / CollabBudget 严格前置拦截 -> CollabTaskResult
  -> evaluate_pareto_frontier(results, metric in {"device_seconds", "total_tokens"})
       -> ParetoReport (95% bootstrap CI, dominated flags, token_fusion_decision)
```

### 2.2 Dependency Direction & Consumer Ownership / 依赖方向与消费关系

| 层级 | 新增/变更模块 | 仅允许依赖 | 当前直接消费者 |
|---|---|---|---|
| Contract Layer | `ail/contracts/collaboration.py` | 标准库、`ail.contracts.runtime` | `ail/collaboration/*`、`experiments/collaboration/*`、`tests/unit/test_contracts.py`、`tests/p6/*` |
| Collaboration Core | `ail/collaboration/{session,verifier,controller,pareto}.py` | 标准库、`ail.contracts.{runtime,collaboration}` | `experiments/collaboration/p6_benchmark.py`、`tests/p6/{test_p6_collaboration_cpu,test_p6_collaboration_real_a5}.py` |
| Experiments & Benchmarks | `experiments/collaboration/{tasks,p6_benchmark}.py` | 标准库、`ail.contracts.*`、`ail.collaboration.*`（NPU 模式按需延迟加载 `ail.runtime` / `ail.backends.pypto`） | `tests/p6/{test_p6_collaboration_cpu,test_p6_collaboration_real_a5}.py` |

### 2.3 State Lifecycle, Budget & Pareto Invariants / 状态与不变量

- **严格预算前置拦截（Zero Overshoot）**：`_append_record` 阻止超出 `max_steps`；`_generate_candidate` 在发起 `sync_prefix` / `generate_step` 前先校检剩余 `max_steps >= 2`、`max_tok > 0` 与 `total_sync_tokens + pre_sync.sync_tokens <= max_sync_tokens`（超限时执行 `session.reset()` 并返回 `None`）；`_run_independent_fusion` 与 `_run_dynamic_collab` 在 reconcile / escalate 前同样前置检查剩余步数与同步 Token 预算；墙钟耗尽按 `max_wall_seconds` 截断。
- **前缀同步与安全回滚**：`EngineModelSession` 按公共前缀对比 `committed_tokens` 与新文本编码结果，若上下文分叉则触发回滚重算并把已废弃 Token 计入 `rejected_tokens` 与 `sync_tokens`，保证逻辑分支与底层状态版本单调一致。
- **Pareto 非支配与打平门控**：`evaluate_pareto_frontier` 计算非支配集合并校验协同策略是否真正优于最优单采样/多采样基线；缺失基线或与基线 `(success_rate, mean_cost)` 完全打平（`<= 1e-12`）时强制裁决 `defer_token_level_fusion`，杜绝仅靠并列第一误触发 Token-level Fusion 研究结论。
- **设备资源与 CID 零泄漏（Card 2 实测）**：实验全程 `worker_occupied_cids` 恒定 `11/64`（`cids_before = 11`, `cids_after = 11`），AIL 自有设备分配字节数 `ail_owned_bytes_before = 53996434952`、`ail_owned_bytes_after = 53996434952`（`ail_owned_bytes_delta = 0`）。

### 2.4 Independent Review Findings & Closure / 独立冷启动审阅闭环（Round 1 -> Round 2）

> 冷启动独立审阅（**`Gemini 4 Hydrogen High` / 只读 `--mode plan`**）历经两轮独立审计：
> - **Round 1（`$AIL_EVIDENCE/p6/independent_review/review_report_r1.md`）**：指出 1 Critical、2 Important、2 仓库内 Minor（另附 1 外部 AgentGates 范围说明），裁决 `CHANGES_REQUIRED`。
> - **Round 2（`$AIL_EVIDENCE/p6/independent_review/review_report_r2.md`，`Code HEAD = f75ab623bb25f3e643cdcad366367f8d9c75aab1`）**：逐项复核 Diff 与 `test-cpu` 现场重跑（`263 passed`），确认全部 5 项仓库内问题 **`CLOSED`**、**`0 Critical / 0 Important / 0 Open Minor`**，正式裁决 **`VERDICT: APPROVE`**。

| 编号与级别 | R1 问题摘要 | 修复方案与回归位置 | R2 状态 |
|---|---|---|---|
| **R1-Critical-1** | `experiments/collaboration/tasks.py` 中 `p6_hard_08`（`(17*23+45*19)%13=1246%13=11`）误设为 `"2"` / `ExactNumericVerifier(2)` | 提交 `d7fb0de` 修正为 `"11"` 与 `ExactNumericVerifier(11)`，并在 `tests/p6/test_p6_collaboration_cpu.py` 对全部 12 题补充独立算术核验（显式拒绝 `"2"`） | **`CLOSED`** |
| **R1-Important-1** | `controller.py` 中 `max_steps`、`max_sync_tokens` 与 `max_wall_seconds` 存在先写后检导致预算微幅越界风险 | 提交 `d7fb0de` 将 `_append_record` / `_generate_candidate` / reconcile / escalate 全改为执行前硬拦截与安全 `reset()`，补全 4 项预算边界单测 | **`CLOSED`** |
| **R1-Important-2** | `pareto.py` 中 `not dominated_by_baseline` 将与基线精确打平或空基线场景误判为 `recommend_further_study`，且对抗用例此前依赖非默认参数 | 提交 `d7fb0de` 增加 `if baseline_stats:` 与 `tied_with_baseline`（`<=1e-12`）门控，移除对抗基准 `early_exit_threshold=1.0` 特调并在默认 `ControllerConfig()` 下稳健触发 `defer_token_level_fusion` | **`CLOSED`** |
| **R1-Minor-1** | `fusion_reconcile_on_disagree=False` 时 `independent_fusion` `stop_reason` 标注不够精确 | 提交 `d7fb0de` 显式追踪 `reconciled: bool`，输出 `stop_reason="fusion_selected_best"` 并补回归测试 | **`CLOSED`** |
| **R1-Minor-2** | `require_verifier_for_early_exit=False` 时 `dynamic_collab` 仍受内置 Verifier 0.45 置信度上限约束 | 提交 `d7fb0de` 改为按表层 `estimate_answer_confidence()` 置信度路由并使用 `ExactNumericVerifier(42)` 回归覆盖 | **`CLOSED`** |
| **R1-Minor-3 (外部)** | 外部 `AgentGates/ail_host_gate.py` `ail-npu-cpu` 扫描列表尚未显式纳入 `tests/p5`、`tests/p6` | 本仓库 `Makefile test-cpu` 已完整纳入并重跑通过（`263/263`）；外部 AgentGates 门禁扩展不属本仓代码变更阻塞项 | 外部范围（非阻塞） |

---

## 3. Reproduction and evidence / 复现与证据

- **软件栈与运行环境**（核自 `upstream.lock`）：Ubuntu `24.04.5 LTS`、Python `3.12.3`（`$AIL_VENV`）、`torch 2.10.0+cpu`、CANN `9.3.0`（`V100R001C13B066`）、`PTOAS v0.79`、`hw-native-sys/pypto@79e2fb55`、`simpler@dcb6a367`、`pto-isa@45435c06`、`pypto-lib@c8a48d12`。

| Case ID | Class | Target | Revision | Command / Raw Evidence | Outcome | Numeric Result / Reason |
|---|---|---|---|---|---|---|
| `CPU-FULL` | required | Host CPU | `f75ab62` | `make test-cpu AIL_PYTHON=$AIL_VENV/bin/python` | **`PASS`** | **`263 passed, 136 deselected in 108.50s`**（含 `test_contracts.py` `14/14` 与 `test_p6_collaboration_cpu.py` `5/5`） |
| `CPU-INDEP-RERUN` | required | Host CPU | `f75ab62` | Round 2 冷启动审阅独立执行 `make test-cpu` | **`PASS`** | **`263 passed, 136 deselected in 106.07s`**（`test_p6_collaboration_cpu.py` `5/5`） |
| `AIL-NPU-CPU` | required | Host CPU Gate | `f75ab62` | `agent_gates.cli run --adapter ail-npu --source $AIL_WORKTREES/p6-collab --gate ail-npu-cpu` -> `$AIL_EVIDENCE/p6/ail_npu_cpu_final.json` | **`PASS`** | `runId=a58cdf2d680b7779e405b40c31503ddb`, `testsCollected=249, testsPassed=249, skipped=0, failed=0, historicalPassReuse=false` |
| `P6-CPU-SIM-SUITE` | required | Host CPU (`cpu-sim`) | `f75ab62` | `$AIL_VENV/bin/python -m experiments.collaboration.p6_benchmark --mode cpu-sim` -> `$AIL_EVIDENCE/p6/p6_cpu_sim_pareto.json` | **`PASS`** | 互补与对抗双机制各 12 题 × 6 臂（Bootstrap 2000, `seed=42`）完成并通过契约断言 |
| `P6-CARD2-NPU-REAL` | required | PR `npu:2` | `f75ab62` | `pytest tests/p6/test_p6_collaboration_real_a5.py -m npu` -> `$AIL_EVIDENCE/p6/p6_real_card2.log` + `p6_real_card2_pareto.json` | **`PASS`** | **`1 passed in 566.70s`**（Stratified 6 题 × 6 臂 `Qwen/Qwen3.8-27B` BF16 `percounter`，`11/64` CIDs，`ail_owned_bytes_delta=0`；触发 `external_contention_detected=true`） |
| `INDEP-REVIEW-R2` | required | Repo + Evidence | `f75ab62` | 冷启动 `agy --model gemini-4-hydrogen-high --mode plan` -> `$AIL_EVIDENCE/p6/independent_review/review_report_r2.md` | **`APPROVE`** | 全部 R1 缺陷 `CLOSED`；0 Critical / 0 Important / 0 Open Minor |
| `P0-DT` | probe | Ascend950DT | — | `upstream.lock` 硬件探测 | **`NOT_RUN`** | `dt_available=false`, `dt_device_count=0`，非阻塞 |
| `P7-SECOND-MODEL` | deferred | 双物理设备 + 第二模型 | — | `docs/architecture.md` §7/§8 P7 规划 | **`NOT_RUN`** | 异构物理第二模型（如 V4.1/GLM-5.3）及跨设备调度严格归属 P7 |

### 3.1 CPU Simulation (`cpu-sim`, 12 Tasks × 6 Arms, Seed=42, Bootstrap=2000)

#### (a) Complementary Regime (`dynamic_early_exit_count = 6`, `dynamic_escalated_count = 6`)

| 策略臂 (`policy`) | 成功率 (`num_passed/12`) | 95% Bootstrap CI | 平均设备耗时 `device_s` (`cost/succ`) | 平均总 Token (`tok/succ`) | 平均拒绝 `rej` / 同步 `sync` | `device_s` Pareto | `total_tokens` Pareto |
|---|---:|---|---:|---:|---:|:---:|:---:|
| `single_a` | `0.5000` (`6/12`) | `[0.2500, 0.7500]` | `0.3148` (`0.6296`) | `58.17` (`116.33`) | `0.00 / 26.25` | `True` | `True` |
| `multi_a` | `0.6667` (`8/12`) | `[0.4167, 0.9167]` | `0.6296` (`0.9444`) | `116.33` (`174.50`) | `24.00 / 52.50` | `True` | `True` |
| `single_b` | `1.0000` (`12/12`) | `[1.0000, 1.0000]` | `8.6766` (`8.6766`) | `130.17` (`130.17`) | `0.00 / 26.25` | `False` | `True` |
| `multi_b` | `1.0000` (`12/12`) | `[1.0000, 1.0000]` | `17.3532` (`17.3532`) | `260.33` (`260.33`) | `96.00 / 52.50` | `False` | `False` |
| `independent_fusion` | `1.0000` (`12/12`) | `[1.0000, 1.0000]` | `11.9094` (`11.9094`) | `254.42` (`254.42`) | `92.00 / 61.50` | `False` | `False` |
| **`dynamic_collab`** | **`1.0000` (`12/12`)** | **`[1.0000, 1.0000]`** | **`4.6862` (`4.6862`)** | `138.25` (`138.25`) | `12.00 / 51.00` | **`True`** | `False` |

- `pareto_device_seconds`: 最优前沿 `["dynamic_collab", "multi_a", "single_a"]` -> `token_fusion_decision = "recommend_further_study"`（`dynamic_collab` 在保持 `12/12` 满分准确率下将平均 `device_seconds` 从 `single_b` 的 `8.6766s` 降至 `4.6862s`，节省 **`46.0%`**）。
- `pareto_total_tokens`: 最优前沿 `["multi_a", "single_a", "single_b"]` -> `token_fusion_decision = "defer_token_level_fusion"`（按总 Token 量口径，`single_b` `130.17` 优于 `dynamic_collab` `138.25`）。

#### (b) Adversarial Deferral Regime（默认 `ControllerConfig()` 下）

- 当廉价 Profile A 已能覆盖全题（`12/12`, `0.3148s`, `58.17 tok`）时，`dynamic_collab` 全部提前退出并与 `single_a` 精确打平（`12/12`, `0.3148s`, `58.17 tok`）。
- 精确打平门控在 **`device_seconds`** 与 **`total_tokens`** 双口径下均干净触发 **`token_fusion_decision = "defer_token_level_fusion"`**（前沿 `["dynamic_collab", "single_a"]`）。

### 3.2 Real Ascend950PR Card 2 Benchmark (`npu-real-single-model-dual-profile`, Stratified 6 Tasks × 6 Arms)

- **运行配置**：`model_id = "Qwen/Qwen3.8-27B"` BF16（`runtime_name = "percounter"`，`worker_occupied_cids = 11`），分层 6 题（`p6_math_01`, `p6_hard_07`, `p6_math_02`, `p6_hard_08`, `p6_math_03`, `p6_hard_09`），`dynamic_early_exit_count = 3`，`dynamic_escalated_count = 3`。
- **设备遥测（真实记录，不修饰）**：`physical_device_id = 2`，`cids_before = 11`、`cids_after = 11`；`ail_owned_bytes_before = 53996434952`、`ail_owned_bytes_after = 53996434952`（**`ail_owned_bytes_delta = 0`**）；外部共享卡基线 HBM `pre_init_card_hbm_mb = 6691.0`（`> 6500.0`，**`external_contention_detected = true`**），`post_init_card_hbm_mb = 58020.0`、`end_card_hbm_mb = 60448.0`、`shared_card_hbm_delta_mb = 2428.0`。

| 策略臂 (`policy`) | 成功率 (`num_passed/6`) | 95% Bootstrap CI | 平均设备耗时 `device_s` (`cost/succ`) | 平均总 Token (`tok/succ`) | 平均拒绝 `rej` / 同步 `sync` | `device_s` Pareto | `total_tokens` Pareto |
|---|---:|---|---:|---:|---:|:---:|:---:|
| `single_a` | `0.5000` (`3/6`) | `[0.1667, 0.8333]` | `1.4843` (`2.9687`) | `87.00` (`174.00`) | `0.00 / 71.67` | `True` | `True` |
| `multi_a` | `0.5000` (`3/6`) | `[0.1667, 0.8333]` | `2.7236` (`5.4472`) | `174.00` (`348.00`) | `15.33 / 143.33` | `False` | `False` |
| `single_b` | `0.6667` (`4/6`) | `[0.3333, 1.0000]` | `5.9678` (`8.9517`) | `156.50` (`234.75`) | `0.00 / 79.67` | `False` | `True` |
| `multi_b` | `0.6667` (`4/6`) | `[0.3333, 1.0000]` | `11.2486` (`16.8729`) | `312.83` (`469.25`) | `76.67 / 159.33` | `False` | `False` |
| `independent_fusion` | `0.6667` (`4/6`) | `[0.3333, 1.0000]` | `8.7550` (`13.1324`) | `333.67` (`500.50`) | `102.00 / 171.50` | `False` | `False` |
| **`dynamic_collab`** | **`0.6667` (`4/6`)** | `[0.3333, 1.0000]` | `5.9632` (`8.9448`) | `221.33` (`332.00`) | `12.00 / 145.50` | **`True`** | `False` |

- **真机解读**：`dynamic_collab` 在半数题目 Early Exit 后实现与高预算基线相同的 `4/6` 成功率，`multi_b` / `independent_fusion` 的高 `rej`（`76.67` / `102.00`）显著劣于 `dynamic_collab`（`12.00`）。在外部容器共享争用下，`pareto_device_seconds` 仅领先 `single_b` `0.0046s`（`5.9632s` vs `5.9678s`），而 `pareto_total_tokens` 触发 `defer_token_level_fusion`（`single_b` `156.50` < `dynamic_collab` `221.33`），证明了多视角 Pareto 门控与争用透明披露的必要性。在 `p6_hard_08`（正确真值 `11`）上，6 臂分别输出 `19`/`13`/`17`，均被精准判为失败。

---

## 4. Conclusion and human decision / 结论与人工决策

- **Foundation status**：**`ACCEPTED`（`2026-12-11T15:53:34+08:00` 人工签批通过，已本地 `ff-only` 合入 `AIL main` 并推送 `origin/main`）**
  - P6 已交付 `ail/contracts/collaboration.py` 协同契约、`ail/collaboration/` 控制与 Pareto 框架及 `experiments/collaboration/` 基准实验，并通过 Host CPU（`263/263`）、`AgentGates ail-npu-cpu`（`249/249`）、`cpu-sim` 双机制、`Ascend950PR Card 2` 真机 6 臂实验（`1/1`）及 Round 2 冷启动独立审阅 **`VERDICT: APPROVE`**。
- **Non-blocking / Deferred Disclosures**：
  - `Ascend950DT`（`P0-DT`）保持 **`NOT_RUN`**（`dt_device_count = 0`）。
  - 物理异构第二模型及双卡 `ModelSession` 编排严格归属 **P7**，当前保留 **`NOT_RUN`**。
  - Card 2 存在外部容器共享争用（`external_contention_detected = true`），真机延迟数值仅作当前环境实测记录，不作为无争用独占加速定论。
- **Independent Reviewer**：
  - Identity：**Cold-Start Independent Reviewer (Round 2) / `Gemini 4 Hydrogen High`**（`agy --model gemini-4-hydrogen-high --mode plan`）。
  - Reviewed Revision：`f75ab623bb25f3e643cdcad366367f8d9c75aab1`（覆盖 `95533cd..f75ab62`，确认 R1 全部 5 项仓库内缺陷 `CLOSED`）。
  - Rerun & Verdict：独立重跑 `make test-cpu` **`263 passed, 136 deselected in 106.07s`**，核验全部 P6 JSON/日志证据，裁决 **`VERDICT: APPROVE`**（0 Critical / 0 Important / 0 Open Minor）。
- **Recommended next scope / 后续已授权推进方向（方案 A）**：
  1. 继续保持 **Defer Token-Level Logits Fusion**（依 P6 Pareto 门控实测结论）。
  2. 先推进 **P5 `use_llla_block_decode` 与 `use_batched_llla_decode` 默认生产路径升格专项 PR**（同步更新 9/10 CID 与 `67 -> 18` 发射回归断言，并可选补齐外部 `AgentGates ail-npu-cpu` 覆盖 `tests/p5` / `tests/p6`）。
  3. 随后启动 **P7（异构物理第二模型选型、`ModelSession` 双设备调度与任务级成本实测）**。
- **Human acceptance**: `ACCEPTED` (`2026-12-11T15:53:34+08:00`，验收基线：`feat/p6-collab @ f75ab623bb25f3e643cdcad366367f8d9c75aab1`)
