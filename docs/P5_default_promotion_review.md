# Milestone review receipt / 四联审阅回执 — AIL v0.4 P5 默认生产路径升格（LLLA + Batched Decode Default Promotion）与 AgentGates `ail-npu-cpu` 扩展

> **Status note（审阅状态）**: **`Foundation status: READY_FOR_REVIEW`** | **`Human acceptance: PENDING`**
> - **AIL Code HEAD（`ail/`、`experiments/`、`tests/` 最终验证提交）**: `58090d62763c58fadeb792b837b824235d9e01dd`（分支 `feat/p5-default-prod`，工作树 `$AIL_WORKTREES/p5-default-prod`，基于 `main @ f4a7aaa1e2082fe9afe2ffbc56d19a5e486b3fbb`，未合入 `main`、未推送远端）
> - **AgentGates Code HEAD**: `f02e94783c3381ed7ad311f0992dac22c5e38290`（分支 `feat/ail-npu-cpu-p5-p6`，工作树 `$AIL_WORKTREES/agentgates-p5-p6`，基于 `main @ 8d6e95d`，`manifest.json` SHA-256 `eb2b96849d528d15b657cc61e2a9f39a9e5c1ee0a247e8f353961250d3a6356c`，未合入 `main`、未推送远端）
> - **硬件与范围边界**：全部 CPU 与 `Ascend950PR` Physical Card `2`（`npu:2`）真机门禁均在精确最终代码提交上执行并通过；`Ascend950DT`（`P0-DT`，`dt_device_count = 0`）保持 **`NOT_RUN`**；P7（异构物理第二模型与双卡调度）尚未启动（**`NOT_RUN`**）。

---

## 1. Scope and diff / 范围与变更

- **Task Scope**：落实已批准**方案 A**第一阶段——将 P5 阶段已验收的 `use_llla_block_decode`（4 层 LLLA Decode + 融合 `final_norm + lm_head`）与 `use_batched_llla_decode`（`ContiguousSlotStatePool` 真批处理 18-launch Decode）正式升格为默认生产路径，同步更新既往默认 `9` CID / `67` 发射回归断言，闭合 P5 R1-Minor-1 资源关闭保护，并在外部 `AgentGates` 中将 `tests/p5` 与 `tests/p6` 纳入 `ail-npu-cpu` 门禁。

### 1.1 AIL Repository Changes (`f4a7aaa..58090d62`, `13 files, +200/-58`)

1. **`8a320ba` (`feat(p5)`)**: `promote LLLA block and batched decode to default production path`
   - `ail/backends/pypto/qwen3_8_runner.py`：将 `PyPTOQwen38Runner.__init__` 的 `use_llla_block_decode` 参数默认值调整为 `bool | None = None`，在 `percounter` + `use_layer_composite=True` + `partition_llla_blocks(config.layer_types)` 合法时自动解析为 `True`（对 `tensormap_and_ringbuffer` / `host_build_graph`、`use_layer_composite=False` 或非 LLLA 模型结构安全回退 `False`；显式 `True` 维持 fail-closed 校验；显式 `False` 禁用），新增只读属性 `use_llla_block_decode` 并在 `profile_summary()` 暴露 `"use_llla_block_decode"` 字段。
   - `ail/backends/pypto/serving_adapter.py`：`PyPTOQwen38ServingAdapter.from_weights_dir` 默认 `use_llla_block_decode: bool = True`。
   - `ail/backends/pypto/batched_adapter.py`：`PyPTOQwen38BatchedServingAdapter` 类属性 `_use_batched_llla_decode`、`__init__` 及 `from_weights_dir` 的 `use_llla_block_decode` / `use_batched_llla_decode` 均默认 `True`；并将 `return cls(...)` 移入 `try ... except Exception:` 块内，确保 `alloc_slot_state_pool()` 等 `__init__` 失败时自动执行 `backend.close()`（闭合 P5 R1-Minor-1）。
   - `ail/serving/app.py`：`create_qwen38_serving_server` 与 `create_qwen38_batched_serving_server` 默认均启用 LLLA / Batched LLLA Decode（`True`）；`_parse_args` 改用 `action=argparse.BooleanOptionalAction, default=True` 支持 `--no-use-llla-block-decode` 显式关闭。
2. **`58090d6` (`test(p5)`)**: `synchronize CID, launch-count, and default-flag regression tests`
   - 同步 CID（`9 -> 11` / `13`）与默认 Decode 发射次数（`67 -> 18`）断言：`tests/p2/test_p2_perf_r1_cpu.py`、`tests/p2/test_p2_perf_rework_state_entry.py`、`tests/p2/test_p2_perf_rework_bench_cli.py`、`tests/p2/test_qwen3_8_full_a5.py`、`tests/serving/test_p3_serving_real_a5.py`、`tests/serving/test_p4_batching_real_a5.py`、`experiments/p2_perf/bench_model_smoke.py`、`experiments/p2_perf/bench_paired.py` 与 `tests/p5/test_p5_batched_decode.py`（补全 CLI 默认 `True` / `--no-use-llla-block-decode`、Runner 自动判定及 `from_weights_dir` 异常关闭 `backend` 回归测试；不放宽任何数值、Parity、并发一致性、Cancel 或 HBM 容差）。

### 1.2 External AgentGates Changes (`8d6e95d..f02e9478`, `3 files, +18/-2`)

- `agent_gates/adapters/ail-npu/scripts/ail_host_gate.py`：`cpu_test_dirs` 新增 `"tests/p5"` 与 `"tests/p6"`。
- `agent_gates/adapters/ail-npu/manifest.json`：更新 `scripts/ail_host_gate.py` SHA-256（`9ba99d398746b6e6b1fcdc3736c3299d3c3384cabd333dad04c06d90e446bd00`）。
- `tests/test_adapters_ail_npu.py`：在 `test_serving_gate_and_cpu_serving_discovery` 增加 `"tests/p5"` 与 `"tests/p6"` 扫描断言。

- **Hygiene 校验**：修改后的 4 个生产文件及全部新增 diff 行均实现 **零 `typing.Any`、零 `typing.cast`、零 `# type: ignore`、零个人绝对路径**，`ail/` 对 `AgentGates` 保持零依赖。

---

## 2. Design and invariants / 设计与不变量

- **默认生产路径与自动回退逻辑**：
  ```text
  PyPTOQwen38Runner(use_llla_block_decode=None)
    |- req_rt == "percounter" and use_layer_composite and partition_llla_blocks OK -> True (18 launches, 11 CIDs)
    `- tensormap_and_ringbuffer / host_build_graph / use_layer_composite=False / 非 LLLA -> False (安全回退)
  ```
- **Serving 默认路径**：
  - S0 单请求（`create_qwen38_serving_server`）：默认 `use_llla_block_decode=True`，占用 `11/64` CIDs（`cid=0..10`）。
  - S2 连续批处理（`create_qwen38_batched_serving_server` + `enable_prefix_caching=True`）：默认 `use_llla_block_decode=True, use_batched_llla_decode=True`，占用 `13/64` CIDs（`cid=0..12`）；`ContiguousSlotStatePool` 与前缀状态拷贝 `copy_slot_state()` 在真实 64 层上保持 3 路并发与单请求输出 100% 一致（`prefix_hits = 1`）。
- **独立冷启动审阅结论（Round 1, `VERDICT: APPROVE`）**：
  - 独立审阅者（`Gemini 4 Hydrogen High`, `--mode plan` 只读审计）核验了双仓完整 Diff、AST/Hygiene 扫描、独立重跑 `make test-cpu`（`264 passed`）与 `AgentGates` 单测（`25 OK`），以及三份 Card 2 收据与底层原始日志，报告 **`0 Critical / 0 Important / 0 Minor`**，裁决 **`VERDICT: APPROVE`**（`$AIL_EVIDENCE/p5_default/independent_review/review_report_r1.md`）。

---

## 3. Reproduction and evidence / 复现与证据

- **软件栈与版本**：Ubuntu `24.04.5 LTS`、Python `3.12.3`（`$AIL_VENV`）、`torch 2.10.0+cpu`、CANN `9.3.0`（`V100R001C13B066`）、`PTOAS v0.79`、`pypto@79e2fb55`、`simpler@dcb6a367`、`pto-isa@45435c06`、`pypto-lib@c8a48d12`。

| Case ID | Class | Target | Revision | Command / Raw Evidence | Outcome | Numeric Result / Reason |
|---|---|---|---|---|---|---|
| `CPU-FULL` | required | Host CPU | `58090d62` | `make test-cpu AIL_PYTHON=$AIL_VENV/bin/python` | **`PASS`** | **`264 passed, 136 deselected in 101.25s`**（`0 failed, 0 skipped`） |
| `CPU-INDEP-RERUN` | required | Host CPU | `58090d62` | 冷启动独立审阅重跑 `make test-cpu` | **`PASS`** | **`264 passed, 136 deselected in 121.22s`** |
| `AG-UNIT` | required | AgentGates | `f02e9478` | `python3 -m unittest tests/test_adapters_ail_npu.py` | **`PASS`** | **`Ran 25 tests in 72.009s — OK`**（独立重跑 `25 tests in 105.290s — OK`） |
| `AIL-NPU-CPU` | required | Host CPU Gate | `58090d62` / `f02e9478` | `agent_gates.cli run --gate ail-npu-cpu` -> `$AIL_EVIDENCE/p5_default/ail_npu_cpu_final.json` | **`PASS`** | `runId=91763db16249103db6870a1b5ceb60d7`, `testsCollected=264, testsPassed=264, skipped=0, failed=0, historicalPassReuse=false`（已纳入 `tests/p5`+`tests/p6`） |
| `AIL-NPU-SERVING-TRY1` | history | PR `npu:2` | `58090d62` / `f02e9478` | 初次运行 `agent_gates.cli run --gate ail-npu-serving --device-id 2` | `FAIL` | P3 `PASSED` (`cids=11`, `0 MiB` delta)；P4 功能/并发/取消/`cids=13`/`prefix_hits=1` 全过，仅 `end_hbm - base_hbm` 为 `+161.0 MiB`（实测同期同卡外部容器空闲 HBM 从 `5707 -> 6678 MiB` `+971 MiB` 触发卡级 `npu-smi` 阈值；`runId=bbe5b12b2772a9d40e6b90b77519b076`） |
| `AIL-NPU-SERVING-FINAL` | required | PR `npu:2` | `58090d62` / `f02e9478` | 未修改测试阈值复测 `ail-npu-serving --device-id 2` -> `$AIL_EVIDENCE/p5_default/ail_npu_serving_final.json` | **`PASS`** | **`runId=80ca0e62250b5caf59ae89fdc2e8d4e3`**: `cpu 264/264`, `build PASS`, `device 5/5`, **`serving 2/2 (532.98s)`**：<br>• P3: `cids=11`, `HBM 57826.0 -> 57826.0 MiB` (`0.0 MiB`), `VmHWM=3294.3 MiB`<br>• P4: `cids=13`, `prefix_hits=1`, `HBM 59038.0 -> 59037.0 MiB` (`-1.0 MiB`), `VmHWM=3313.1 MiB` |
| `AIL-NPU-MODEL-SMOKE` | required | PR `npu:2` | `58090d62` / `f02e9478` | `agent_gates.cli run --gate ail-npu-model --device-id 2` -> `$AIL_EVIDENCE/p5_default/ail_npu_model_smoke_final.json` + `model_smoke_report.json` | **`PASS`** | **`runId=35762761f1e3fb9207907e2a8629327c`**: `cpu 264/264`, `build PASS`, `device 5/5`, **`model 7/7 + smoke PASS`**：`percounter` + `use_llla_block_decode=true`, `197` prefill / **`18` decode launches**, `11/64` CIDs (`headroom=53`), `caller_ttft=716.21 ms`, `caller_decode` 中位 **`63.52 ms`**（均值 `74.08 ms / 13.50 tok/s`, p95 `141.60 ms`）, `seq_t130 32/32 PASS` (`max_rel_l2_vs_bf16=0.0420, min_cos=0.9991`), `0 NaN/Inf` |
| `INDEP-REVIEW-R1` | required | Dual Repos + Evidence | `58090d62` / `f02e9478` | 冷启动 `agy --model gemini-4-hydrogen-high --mode plan` -> `$AIL_EVIDENCE/p5_default/independent_review/review_report_r1.md` | **`APPROVE`** | 0 Critical / 0 Important / 0 Minor |
| `P0-DT` | probe | Ascend950DT | — | `doctor.json` 硬件探测 | **`NOT_RUN`** | `dt_count=0, pr_count=3`，非阻塞 |

---

## 4. Conclusion and human decision / 结论与人工决策

- **Foundation status**：**`READY_FOR_REVIEW`**（停在人工签批前；`feat/p5-default-prod` 与 `feat/ail-npu-cpu-p5-p6` 均未合入各自 `main`、未推送远端、未提前启动 P7）。
- **Non-blocking / Honest Disclosures**：
  - `Ascend950DT`（`P0-DT`）保持 **`NOT_RUN`**；P7 保留未启动。
  - Card 2 实测期间宿主机存在外部共享容器活动（初次 `ail-npu-serving` 因外部容器同期拉升卡级 HBM `5707 -> 6678 MiB` 导致 `npu-smi` 差值超过 `64 MiB`；在保持严苛断言完全不变的条件下，外部状态平稳后复测 `ail-npu-serving` 实现 `0.0 MiB` / `-1.0 MiB` 全绿通过，smoke 测试 `p95=141.60 ms` 与中位 `63.52 ms` 的尾部波动亦如实反映同卡外部算力争用）。
- **Independent Reviewer**：`Gemini 4 Hydrogen High`（只读 `--mode plan`），审计双仓完整 Diff、独立重跑 `make test-cpu`（`264/264`）与 `AgentGates` 单测（`25/25`）并核验全部实机收据，裁决 **`VERDICT: APPROVE`**（0 Critical / 0 Important / 0 Minor）。
- **Recommended next scope / 待人工签批与决策**：
  1. 是否签批 **P5 默认生产路径升格专项 & `AgentGates ail-npu-cpu` P5/P6 扩展 `ACCEPTED`**，并授权将 `feat/p5-default-prod` 与 `feat/ail-npu-cpu-p5-p6` 本地 `ff-only` 合入各自 `main`、推送远端 `origin/main` 并清理两个临时 Worktree？
  2. 收口后是否按**方案 A** 正式启动 **P7（异构物理第二模型选型、`ModelSession` 双设备调度与任务级成本实测）**（在此前先探明可用 NPU 设备与候选第二模型权重量级）？
- **Human acceptance**: `PENDING`（waiting for project owner review and explicit `ACCEPTED` approval before any merge or P7 launch）
