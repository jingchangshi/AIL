# Milestone review receipt / 四联审阅回执 — AIL v0.4 P2-PERF（`Qwen/Qwen3.8-27B` 端到端性能优化、三 Runtime 实证与返工闭环）

> **Status note（验收状态）**: **P2-PERF（含 Rework Findings 1–6）已获项目负责人正式 `ACCEPTED`（`2026-12-08T10:14:21+08:00`），并完成本地 `ff-only` 合入双仓 `main` 与合入后 `run-pool` 全链路复测 `PASS`（`runId=31f6c031`）；`ail-npu-model`（smoke）、`ail-npu-model-regression`（`78/78` 含 `test_qwen3_8_full_a5.py` `10/10`）与 `ail-npu-model-perf`（`paired`）全部 `PASS`，3 条冻结必测 `PERF_SEQ_*` 的严格双参考数值契约如实记录为 `PARTIAL`（见 §3.4 & §4）；Human acceptance: `ACCEPTED` (`2026-12-08T10:14:21+08:00`)**
> - **Code HEAD（所有 `ail/`、`tests/`、`experiments/`、`configs/` 最终验证提交）**: `c03891760a767a86c34b2d1dc838c5676aa4ab1a`（`c0389176`，分支 `milestone/p2-perf`，已 `ff-only` 合入 `AIL main` `6e780799`）
> - **AIL Base -> Sign-off Merge (`main`)**: `9e94c43ac7689a42f41c3d5747fe5cd680ab43be` -> `ff-only` `6e780799b25d4a1d886aa0cff7590c588949f9b7` + 当前 `ACCEPTED` 收口提交（暂未推送远端）
> - **AgentGates Merged `main` Commit**: `dd689d6b6fafdf1d663b8b811dd7d1fffdf680cd` -> `ff-only` `d50e0f17d575714c79551abf136e3952a700731d`（`feat/p2-perf-r0-gates` 已本地 `ff-only` 合入 `main`，暂未推送远端）
> - **硬件与范围边界**: 所有真机验证均通过外部 `AgentGates` `open_device_window(..., exclusive=True)` 在授权 `Ascend950PR` `npu:2`（`1650 MHz`，`OMP_NUM_THREADS=8`, `MALLOC_ARENA_MAX=2`）上独占执行；`Ascend950DT` 保持 **`NOT_RUN`**（主机 `dt_count=0`，非阻塞扩展；PR 结果永不替代 DT）。未触碰 MK3 Compiler、Serving HTTP、Continuous Batching、Paged KV、TLA 或 Modal（`$0`）。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: AIL v0.4 `P2-PERF`（`R0`–`R6` + `Rework Findings 1–6`）— 严守 Plan B：不放宽任何 P2 冻结契约（`FROZEN_P2_THRESHOLDS`、`P21_FULL_64L_DUAL_REF_CONTRACT` 含严格 `argmax_match=True` 与 CPU Golden）、不修改 `ail/models/*` 模型定义与 `pypto` 编译器 Pass、不复制额外权重，完成 64 层 `percounter + layer_composite` 默认入口切入、复合层 residual BF16 截断语义对齐、5 臂同卡同口径配对基准、4 项复合状态/缓存防护及 `AgentGates` 门禁 fail-closed 收紧。
- **Model & Revision**: `Qwen/Qwen3.8-27B` BF16 文本主体（64 层 `LLLA × 16`：`48` GDN + `16` Gated FullAttn，Revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`，权重目录 `$AIL_WEIGHTS_DIR/qwen3_8_27b/`）。
- **Branch & Worktree**:
  - 集成工作树：`$AIL_WORKTREES/p2-perf-integ`（分支 `milestone/p2-perf`）
  - 外部 `AgentGates` 工作树：`$AIL_WORKTREES/perf-r0-gates`（分支 `feat/p2-perf-r0-gates` @ `d50e0f17d575714c79551abf136e3952a700731d`）
  - 历史并行研发工作树保留：`p2-perf-r0` / `p2-perf-r1` / `p2-perf-r2-gdn` / `p2-perf-r2-attn-ffn` / `p2-perf-r3-tail` 及返工分支工作树 `p2-perf-rework-{a,b,c}`。
  - `run-pool` 验证：双仓合入 `main` 前因宿主环境加载未合入分支的 `AgentGates main` 曾报 `unknown gate`（`run_pool_smoke.json`）；本地 `ff-only` 合入双仓 `main` 后实测 `agent_gates run-pool --workspace ail --adapter ail-npu --gate ail-npu-model --device-pool 2 --verify-requirements` 全量 **`PASS`**（`runId=31f6c0317bf9469254737881aaf1cd43`, `verification.satisfied=true`）。

### 1.1 Diff Summary & Rework Commits (`9e94c43a..c0389176`)

- **AIL 集成差异**：`git diff --shortstat 9e94c43ac7689a42f41c3d5747fe5cd680ab43be..c03891760a767a86c34b2d1dc838c5676aa4ab1a` = **`45 files changed, 27,230 insertions(+), 940 deletions(-)`**。
  - 初轮基线（`R0..R6` 至 `3e2f9d41` / `de77471e`）：`strace.py`、`tail_prefill.py`、`gdn_composite.py`、`layer_composite.py`、统一编排 `decoder_layer.py` / `qwen3_8_runner.py`、组件 runner 与基准测试。
  - 返工提交链（`de77471e..c0389176`，围绕 Findings 1–6）：
    - **Finding 4 & 6**（`4a9f986`）：`backend.py` 新增 `_runtime_explicit` 与 `select_default_runtime()`；`qwen3_8_runner.py` 增加 `DEFAULT_PRODUCTION_RUNTIME = "percounter"`，默认构造 `PyPTOBackend()` + `PyPTOQwen38Runner` 自动切换并重构 `_run_chunk_device` `out_buf=None`；`decoder_layer.py`、`layer_composite.py`、`attn_block.py` 修复 Attn 溢出前检、GDN `T=17` 设备 `BufferHandle` 回退与非启动校验不坏槽、单层 ping-pong 防别名及 `_config_tag` 补全 `rms_norm_eps` / `rope_theta` / `partial_rotary_factor`。
    - **Finding 1 & 2**（`c70c823..63db87d`）：`diagnose_numerics.py` 扩展 CPU 精度消融与 L62/FP16 深潜；`layer_composite.py` 全部 4 处复合 `res1` 入口将 `acc_o` 显式舍入至 BF16（`pl.cast(pl.cast(acc_o, pl.BF16, mode="rint"), pl.FP32)`）后加残差，严格对齐 `full_golden` 的 `x + mixer_out.to(x.dtype)`；新增 `tests/p2/test_p2_perf_rework_numerics.py`。
    - **Finding 3 & 5**（`52e209c..4cbe863`）：新增同卡同口径 5 臂对比脚本 `experiments/p2_perf/bench_paired.py` 与默认生产烟测 `experiments/p2_perf/bench_model_smoke.py`（含 `configure_log` 置于 `PyPTOBackend()` 前及 `seq_t130` 32 步双参考验收）；新增 `tests/p2/test_p2_perf_rework_{bench_cli,state_entry}.py`；`d6790b9` / `c038917` 修正测试中逻辑设备解析与 `MIN_P2_MAX_SEQ=160`。
- **AgentGates 差异**：`git diff --shortstat dd689d6b..d50e0f17` = **`3 files changed, 738 insertions(+), 11 deletions(-)`**（`agent_gates/adapters/ail-npu/scripts/ail_host_gate.py`、`manifest.json`、`tests/test_adapters_ail_npu.py`）：
  - `ail_host_gate.py`：收紧 `_resolve_model_targets` 对缺失核心文件 fail-closed（exit 75 `CONFIG`），要求 runner JSON `passed is True and status == "PASS"`，对 `smoke`/`regression`/`perf` 全模式强制 `testsSkipped == 0`（[L2231]），统一导出 `OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}` 与 `MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}`；同步更新 `manifest.json` `"testsSkipped": 0` 与 `scripts/ail_host_gate.py` SHA-256（`c9aa42700317ef6f583d2c4fe0a7de79020f3f199be6dbfc2ffb01d03fdb0149`）。

### 1.2 Dependency Boundaries, Hygiene & Scope Compliance

- **有向依赖图（DAG）保持完整**：`ail/models/qwen3_8_gdn/` 未放宽或改动任何数值逻辑；`ail/contracts/` 无反向依赖；`ail/` 零 `AgentGates` 与 `experiments/` 导入。
- **冻结阈值未被放宽**：`FROZEN_P2_THRESHOLDS`（`ail/models/qwen3_8_gdn/full_config.py`）与 `P21_FULL_64L_DUAL_REF_CONTRACT`（`ail/backends/pypto/p2_contracts.py`，`0.03 / 0.045 / 0.06`、`cos >= 0.999 / 0.998`、`logits_require_argmax_match=True`）保持原冻结值。
- **代码与文档卫生**：所有新增及返工源码（`layer_composite.py`、`decoder_layer.py`、`qwen3_8_runner.py`、`tail_prefill.py` 等）及 `docs/P2_PERF_review.md`、`docs/architecture.md` 均经静态扫描，确保 **`0` 个个人主目录绝对路径**；`layer_composite.py` / `decoder_layer.py` / `qwen3_8_runner.py` 返工改动零新增 `Any`、`cast`、`# type: ignore`。

---

## 2. Rework Findings 1–6 Closure Summary / 返工 6 项发现闭环总表

| Finding | 触发条件 | 根因或未决假设 | 修改 | 正反例验证 | 原始证据路径 | 状态 |
|---|---|---|---|---|---|---|
| **Finding 1** (`PERF_SEQ_*` & Golden 审计) | `R5` 阶段 `perf_seq_id_134` Step 0/10 尖峰（`0.5502` / `0.2178`）、`seq_t17` `28/32`，Golden `.pt` 与 `OMP` 口径待审 | 1) 权重 851 张量与 6 份 `.pt` 自洽，`OMP=128` vs `8` 本身存在 L0..L3 `2.4e-4~1.95e-3` 放大；2) `perf_seq_id_134` Step 0 源于 L62 `gdn_o` 微弱范数（`0.244`）与 `res1` FP32/BF16 差；3) `perf_seq_en_arch` Step 30 经纯 CPU 模拟 `v3_lin_fp32_res1_bf16` 验证，在 `L50->L51` 进入 `full_attention` 时固有放大至 `0.1017`（vs BF16）/ `0.0650`（vs FP32） | 4 处 `layer_composite.py` `res1` 统一 BF16 截断；新增 CPU 逐层消融与 `en_arch` Step 30 诊断 | 正例：`perf_seq_id_134` Step 0 降至 `0.0320` vs BF16、Step 10 恢复 PASS，`perf_seq_code_bit` `32/32`；全部 **6/6 序列 `198/198` argmax 与 `192/192` `runner.generate()` 100% 匹配**。反例（诚实保留）：3 条必测 `PERF_SEQ_*` 严格双参考分别在敏感步（`id_134 [0,3]`、`en_arch [30]`、`zh_sched [27]`）越界，维持 `PARTIAL` | `$AIL_EVIDENCE/p2_perf/rework_20261207/numerics/{golden_audit.md,golden_audit.json,cpu_ablation_report.json,en_arch_step30_diag.json}`；`final_verify/final_6seq_and_sweep.json` | **`PARTIAL`** |
| **Finding 2** (`seq_t130` `DEC_01` 翻转) | `3e2f9d41` 在 `seq_t130` `DEC_01`（`pos=131`, margin `0.375`）由 `74455` 翻为 `248046` | 4 处复合层核 `res1` 将 FP32 `acc_o + rv1` 直接相加后再转 BF16，偏离 `full_golden` 的 `x + mixer_out.to(BF16)`（1 ULP 偏移触发低 margin 翻转） | `layer_composite.py` 4 处复合 `res1` 在加残差前先对 `acc_o` 舍入 BF16；新增 `test_p2_perf_rework_numerics.py` AST + L0 `ch-3994` 单测 | 正例：`seq_t130` 全模型 **`32/32 PASS`**，`DEC_01` 选出 `74455`（`vs_bf16=0.0208`、`vs_fp32=0.0183`），`runner.generate()` `32/32` 匹配；`test_qwen3_8_full_a5.py` **`10/10 PASS`** | `final_verify/final_6seq_and_sweep.json`；`gates/model_smoke_report_final.json`；`final_verify/regression_pytest_model.log` | **`PASS`** |
| **Finding 3** (5-Arm 配对基准) | 初轮 `R0` 与 `R5` 跨卡/跨日执行，存在未插桩与 `[STRACE]` 口径混淆怀疑 | 需在同卡（`npu:2` `1650 MHz`）、同代码（`c0389176`）、固定 32 token、先 `percounter` 后 `TMR` 顺序下同口径对照 | 新增 `bench_paired.py`，串联 `candidate_uninstrumented`、`percounter_comp_uninstrumented`、`candidate_strace`、`r0_tmr_uninstrumented`、`r0_tmr_strace` 5 臂；TTFT 计至 `deterministic_argmax` | 5 臂全 `PASS`（`0` NaN/Inf、`0/0` 层间搬运、`count_matches_expected=True`）：未插桩 **`13.91x` TTFT / `41.91x` Decode 均值（`13.204 tok/s`）**；`[STRACE]` **`12.86x` TTFT / `36.10x` Host / `3.91x` Device Wall** | `paired_bench/paired_perf_report.json`；`paired_bench/paired_*_strace.log`；`gates/gate_perf_run.json` | **`PASS`** |
| **Finding 4** (默认生产入口) | 初轮默认 `PyPTOBackend()` 仍落 `TMR`，需外传 `runtime="percounter"` | `PyPTOBackend` 未记录隐式/显式语义，`PyPTOQwen38Runner` 未在默认入口自动选择 `percounter` | `backend.py` 新增 `_runtime_explicit` 与 `select_default_runtime()`；`qwen3_8_runner.py` 设 `DEFAULT_PRODUCTION_RUNTIME="percounter"` | 正例：无覆写默认构造即得 `runtime="percounter"`、`use_layer_composite=True`、`9/64` CID、烟测 `12.92 tok/s`；反例：显式指定 `TMR`/`HBG` 或已用 backend 严格保留原值 | `state_entry/default_entry_npu.json`；`state_entry/state_entry_verify_final.log`；`gates/model_smoke_report_final.json` | **`PASS`** |
| **Finding 5** (`AgentGates` 门禁收敛) | 缺脚本局部树未阻塞、`perf` 未强制 `testsSkipped=0`、缺少受控 env 导出 | `_resolve_model_targets` 允许回退，`ail_host_gate.py`/`manifest.json` 遗漏 `perf` 跳过检查与线程内存限制 | `perf-r0-gates @ d50e0f17` 收紧全部门禁、`smoke`/`regression`/`perf` 全设 `testsSkipped==0`、强制导出 `OMP=8`/`MALLOC_ARENA_MAX=2` | 正例：`59 passed, 36 subtests`；`smoke` / `regression` (`78/78`) / `perf` 三真机门禁全 `PASS`；反例：`partial_{smoke,regression,perf}` 与真 `missing_weights` 全部 `CONFIG / exit 75` 阻塞；`run-pool` 维持 `BLOCKED` | `gates/{agentgates_unit_final.log,negative_checks_final.json,gate_smoke_run_final.json,gate_regression_run.json,gate_perf_run.json,run_pool_smoke.json}` | **`PASS`** (`run-pool` `BLOCKED`) |
| **Finding 6** (复合状态与缓存 4 回归) | Attn 溢出已写 KV、`T=17` GDN 设备句柄崩溃、单层 ping-pong 别名、`_config_tag` 缺超参 | 校验与回退时机滞后，1L 缓冲复用，program tag 遗漏 `eps`/`theta`/`prf` | `decoder_layer.py` / `layer_composite.py` / `attn_block.py` 修复上述 4 项；新增 `test_p2_perf_rework_state_entry.py` | 专项 `10 passed in 31.00s`（含真实 NPU 四联回归）；14 档长度 `cid_growth=0`、`tail=0`、`0/0` 搬运；Reset `max_abs_diff=0.0` | `state_entry/state_entry_verify_final.log`；`final_verify/final_6seq_and_sweep.json` | **`PASS`** |

---

## 3. Reproduction and evidence / 复现与证据（基于 Rework 终态 `c0389176` & `d50e0f17`）

### 3.1 Same-Card Matched-Caliber 5-Arm Paired Benchmark (`gate runId = c7268b1b38bf3188c66ece2febfd8798`)

> 独占 `Ascend950PR` `npu:2`（`1650 MHz`，`warmup = 3`，`decode_steps = 32`，固定同一组 `perf_seq_id_134` 32 个生成 Token；顺序严格先 `percounter` 后 `TMR`；数据来源：`$AIL_EVIDENCE/p2_perf/rework_20261207/paired_bench/paired_perf_report.json`）。

| 配对臂 (`arm_execution_order`) | Runtime / Composite | `[STRACE]` | Launches (Pre / Dec) | Caller TTFT (`ms`) | Decode Mean / Med (`ms`) | IQR / p95 (`ms`) | 吞吐 (`tok/s`) | CID 占用 | Device Wall Med / Mean (`ms`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1. `candidate_uninstrumented` | `percounter` / `layer` | Off | `197` / `67` | **`705.98`** | **`75.73` / `75.41`** | `1.10` / `76.78` | **`13.204`** | `9 / 64` | — |
| 2. `percounter_comp_uninstrumented` | `percounter` / `component` | Off | `1,157` / `387` | `1,033.35` | `200.31` / `181.03` | `13.54` / `258.13` | `4.992` | `17 / 64` | — |
| 3. `candidate_strace` | `percounter` / `layer` | On (`2341/2341`) | `197` / `67` | `770.22` | `97.80` / `95.85` | `5.94` / `107.74` | `10.225` | `9 / 64` | **`42.81`** / `45.25` (AICore `39.32`) |
| 4. `r0_tmr_uninstrumented` | `TMR` / `baseline` | Off | `2,981` / `947` | `9,821.74` | `3,173.97` / `2,909.10` | `547.53` / `5,009.60` | `0.315` | `32 / 64` | — |
| 5. `r0_tmr_strace` | `TMR` / `baseline` | On (`33285/33285`) | `2,981` / `947` | `9,904.78` | `3,005.59` / `3,003.32` | `67.42` / `3,164.62` | `0.333` | `32 / 64` | `152.09` / `176.75` (`aicore=NOT_RUN`) |

- **同口径加速比汇总**：
  - **未插桩对比（`candidate_uninstrumented` vs `r0_tmr_uninstrumented`）**：TTFT **`13.91×`**、Decode 均值 **`41.91×`**、Decode 中位 **`38.57×`**、TPS **`41.91×`**；消融分解：`r0_tmr -> percounter_comp`（TTFT `9.50×`、Decode 均值 `15.85×` / 中位 `16.07×`）、`percounter_comp -> candidate`（TTFT `1.46×`、Decode 均值 `2.64×` / 中位 `2.40×`）。
  - **`[STRACE]` 插桩对比（`candidate_strace` vs `r0_tmr_strace`）**：TTFT **`12.86×`**、`[STRACE]` Host 均值 **`36.10×`**（中位 **`36.76×`**、`2,268.76 ms -> 61.71 ms`）、Device Wall 均值 **`3.91×`**（中位 **`3.55×`**、`152.09 ms -> 42.81 ms`）。
  - **客观观测注释**：
    1. `candidate_uninstrumented` 末尾 `aicore_freq_after_mhz: 100` 系 `runner.close()` 后 NPU 空闲自动降频所致；实测 32 步单步耗时稳定在 `73.85–77.94 ms`（`1650 MHz` 满频状态，且官方烟测 `e4868bd5` 在同一默认入口测得 `714.43 ms` TTFT / `76.55 ms` median / `12.92 tok/s`）。
    2. `bench_paired.py` 在 `strace_spans` 中依据 `effective_us` 判定 `decode_step_init_teardown_ms`，故对 `percounter` 标 `"NOT_RUN"`，而 `profile_summary` 基于 `aicore_wall` 推导 `device_init_teardown_ms`；两者为不同 span 来源口径。
    3. 历史完整消融（含 `R0` 未开启 Tail Prefill 的 `7,658` 次 Prefill / `22,890 ms`、`HBG` `11.06 tok/s` 及微基准 `5×3` 矩阵）保留于 `$AIL_EVIDENCE/p2_perf/{r0,r2_gdn,r2_attn_ffn,r5_final}/`。

### 3.2 Default Entry, 14-Length Sweep & Reset Isolation (`c0389176`)

- **默认入口快照**（`$AIL_EVIDENCE/p2_perf/rework_20261207/state_entry/default_entry_npu.json`）：不传任何覆写时，`PyPTOBackend()` 初始为 `tensormap_and_ringbuffer`，构建 `PyPTOQwen38Runner` 后自动切至 **`runtime="percounter"`** + **`use_layer_composite=True`**，`worker_occupied_cids = 9 / 64`（`headroom = 55`）。
- **14 档变长扫描**（`L ∈ {1, 17, 19, 63, 64, 65, 127, 128, 129, 130, 134, 255, 256, 257}`，`$AIL_EVIDENCE/p2_perf/rework_20261207/final_verify/final_6seq_and_sweep.json`）：全有限值、`tail_decode_steps = 0`、层间 `H2D/D2H = 0/0`、`cid_growth = 0`（`9 -> 9`），发射次数依块数阶梯线性增长（`67 / 132 / 197 / 262 / 327`）。
- **Reset 隔离**：`seq_t17 -> perf_seq_en_arch (+4 decode) -> seq_t17`，`max_abs_diff = 0.0`。

### 3.3 6-Sequence Final Parity & `en_arch` Step 30 Layer Diagnosis (`c0389176`)

> 对比冻结 `cpu_golden_cache/*.pt`，阈值保持 `FROZEN_P2_THRESHOLDS` / `P21_FULL_64L_DUAL_REF_CONTRACT`（Prefill `<=0.03`，Decode `<=0.045` vs BF16 且 `<=0.06` vs FP32 且 `argmax_match=True`）。

| 序列 (`len`) | 归属 | Prefill (`vs_bf16` / Pass) | Decode 通过数 | 失败步与原始误差 | `argmax_33` / `gen_exact_32` | 严格双参考状态 |
|---|---|---:|---:|---|---|---|
| `seq_t130` (`130`) | P2.1 必测 | `0.0144` (`PASS`) | **`32 / 32`** | 无（`max_bf16=0.0384`, `max_fp32=0.0339`, **`DEC_01` 已修复**） | `True` / `True` | **`PASS`** |
| `perf_seq_code_bit` (`42`) | 可选 | `0.0187` (`PASS`) | **`32 / 32`** | 无（`max_bf16=0.0444`, `max_fp32=0.0203`） | `True` / `True` | **`PASS`** |
| `perf_seq_id_134` (`134`) | **必测** | `0.0157` (`PASS`) | `30 / 32` | Step 0 (`vs_bf16=0.0320` 过, `vs_fp32=0.1568`, `cpu_split=0.1350`); Step 3 (`vs_bf16=0.0466`, `cpu_split=0.0508`) | `True` / `True` | **`PARTIAL`** |
| `perf_seq_en_arch` (`41`) | **必测** | `0.0133` (`PASS`) | `31 / 32` | Step 30 (`in=220`: `vs_bf16=0.1833`, `vs_fp32=0.1500`, `cos=0.9832/0.9888`, `cpu_split=0.0413`) | `True` / `True` | **`PARTIAL`** |
| `perf_seq_zh_sched` (`54`) | **必测** | `0.0128` (`PASS`) | `31 / 32` | Step 27 (`vs_bf16=0.0567`, `vs_fp32=0.0173`, `cpu_split=0.0566`) | `True` / `True` | **`PARTIAL`** |
| `seq_t17` (`17`) | 回归边界 | `0.0057` (`PASS`) | `27 / 32` | `[12, 13, 15, 16, 17]`（Step 12 纯 `cpu_bf16_vs_fp32 = 0.3994`） | `True` / `True` | **`PARTIAL`** |

- **`perf_seq_en_arch` Step 30 逐层CPU对照诊断**（`$AIL_EVIDENCE/p2_perf/rework_20261207/numerics/en_arch_step30_diag.json`）：在不经过任何 NPU 内核的纯 PyTorch 流式仿真中，模拟 Ascend FP32 线性累加 + `full_golden` BF16 残差语义（`v3_lin_fp32_res1_bf16`）在 Step 30 即复现 **`vs_cached_bf16 = 0.10173` / `vs_cached_fp32 = 0.06503`**（`argmax_match=True`），且 `L48 (0.0357) -> L50 (0.0513)` 进入 **`L51 (full_attention)` 跃升至 `0.1053`**、于 `L59` 达 `0.1669`（而 Step 29 全程稳定 `<= 0.0121`）；证明其属深层 BF16/FP32 边界固有数值放大而非 NPU 内核缺陷。

### 3.4 Gate & Verification Receipts (`c0389176` / `d50e0f17`)

| Check / Gate ID | Class | Target | Revision (`AIL` / `AG`) | Command / Evidence | Outcome | Summary |
|---|---|---|---|---|---|---|
| `CPU-FULL` | required | Host CPU | `c0389176` / — | `make test-cpu` (`final_verify/cpu_tests.log`) | **`PASS`** | **`234 passed, 126 deselected in 82.92s`**（`0` fail, `0` skip） |
| `AG-UNIT` | required | Host CPU | — / `d50e0f17` | `pytest tests/test_adapters_ail_npu.py tests/test_machine_env.py -v` (`gates/agentgates_unit_final.log`) | **`PASS`** | **`59 passed, 36 subtests passed in 49.35s`** |
| `AG-NEG-CLI` | required | Host CPU | `c0389176` / `d50e0f17` | `gates/negative_checks_final.json` | **`PASS`** | `partial_smoke` / `partial_regression` / `partial_perf` 与真 `missing_weights` 均 **`PASS_BLOCKED / CONFIG / exit 75`** |
| `STATE-ENTRY-NPU` | required | PR `npu:2` | `c0389176` / `fc519d3e` | `pytest tests/p2/test_p2_perf_rework_state_entry.py -v` (`state_entry/state_entry_verify_final.log`) | **`PASS`** | **`10 passed in 31.00s`**（覆盖 Finding 4 & 6.1–6.4 真机四联回归） |
| `GATE-SMOKE` | required | PR `npu:2` | `c0389176` / `fc519d3e` | `agent_gates run --gate ail-npu-model --device-id 2` (`gates/gate_smoke_run_final.json`, `runId=e4868bd5...`) | **`PASS`** | `cpu` / `build` / `device` / `model` 全 `PASS`（`testsSkipped=0`）；默认入口 `percounter + layer`，`197/67`，`12.92 tok/s`，`seq_t130` `32/32 PASS` |
| `GATE-REG` | required | PR `npu:2` | `c0389176` / `fc519d3e` | `agent_gates run --gate ail-npu-model-regression --device-id 2` (`gates/gate_regression_run.json`, `runId=fc9bcbaf...`) | **`PASS`** | `cpu` / `build` / `device` / `model-regression` 全 `PASS`；**`78 passed, 0 failed, 0 skipped in 1867.79s`**（含 `test_qwen3_8_full_a5.py` `10/10 PASS`）；注：该门禁未涵盖 3 条 `PERF_SEQ_*` 与 `seq_t17` 32 步 decode 严格双参考检查 |
| `GATE-PERF` | required | PR `npu:2` | `c0389176` / `d50e0f17` | `AIL_MODEL_PERF_STEP=paired agent_gates run --gate ail-npu-model-perf --device-id 2` (`gates/gate_perf_run.json`, `runId=c7268b1b...`) | **`PASS`** | `cpu(234/0)` / `build` / `device(5/0)` / `model-perf(7/0, testsSkipped=0)` 全 `PASS`；5 臂配对 `13.204 tok/s`（注：`AIL_MODEL_PERF_STEP=all` 由单测与 `R0` 历史基线覆盖） |
| `GATE-RUN-POOL` | required | `run-pool` (`npu:2`) | `6e780799` / `d50e0f17` | `agent_gates run-pool --workspace ail --adapter ail-npu --gate ail-npu-model --device-pool 2 --verify-requirements` (`gates/run_pool_smoke_main_verified.json`, `runId=31f6c031...`) | **`PASS`** | 合入 `main` 前曾因未合入分支呈 `BLOCKED`（`run_pool_smoke.json`）；双仓 `ff-only` 合入 `main` 后 `cpu(234/0)` / `build` / `device(5/0)` / `model(7/0, probe=True)` 与 `verification.satisfied=true` 全 `PASS` |
| `INDEP-REVIEW` | required | Repo + Evidence | `c0389176` / `d50e0f17` | 冷启动独立审阅 2 轮（`independent_review/review_report{_r1,}.md`） | **`PASS`** | 第 1 轮 `CHANGES_REQUIRED` 全部核销，第 2 轮裁决 **`PASS`**（要求以 `READY_FOR_REVIEW / PARTIAL` 呈审） |
| `P0-DT` | probe | Ascend950DT | — | 主机探测 | **`NOT_RUN`** | 主机 `dt_count=0`，非阻塞 |

---

## 4. Conclusion and human decision / 结论与人工决策

- **Foundation status**: **`ACCEPTED`（`2026-12-08T10:14:21+08:00` 人工签批通过，本地已 `ff-only` 合入双仓 `main`）** / 严格双参考数值项（`PERF_SEQ_*`）如实保留 **`PARTIAL`** 记录 / `run-pool` 合入后复测 **`PASS`**
  - **已达成目标**：默认生产入口无覆写直达 `percounter + layer_composite`（`9/64` CID）；`seq_t130` `DEC_01` 已彻底修复并在 `ail-npu-model-regression`（`78/78`，含 `test_qwen3_8_full_a5.py` `10/10`）、`ail-npu-model` smoke 与 6 序列全测中均稳定 **`32/32 PASS`**；14 档 Tail Prefill 零退化（`cid_growth=0`, `tail=0`, `0/0` 层间搬运）与 Reset 隔离（`0.0`）全面通过；同卡同口径 5 臂配对达到 **`13.204 tok/s`**（未插桩 Decode 均值 **`41.91×`**、中位 **`38.57×`**、TTFT **`13.91×`**）；全 6 条序列 **`198/198` argmax 与 `192/192` 自由生成 `100%` 匹配 CPU Oracle**；合入后 `AIL main` `make test-cpu` **`234 passed`**、`AgentGates main` 单测 **`59 passed, 36 subtests`**、`run-pool --verify-requirements` **`PASS`**（`31f6c031`）。
  - **透明保留边界**：3 条冻结必测 `PERF_SEQ_*`（`id_134` `30/32`、`en_arch` `31/32`、`zh_sched` `31/32`）与 `seq_t17`（`27/32`）的严格双参考数值仍如实记录为 **`PARTIAL`**（均发生在高敏感边界或 CPU 参考本身 BF16/FP32 分裂步，`argmax_match=True`）。
- **Approved next direction**:
  1. **本地合入与归档已完成**：`AgentGates main` -> `d50e0f17`、`AIL main` -> `6e780799` + 本签批提交（待人工明确授权后再推送远端或清理已合入 Worktree）。
  2. **下一里程碑（P3 / Serving API）**：基于当前 `13.204 tok/s` + `9` CID 基线规划并推进 P3（HTTP/SSE、OpenAI SDK 兼容、请求生命周期与取消/隔离）；后续如需突破单步物理天花板（`~42.8 ms` / `~23.4 tok/s`），另行评估跨层图捕获与低比特研究。
- **Human acceptance: `ACCEPTED` (`2026-12-08T10:14:21+08:00`)**
