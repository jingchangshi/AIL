# Milestone review receipt / 四联审阅回执 — AIL v0.4 P1 (Qwen3.8-27B GDN Block A5 BF16 Prefill + T=1 Decode + Resident)

> **Status note（验收状态）**: **`ACCEPTED`**（项目负责人已正式接受 **P1 (`P1-R0` ~ `P1-R6`)** 全部交付成果，并完成验收收口核查。实测代码 Revision 为 `5477853eac8bed7f76c647203674612bacb91e9e`，`P1-R6` Independent Reviewer 在 `5477853e` 上顺序执行 `ail-npu-cpu`、`ail-npu-gdn`、`ail-npu-megakernel`、`ail-npu-e2e` 全部 **`PASS`**，且 4 份 Receipt 均通过 `agent-gates verify-requirements` 校验 `satisfied=true`；`AgentGates` 扩展适配器分支对应 `feat/p1-mk2-gates` @ `dd689d6b6fafdf1d663b8b811dd7d1fffdf680cd`，`ail-npu/manifest.json` SHA-256 = `40e62267c12743dadbf701ad28658bbee4e60176a53998a9c3b402e4f4263bee`）。**最终验收文档 Revision 为本 `docs:` 收口提交**（纯文档更新，不改动生产代码）。`P0-DT`（Ascend950 DT）与 `MULTI-CARD-LIVE`（实时多卡切换）维持 **`NOT_RUN / BLOCKED`**（主机仅有 `Ascend950PR` 且 `npu:1/2` 长期处于 `Alarm`）。**Human acceptance: `ACCEPTED`**（2026-12-03；合入本地 `main` 后暂不推送远端，待远端推送单独授权）。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: AIL v0.4 P1 (`P1-R0` ~ `P1-R6`) — 在 Ascend950 PR 上实现完整 `Qwen3.8-27B` Gated DeltaNet（GDN）Block 的 BF16 Prefill、真实递归 `T=1` Decode、BF16 投影与 `out_proj` / `gated_rmsnorm` 集成，以及基于 `tensormap_and_ringbuffer`（`TMR`）的单请求常驻执行 `PyPTOGdnRunner`。
- **Base commit (`main`)**: `602ef7390fd0bbc35b5edb36ac19e20ac61a3f61`（P0.1 收口后主线，含 CPU 契约 `ail/models/qwen3_8_gdn/` 与 `tests/p1/test_gdn_p1_cpu.py`）。
- **Verified tested code commit (`feat/p1-integration`)**: `5477853eac8bed7f76c647203674612bacb91e9e`（`5477853e`，源码快照 `ede0735ebe75cb8195f59f76ff52a34b1248d9432db738ce90a04c2cad131a77`，`P1-R6` 全套门禁在此提交实测并绑定 Receipt）。
- **Final acceptance docs commit**: 本轮收口独立 `docs:` 提交（紧随 `5477853e` 合入 `main`，仅更新 `docs/P1_review.md`、`docs/MK2_review.md`、`docs/mk2_scheduler_analysis.md` 与 `CHANGELOG.md`，不改动可执行代码）。
- **Pre-merge P1 integration commit**: `938eefe9886fc1690158035221364fc5760c8f30`（`938eefe`）；集成 `feat/mk2-gdn`（`c604168ac762da5cf8738b8f2ba29df10d7b6eeb`）合并提交：`c52db4d`。
- **Branch and worktrees (sanitized)**:
  - 集成工作树：`AIL-wt-p1-integration`（分支 `feat/p1-integration`）
  - 并行 Linked Worktrees（严格独占文件隔离）：
    - `AIL-wt-coord`（`feat/p1-coord` @ `a8b4436bb5d5fbdacc3429cef9eff5b0c747f9c4`）
    - `AIL-wt-p1-prefill`（`feat/p1-prefill` @ `8492edbe1d07dbf3881b23854249626e91037773`）
    - `AIL-wt-p1-decode`（`feat/p1-decode` @ `da775b1013ef580757b12245356040f34f0e0965`）
    - `AIL-wt-p1-block`（`feat/p1-block` @ `b62ef448`）
    - `AIL-wt-mk2`（`feat/mk2-gdn` @ `c604168ac762da5cf8738b8f2ba29df10d7b6eeb`）
  - 外部 `AgentGates` 扩展分支：`feat/p1-mk2-gates` @ `dd689d6b6fafdf1d663b8b811dd7d1fffdf680cd`（基于 `AgentGates` `main` @ `634da444b785e139637596830a0112e9275edc8e`）。

### Agent Roles and Exclusive File Ownership

| Role / Milestone | Branch / Worktree | Verified Commit | Exclusive Paths |
|---|---|---|---|
| Coordinator / M0 (`P1-R0`) | `feat/p1-coord` (`AIL-wt-coord`) | `a8b4436` | `Makefile`（`test-cpu` 纳入 `tests/p1`）；共享契约 `ail/contracts/*`、`ail/models/qwen3_8_gdn/*`、`ail/backends/pypto/{__init__,backend,dtypes,handles}.py` 冻结零修改 |
| Worker A / M1 (`P1-R1` Prefill) | `feat/p1-prefill` (`AIL-wt-p1-prefill`) | `8492edbe` | `ail/backends/pypto/gdn_prefill.py`, `tests/p1/test_gdn_prefill_a5.py` |
| Worker B / M2 (`P1-R2` Decode) | `feat/p1-decode` (`AIL-wt-p1-decode`) | `da775b10` | `ail/backends/pypto/gdn_decode.py`, `tests/p1/test_gdn_decode_a5.py` |
| Worker C / M3 (`P1-R3..R5` Block + Runner) | `feat/p1-block` (`AIL-wt-p1-block`) -> `feat/p1-integration` | `b62ef448` -> `938eefe9` | `ail/backends/pypto/{gdn_block,gdn_runner}.py`, `tests/p1/test_gdn_block_resident.py` |
| Worker D / M4 (`MK2`) | `feat/mk2-gdn` (`AIL-wt-mk2`) | `c604168a` | `docs/mk2_scheduler_analysis.md`, `experiments/megakernel/{mk2_gdn_dag,mk2_gdn_programs,run_mk2}.py`, `tests/probes/test_mk2_gdn.py`（详见 `docs/MK2_review.md`） |
| Worker M5 (`P1`/`MK2` 集成与回执) | `feat/p1-integration` (`AIL-wt-p1-integration`) | 见 `HEAD` | Merge `feat/mk2-gdn`（`c52db4d`）、`docs/P1_review.md`、`docs/MK2_review.md`、`CHANGELOG.md` |
| 外部 `AgentGates`（门禁扩展） | `feat/p1-mk2-gates` | `dd689d6b` | `agent_gates/adapters/ail-npu/{manifest.json,scripts/ail_host_gate.py}`, `tests/test_adapters_ail_npu.py` |

### Commit Log (`602ef73..c52db4d` before M5 docs commit)

- `a8b4436` — `test(p1-gdn): include tests/p1 in Makefile test-cpu gate`
- `8c76934` — `feat: implement A5 GDN prefill runtime with explicit C2V chunk_o`
- `3314dd3` — `test: add P1.1 GDN prefill A5 blocker, CPU, and NPU gate tests`
- `28f9c4f` — `fix(p1-prefill): enforce backend runtime, share program cache with eps key, add out_dtype, and add regression tests`
- `8492edb` — `fix(p1-prefill): sync rms_norm_eps guard and register(cached) reuse`
- `745cc07` — `feat(p1.2): implement T=1 GDN decode and short conv on Ascend950 PR`
- `dc73eb6` — `fix(p1-decode): unify decode validation, share backend program cache, and add edge-case tests`
- `da775b1` — `fix(p1-decode): include rms_norm_eps in program_id and re-register cached handle on prepare`
- `b62ef44` — `feat(p1-gdn): add A5 BF16 projections, out_proj fix, gated_rmsnorm, and resident runner`
- `653830f` — `merge: integrate feat/p1-prefill (8492edbe)`
- `ac696b8` — `merge: integrate feat/p1-decode (da775b10)`
- `f2ef383` — `merge: integrate feat/p1-block (b62ef448)`
- `6924b7c` — `fix(p1-gdn): resolve core_out_dtype fp32 wiring, d%16 norm guard, and WeakValueDictionary cache`
- `db15671` — `test(p1-gdn): add full GDN block E2E prefill, 2/8/32-step decode, dual-slot, and residency tests`
- `938eefe` — `test(p1-gdn): isolate per-test PyPTOBackend instances below Simpler 64-callable cap`
- `fe4cb1d`..`c604168` (`feat/mk2-gdn` 6 commits) merged via `c52db4d` — `merge: integrate feat/mk2-gdn (c604168) for MK2 research`

### Changed Interfaces & Dependency Boundaries

- **模型语义与契约冻结为零改动**：`git diff 602ef73..HEAD -- ail/models/qwen3_8_gdn/ ail/contracts/` 为空。`ail/models/qwen3_8_gdn/` 与 `ail/contracts/` 中 **零 `pypto` 导入**，且 `ail/` 生产代码对 `AgentGates` **零依赖**。
- **新增后端模块（`ail/backends/pypto/`）**：
  - `gdn_prefill.py`：`PyPTOGdnPrefill`、`build_conv_norm_gate_program`、`build_delta_rule_pack_program`、`build_delta_rule_prefill_program`、`FP16_IO_BOUNDARIES`（显式 C2V `chunk_o` 替代 `chunk_o_pipe.py`）。
  - `gdn_decode.py`：`PyPTOGdnDecode`、`DecodeTileContract`、`make_short_conv_decode_kernel`、`make_delta_rule_decode_kernel`、`make_gdn_decode_step_kernel`（真 `T=1` Vector 递归）。
  - `gdn_block.py`：`describe_linear_tiling`、`make_bf16_linear_kernel`、`make_in_proj_{qkv,z,a,b,ab}_kernel`、`make_out_proj_kernel`（移除 A2/A3 `local_slot_num`）、`make_gated_rmsnorm_kernel`、`evaluate_block_metrics`。
  - `gdn_runner.py`：`PyPTOGdnRunner`、`ResidentGdnWeights`（整合 Prefill / Decode / BF16 投影 / Gated RMSNorm / `out_proj` 的单请求常驻调度）。

### Scope Deviations, Upstream Patches, Licence, and Uncommitted Items

- **Scope deviations**：无超出任务书的扩展实现。未实现 TLA 后端、W8A8/MXFP8 主线、Serving/Continuous Batching、Hybrid Cache、多卡并行、64 层完整模型或自动 Megakernel Compiler；未消费任何 Modal 额度（`$0`）。`P0-DT` 维持 `NOT_RUN / BLOCKED`。
- **Compiler / Upstream 约束（零专用旁路）**：
  - 未修改 `pypto@79e2fb55` 编译器通用 Pass，未在编译器中添加任何识别 `GDN`、`chunk_o` 或具体 Kernel 名称的专用旁路；在 `ail/backends/pypto/gdn_prefill.py` 与 `gdn_block.py` 的 PyPTO Program DSL 层按 A5 硬件语义修复 `chunk_o_pipe.py` 与 `out_proj.py` 阻塞。
  - 上游固定依赖与 `upstream.lock` 保持一致并经实加载路径与 Git 状态核查：`pypto@79e2fb55b3d9b228b699f51acd5ea78219e7d674`（工作区除 `runtime` 子模块外干净）、`simpler@dcb6a367`（仅含 P0 已审批的可复现 CANN 9.3.0 1 行兼容补丁：`src/a5/platform/onboard/host/ccu_domain_registration_hcomm.cpp:29` `namespace ccu = hcomm::ccu;`，对应补丁文件 `AgentGates/agent_gates/adapters/ail-npu/patches/simpler_cann930_ccu_namespace.patch` SHA-256 `5bde99764b6d1b379ea776b478c895e566eeac223a5573b29bc59cb57318c5c3`）、`pto_isa@45435c06`、`ptoas@v0.79`、`pypto_lib@c8a48d1240f1dfde6d65f1079a1aad59e725b408`（干净无修改；全部受 CANN Open Software License Agreement Version 2.0 约束，`ptoas` pyproject 元数据为 Apache-2.0）。
- **Uncommitted files**：最终文档提交后 `git status --short --untracked-files=all` 必须为空（不含本地 `build_output/` 缓存）。

---

## 2. Design and invariants / 设计与不变量

### Actual Execution Path

- **Prefill (`T >= 1`)**：
  `caller` -> `PyPTOGdnRunner.prefill(slot_id, x)` -> `run_projections` (`make_in_proj_{qkv,z,a,b}_kernel`, Cube `pl.matmul` FP32 acc + `pl.cross_core_slot(slot_num=1)` 无 `local_slot_num`) -> `PyPTOGdnPrefill.run_prefill_core` (`build_conv_norm_gate_program` 更新 `conv_state` 并计算 `q, k, beta, g` -> `build_delta_rule_prefill_program` 执行 `chunk_cumsum` / `scaled_dot_kkt` / `solve_tril` / `wy_fast` / `chunk_h` / `chunk_o` 显式 `pl.split_aiv` + `pl.aiv_shard` + `pl.aic_gather` C2V 流水线，原地更新 `recurrent_state`) -> `run_gated_rmsnorm_and_out_proj` (`make_gated_rmsnorm_kernel` + `make_out_proj_kernel`) -> `PyPTOBackend.run` -> `simpler` (`tensormap_and_ringbuffer`) -> **Ascend950 PR (`npu:0`)**。
- **Decode (`T = 1`)**：
  `caller` -> `PyPTOGdnRunner.decode_step(slot_id, x_t)` -> `run_projections(1, x_t)` (`M=1` 经 L1 16 行最小分形盒 `valid_shape=[1, k_tile]` + `set_validshape` 仅写回 `[1, n_eff]`) -> `PyPTOGdnDecode.run_decode_step`（单 Program Vector-only `gdn_decode_step_kernel`：`short_conv` + `conv_state` 滑动更新 -> `qk_norm_gates` -> `delta_rule` 按 `(H, dv_tile)` 纯 FP32 递推更新 `recurrent_state`）-> `run_gated_rmsnorm_and_out_proj` -> `PyPTOBackend.run` -> `simpler` (`tensormap_and_ringbuffer`) -> **Ascend950 PR (`npu:0`)**。

### State Layout, Precision, and `FP16_IO_BOUNDARIES` Disclosure

- **Canonical State Orientation (`ail/models/qwen3_8_gdn/state.py`)**：
  - `conv_state`：`[K-1, qkv_width] = [3, 10240]`，`FP32`，time-major **pre-conv, pre-SiLU** 行（最旧 -> 最新）。Prefill 写回 `[conv_state; qkv_raw]` 最后 `3` 行；`T=1` Decode 写回 `concat(conv_state[1:], qkv_raw_t)`。
  - `recurrent_state`：`[H, D_k, D_v] = [48, 128, 128]`，**`[K, V]` 朝向**，`FP32`。`chunk_h` 与 `delta_rule_decode_kernel` 均直接按 `[K, V]` 读写并保持外部 `BufferHandle` 规范布局一致。
- **Genuine `T=1` Recurrence**：Decode 路径 **禁止重算历史 Prefill，禁止通过大段无效 Token 填充模拟 `T=1`**；逻辑 `T=1` 保持不变。`gdn_decode.py` 中 `DecodeTileContract` 显式披露 Vector UB 32-byte 对齐所需最小物理 Tile（`27B` 下 `hg_pad=16`, `dk_pad=128`, `h_pad=48` 均为 `0%` 额外填充；仅 4-tap `conv1d_weight` UB 块使用 `k_pad=16`、`valid_shape=[ch_tile, 4]`，`clamp=True`）。
- **`FP16_IO_BOUNDARIES` 精度披露（Prefill 核心）**：
  - 与 `pypto-lib/models/qwen3_8_27b` 一致，Prefill `delta_rule` 内部阶段边界（`FP16_IO_BOUNDARIES` 9 处：`v_conv`, `q_norm/k_norm`, `a_out`, `a_inv`, `w_out/u_out`, `state` snapshots, `v_new`, `vs16`, `gate_scores`）将中间张量收窄为 `FP16`，同时保留 Cube 累加、`g`/`beta`/`g_sum`、`solve_tril` 内部求逆、`conv_state` 与 `recurrent_state` 为 `FP32`。
  - 独立量化对比（`tests/p1/test_gdn_prefill_a5.py::test_p1_prefill_contract_guards_and_fp16_io_delta_disclosure` vs 纯 BF16/FP64 Golden，`chunk_size=64` vs `CHUNK_TILE=128` + `FP16_IO`，`$AIL_EVIDENCE_DIR/p0.1/p1_gdn_prefill_metrics.jsonl`）：
    - `cpu_fp16_io_delta_T19`：`out` `rel_l2=1.692e-3`, `cos=0.99999857`; `conv` `max_abs=0.0`; `rec` `rel_l2=1.816e-4`, `cos=0.99999998`。
    - `cpu_fp16_io_delta_T64`：`out` `rel_l2=1.706e-3`, `cos=0.99999855`; `conv` `max_abs=0.0`; `rec` `rel_l2=2.947e-4`, `cos=0.99999996`。
    - `cpu_fp16_io_delta_T130`：`out` `rel_l2=1.717e-3`, `cos=0.99999853`; `conv` `max_abs=0.0`; `rec` `rel_l2=3.811e-4`, `cos=0.99999993`。
    - 对比冻结阈值（`rtol=atol=3e-2`, `rel_l2<=3e-2`, `cos>=0.995`），`FP16_IO` 边界引入的典型偏差约 `rel_l2 ~ 1.7e-3`（主要来自输出转 `BF16` 及 `FP16` 中间边界），远低于容差上限；且 `PyPTOGdnPrefill`/`PyPTOGdnRunner(core_out_dtype="fp32")` 实测可将核心输出保持为 `FP32`（此时 `T19`/`T128` 核心输出 `rel_l2` 降至 `3.44e-4` ~ `5.65e-4`）。

### Residency, Caching, Guards, and Poison/Recovery Invariants

- **Residency & `WeakValueDictionary` 缓存**：`PyPTOGdnRunner` 在 `__init__` 一次性将全部 9 个 BF16 权重张量（`231,752,128` bytes）上传至设备驻留 `ResidentGdnWeights`。`_COMPILED_PROGRAM_CACHE`（`gdn_prefill.py`, `gdn_decode.py`）与 `_RUNNER_PROGRAM_CACHE`（`gdn_runner.py`）均采用 `WeakKeyDictionary[PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]]`，确保关闭/释放 `PyPTOBackend` 后可被 GC 回收（验证 `0/5` 泄漏），且 `program_id` 编码几何维度、`rms_norm_eps`、`out_dtype` 与 `runtime`，防止跨配置碰撞；当共享句柄被 `unregister` 后再次 `prepare()` 时优先原地 `register(cached)` 复用，仅在 `"Unknown compiled program"` 时回退重编译。
- **Simpler `MAX_REGISTERED_CALLABLE_IDS=64` 约束（Caveat）**：Simpler `Worker` 单实例限制最多同时注册 `64` 个 Callable。单个 `PyPTOGdnRunner` 每个 `seq_len` 桶注册 `6` 个 Stage Program + `2` 个 Prefill Core Program（以及 `T=1` 的 Decode Program），因此单请求常规工作流（少量 Prefill 桶 + `T=1` Decode，约 `25`–`41` 个 Callable）可安全运行；若在同一 `PyPTOBackend` 上同时缓存超过 `~7` 个不同 `seq_len` 桶，需主动 `unregister` 或分实例隔离（测试套件已采用单测试独立 `PyPTOBackend` 实例隔离）。
- **Vec 对齐与 `core_out_dtype`**：`make_gated_rmsnorm_kernel`（`gdn_block.py:377`）强制 `d >= 16 and d % 16 == 0`（匹配 A5 32-byte BF16 Vec 对齐，在主机侧快速拦截 `d=8`/`24` 防止 `ptoas` 崩溃）；`PyPTOGdnRunner` 在实例化核心前统一解析并校验 `core_out_dtype`（`"bf16"` / `"fp32"`），对小维度测试配置（如 `D=16` 不满足 Prefill `D % 32 == 0`）延迟在 `prepare_prefill()` / `prefill()` 抛出 `UnsupportedShapeError` 而不损坏已有 Slot 或 `decode_step()`。
- **Slot 隔离、Reset 与 Poison/Recovery**：多 Slot 拥有独立 `BufferHandle`，`reset_slot(sid)` 仅清零目标 Slot 的 `conv_state` / `recurrent_state` 并恢复 `is_valid=True`；任何执行失败会立即将受影响 Slot 标记 `is_valid=False`，若触发设备执行故障（如超时错误码 `507018`），`PyPTOBackend._poison()` 将使全部句柄失效并在后续所有 `PyPTOGdnRunner` / `PyPTOBackend` 操作抛出 `DevicePoisonedError`，需通过子进程隔离或关闭重建全新 `PyPTOBackend` 恢复。

### Challenger & Auditor Resolutions (M1–M4)

- **M1 (`8492edbe`)**：修复 `rms_norm_eps` 有限正值校验及 `_get_or_compile_program` 原地 `register(cached)` 复用（与 M2 对齐）；Auditor CLEAN + Challenger CONFIRM。
- **M2 (`da775b10`)**：将 `rms_norm_eps` 编码进 `p1_gdn_decode_step` `program_id` / `extra_key` 消除缓存碰撞（实测 `qk_norm_dec.cpp` 常量隔离），同步原地 `register(cached)` 复用；Auditor CLEAN + Challenger CONFIRM。
- **M3 (`938eefe9`)**：解决 `core_out_dtype="fp32"` 传递与核心校验、`d % 16 == 0` Vec 守卫、`_COMPILED_PROGRAM_CACHE` 改用 `WeakValueDictionary`、`D=16` 小配置报错隔离、以及多测试隔离控制在 `MAX_REGISTERED_CALLABLE_IDS=64` 以内；Auditor CLEAN + Challenger **`CONFIRM`（Risk: LOW）**。

---

## 3. Reproduction and evidence / 复现与证据

### Pre-Run Frozen Thresholds & Real Layer 0 Weights

- **冻结阈值（R1 于任何真机执行前冻结）**：`rtol <= 3e-2`, `atol <= 3e-2`, `NaN == 0`, `Inf == 0`, `relative_l2_error <= 3e-2`（单步核心 `<= 2e-2`）, `cosine_similarity >= 0.995`（Prefill 核心 `>= 0.998`，Decode 单步核心 `>= 0.999`）。
- **真实 Layer 0 BF16 权重**：`Qwen/Qwen3.8-27B` Revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`，路径 `$AIL_WEIGHTS_DIR/qwen3_8_27b/linear_attn_layer0.pt`（`manifest.json` 校验 9 个 BF16 Tensor，Payload `231,752,128` bytes，SHA-256 `81cf899ce02ed0761db57a2d7b82ff8bc0f32bde6aa5df80f2a28182aacf2098`）。

### Summary Matrix (Verified Pre-Merge Gates & Final `P1-R6` Receipts on `5477853e`)

| Case ID | Class | Target | Revision | Command / Raw Evidence | Outcome | Numeric Result / Reason |
|---|---|---|---|---|---|---|
| `P1-R0` (CPU Gate) | required | Host CPU | `938eefe9` | `make test-cpu` & `ail-npu-cpu` (`985d9d883a7c7151a29b10d95de7b86d`); `$AIL_EVIDENCE_DIR/p0.1/gate_runs/cpu_20261202T163207Z_2138730/pytest_cpu.log` | `PASS` | `54 passed, 1 skipped`（未设 `AIL_DEPS_DIR` 时跳过 A5 compile-only；设 `AIL_DEPS_DIR` 为 `55/55 PASS`），Layer 0 权重 SHA-256 校验通过 |
| `P1-R1` (Prefill A5) | required | PR `npu:0` | `8492edbe` | `agent-gates run-pool --gate ail-npu-gdn`; Receipt `f72e0a7176144ba0fa0db3c248a1db61`, `$AIL_EVIDENCE_DIR/p0.1/p1_gdn_prefill_metrics.jsonl` | `PASS` | `ail-npu-gdn` **`41/41 PASS`**（`0` fail, `0` skip）；Real Layer 0 `T=130` (`out rel_l2=1.687e-3, rec rel_l2=4.586e-4`) & `T=256` (`out rel_l2=1.698e-3, rec rel_l2=5.381e-4`), `conv max_abs=0.0`, `mm=0` |
| `P1-R2` (Decode `T=1` A5) | required | PR `npu:0` | `da775b10` | `agent-gates run-pool --gate ail-npu-gdn`; Receipt `082d2aeb58aa413c47e9041a809c5091`, `$AIL_EVIDENCE_DIR/p0.1/gdn/p1_decode_*.json` | `PASS` | `ail-npu-gdn` **`31/31 PASS`**（`0` fail, `0` skip），**64/64** 指标块通过；32 步滚动 `h2d=0, d2h=0, dlopen_delta=0`, `step32 rel_l2=1.676e-3`, `rec rel_l2=3.234e-7`, `conv max_abs=0.0` |
| `P1-R3..R5` (Full Block E2E) | required | PR `npu:0` | `938eefe9` | `agent-gates run-pool --gate ail-npu-gdn`; Receipt `985d9d883a7c7151a29b10d95de7b86d`, `$AIL_EVIDENCE_DIR/p0.1/gdn/p1_full_block_e2e_report.json` | `PASS` | `ail-npu-cpu` `54/55` (`1` skip), `ail-npu-build` `PASS`, `ail-npu-device` `5/5`, `ail-npu-gdn` **`67/67 PASS`**, `11/11` E2E 全部 `passed=true`（见下表）；注：Receipt 记录 `occupancy="shared(1)"` |
| `P1-R6` (`ail-npu-cpu`) | required | Host CPU | `5477853e` | `agent-gates run-pool --gate ail-npu-cpu --verify-requirements` (`executionId=0b5fcec765c8d0ab85e4118c63fff1c8`, Receipt `f9900ff4551f11ab37d93283d8334e43`) | `PASS` | `54 passed, 0 failed`；`verify-requirements`: `satisfied=true, status=PASS, failures=[]`；`adapter_sha256=40e62267...`（`dd689d6b`） |
| `P1-R6` (`ail-npu-gdn`) | required | PR `npu:0` | `5477853e` | `agent-gates run-pool --gate ail-npu-gdn --verify-requirements` (`executionId=912f9483f4495b8c8ee3408988ffc3f2`, Receipt `088011ca4bb62c19f9eadd7aa1336fb0`) | `PASS` | `ail-npu-cpu` `54/54` + `build PASS` + `device 5/5` (`probe=PASS`) + `gdn` **`67/67 PASS`**（含真实 Layer 0 `T=130+32`、`0/0` 稳态 H2D/D2H）；`verify-requirements`: `satisfied=true`；窗口 `occupancy="shared(2)"` |
| `P1-R6` (`ail-npu-megakernel`) | required | PR `npu:0` | `5477853e` | `agent-gates run-pool --gate ail-npu-megakernel --verify-requirements` (`executionId=8bfb853c26e98df36f0657444850a688`, Receipt `ea71cdea27ea7ce89ce279cc302ea414`) | `PASS` | `ail-npu-cpu` `54/54` + `build PASS` + `device 5/5` (`probe=PASS`) + `megakernel` **`17/17 PASS`** + `13/13` MK2 NPU 基准通过；`verify-requirements`: `satisfied=true`；开窗 `free`（运行中段观测到外部 PID `197332`，详见 `docs/MK2_review.md`） |
| `P1-R6` (`ail-npu-e2e` P0 回归) | required | PR `npu:0` | `5477853e` | `agent-gates run-pool --gate ail-npu-e2e --verify-requirements` (`executionId=24298e3e0151721f7fb0e98d09c94252`, Receipt `56c38f998d7fec469c71610aa0d733c6`) | `PASS` | `ail-npu-cpu` `54/54` + `build PASS` + `device 5/5` (`probe=PASS`) + `e2e` **`118/118 PASS`**（P0 零回归）；`verify-requirements`: `satisfied=true`；窗口 `occupancy="shared(1)"` |
| `P0-DT` | probe | Ascend950DT | — | `make doctor` / `ail-npu-device` | `NOT_RUN / BLOCKED` | 主机仅有 `3` 张 `Ascend950PR`，`0` 张 `Ascend950DT` |
| `MULTI-CARD-LIVE` | probe | Multi-Card PR | — | `agent-gates probe-devices` | `NOT_RUN / BLOCKED` | P1 验收期间 `npu:1/2` 处于 `Alarm`，仅 `npu:0` 单卡可用，未执行真实双卡切换 |

### Full GDN Block E2E 11-Case Evidence (`938eefe9`, `$AIL_EVIDENCE_DIR/p0.1/gdn/p1_full_block_e2e_report.json`)

| # | Case ID | Configuration & Regime | Prefill (`cos` / `rel_l2` / `max_abs` / `mm`) | Decode Trajectory (`steps`, `min_cos` / `max_rel_l2` / `max_abs` / `first_mm`) | Final States (`conv` / `rec` `cos` & `rel_l2`) |
|---:|---|---|---|---|---|
| 1 | `small_fp32_core_t19_nz_decode8` | `H=16, Hg=8, D=32, hidden=256`, `core_out_dtype="fp32"`, NZ state, `T=19 + 8 decode` | `0.99999260` / `3.850e-3` / `3.80e-4` / `0` | `8` 步: `0.99998978` / `4.616e-3` / `2.68e-4` / `None` | `conv 0.99999863` / `rec 0.99999722` (`2.357e-3`) |
| 2 | `small_bf16_prefill64_vs_prefill60_decode4` | `Prefill(64)` vs `Prefill(60)+4*Decode(1)` | `tail cos=0.99999762` / `2.199e-3` / `2.44e-4` / `0` | `4` 步一致 (`min_cos=0.99998511` / `5.601e-3` / `None`) | `conv diff cos=1.0, max_abs=0.0` / `rec diff 0.99999991` (`4.14e-4`) |
| 3 | `random_27b_t19_zero_decode2` | `27B` dims (`5120, H=48, Hg=16, D=128`), zero state, `T=19 + 2 decode` | `0.99999016` / `4.445e-3` / `1.26e-4` / `0` | `2` 步: `0.99999082` / `4.286e-3` / `1.00e-4` / `None` | `conv 0.99999864` / `rec 0.99999722` (`2.356e-3`) |
| 4 | `random_27b_prefill64_vs_prefill60_decode4` | `27B` dims, `Prefill(64)` vs `Prefill(60)+4*Decode(1)` | `tail cos=0.99999708` / `2.417e-3` / `6.10e-5` / `0` | `4` 步一致 (`min_cos=0.99998784` / `4.971e-3` / `None`) | `conv diff cos=1.0, max_abs=0.0` / `rec diff 0.99999991` (`4.34e-4`) |
| 5 | `real_layer0_t128_zero_decode2` | Real Layer 0, aligned `T=128`, zero state, `+2 decode` | `0.99999581` / `2.964e-3` / `8.65e-2`¹ / `0` | `2` 步: `0.99999694` / `3.055e-3` / `4.92e-3` / `None` | `conv 0.99999863` / `rec 0.99999693` (`2.479e-3`) |
| 6 | `real_layer0_t19_nz_decode8` | Real Layer 0, non-aligned `T=19`, NZ state, `+8 decode` | `0.99999222` / `3.947e-3` / `2.10e-2` / `0` | `8` 步: `0.99998973` / `4.548e-3` / `2.27e-2` / `None` | `conv 0.99999861` / `rec 0.99999984` (`5.74e-4`) |
| 7 | `real_layer0_t130_nz_decode32` | Real Layer 0, non-aligned multi-chunk `T=130`, NZ state, `+32 decode` | `0.99999287` / `3.777e-3` / `2.44e-2` / `0` | `32` 步: `0.99998838` / `4.822e-3` / `2.24e-2` / `None` | `conv 0.99999863` / `rec 0.99999899` (`1.420e-3`) |
| 8 | `real_layer0_dual_slot_interleaved` | Real Layer 0, Slot 0 (`T=19`) + Slot 1 (`T=64`) + `4` 交替 Decode | S0 `0.99999274` / S1 `0.99999341` (`mm=0`) | S0 `0.99999044` / S1 `0.99999274` (`mm=0`, `first_mm=None`) | S0 `rec 0.99999984` / S1 `rec 0.99999957` |
| 9 | `real_layer0_reset_rerun` | Real Layer 0, `reset_slot(0)` 不影响 Slot 1，重跑与全新零状态完全一致 (`rtol=0, atol=0`) | `0.99999590` / `2.980e-3` / `1.18e-2` / `0` | `2` 步: `0.99999609` / `2.810e-3` / `6.35e-4` / `None` | `conv 0.99999861` / `rec 0.99999754` (`2.237e-3`) |
| 10 | `residency_proof` | Real Layer 0 常驻验证（设备输入/输出句柄） | `steady_state_prefill h2d=0, d2h=0` | `steady_state_decode h2d=[0,0,0,0], d2h=[0,0,0,0]`, `aicpu_dlopen_delta=[0,0,0,0]`, `host_dlopen=[0,0,0,0]` | `init_weight_h2d_bytes = 231,752,128`; `test_observation_d2h_bytes = 3,268,608` (`get_slot_state` 观测回读) |
| 11 | `poison_recovery` | 子进程故障注入（`507018`）与全新实例恢复 | — | `handles_invalidated=True`, 4 项 Runner 调用均抛 `DevicePoisonedError` | 新建 `PyPTOBackend` 在 `npu:0` 干净恢复 |

> **¹ 数值说明（Case 5 `real_layer0_t128_zero_decode2`）**：`prefill_out` `max_abs_error = 0.086489` 出现在 `gold_out` 幅度高达 `21.9615` 的元素上（`BF16` 在 `[16, 32)` 区间的 1 ULP 即 `0.125`），对应相对容差限 `atol + rtol * |gold| = 0.03 + 0.03 * 21.9615 = 0.6888 >> 0.0865`，因此 `mismatch_count = 0`、`NaN/Inf = 0`、`cosine_similarity = 0.99999581` 完全符合冻结契约。

### Environment, Versions, and Occupancy Disclosure

- **硬件与软件版本**：`Ascend950PR`（`npu:0` Health `OK`，CANN `9.3.0` `V100R001C13B066`，Driver `25.7.rc1`；`npu:1/2` 处于 `Alarm`，`0` `Ascend950DT`）；Python `3.12.3`（`$AIL_VENV`，`PYTHONNOUSERSITE=1`）、`ptoas 0.79`、`pypto@79e2fb55`、`simpler@dcb6a367`、`pto-isa@45435c06`、`pypto-lib@c8a48d12`。
- **Receipt `985d9d88` 占用披露**：AgentGates Receipt `985d9d883a7c7151a29b10d95de7b86d` 在 `ail-npu-device` 与 `ail-npu-gdn` 期间记录了外部进程（`pid=2322505`, `1086 MB`, `occupancy="shared(1)"`）存在于 `npu:0`。所有 `67/67` 测试与 `11/11` E2E 用例均正确通过；由于 P1 门禁验收目标为功能与数值正确性（非延迟基准），`shared(1)` 不影响正确性结论，后续若对 P1 做性能基准需在独占窗口重测。

---

## 4. Conclusion and human decision / 结论与人工决策

- **Foundation status**: **`ACCEPTED`**（P1 必需项 `P1-R0` ~ `P1-R6` 经最终代码提交 `5477853e` 独立复测与 `verify-requirements` 全套核验后由项目负责人正式接受，授权通过 `ff-only` 合入本地 `main` 暂不推送远端）。
- **Research probe status**:
  - `P0-DT`: **`NOT_RUN / BLOCKED`**（主机无 `Ascend950DT` 设备；PR 永不替代 DT）。
  - `MULTI-CARD-LIVE`: **`NOT_RUN / BLOCKED`**（P1 验收期间 `npu:1/2` 处于 `Alarm`，仅 `npu:0` 可用）。
  - `MK2`: **`ACCEPTED`**（独立研究报告与 13 组实机数据见 `docs/MK2_review.md`，不阻塞 P1）。
- **Independent reviewer status**:
  - M1–M3 阶段已通过 Challenger & Auditor 审阅与前置 AgentGates 门禁（`f72e0a71`, `082d2aeb`, `985d9d88`）；
  - **`P1-R6`（最终测试代码 Revision `5477853e` 独立复测）**: **`PASS`** — Independent Reviewer 已完成 `ail-npu-cpu`（`f9900ff4`）、`ail-npu-gdn`（`088011ca`）、`ail-npu-megakernel`（`ea71cdea`）及 `ail-npu-e2e`（`56c38f99`），全部通过 `agent-gates verify-requirements --workspace ail --adapter ail-npu`（`satisfied=true`），均绑定 `AgentGates` `dd689d6b`（`manifest.json` SHA-256 `40e62267c12743dadbf701ad28658bbee4e60176a53998a9c3b402e4f4263bee`）。
- **Human acceptance: `ACCEPTED`（2026-12-03；合入本地 `main` 完成 P1 收口，下一步进入 P2 规划评估与 MK3 研究规划）**
