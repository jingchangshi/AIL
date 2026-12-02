# Milestone review receipt / 四联审阅回执 — AIL v0.4 P0

> **Status note（验收状态）**: `R5` Independent Review & clean-revision Card 2 rerun (`teamwork_reviewer_m4_2`, `$AIL_EVIDENCE_DIR/r5/`) **`PASSED`** (`APPROVE`) on integrated code commit `3b15bfc` / pre-`R5` receipt revision `6a8eea3`（由 `648dc0c` 绑定回执）。项目负责人已正式 **`ACCEPTED`** AIL v0.4 P0 基础功能成果（`feat/p0-foundation` @ `648dc0c`）；`P0-DT` 维持 **`NOT_RUN / BLOCKED`** 原始记录且不阻塞后续研发。本阶段不启动 P1 或 MK2 功能实现。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: AIL v0.4 P0 Foundation (`R0–R5`) and minimal research probes (`P0-DT`, `P0-MK0`, `P0-MK1`, `P0-GDN`) per `P0_TEAMWORK.md`.
- **Base commit (`main`)**: `c50eb3c6a8c608dba774c02a7b3c46ba8630a9fa` (unmodified v0.4 bootstrap repository).
- **Verified integrated code commit (`feat/p0-foundation`)**: `3b15bfcc595e5ccc4cbc14ff01d9f1a71daf96bd` (`3b15bfc`).
- **Pre-`R5` receipt revision verified by `R5`**: `6a8eea3e642e03494ef25b944aadc4a8bbd4b91b` (`6a8eea3`). Per `P0_TEAMWORK.md §5`, this final `docs:` commit on `feat/p0-foundation` above `6a8eea3` binds the `R5` Card 2 rerun results (`$AIL_EVIDENCE_DIR/r5/`) to `docs/P0_review.md`.
- **Branch and worktrees (sanitized)**:
  - Milestone integration branch: `feat/p0-foundation` in primary repository `AIL`
  - Linked worktrees (disjoint branch isolation):
    - `AIL-wt-m0` (`feat/p0-m0` @ `1f629004b2f6a011ebc86bc7751f8877a063ee2c`)
    - `AIL-wt-m1` (`feat/p0-compute` @ `ed466aff84265db1455f13f0ef57408d0ec16fcd`)
    - `AIL-wt-m2` (`feat/p0-megakernel` @ `7da9b460b0a8d7ae6861b0cd5e7dd571d185cd39`)
    - `AIL-wt-m3` (`feat/p0-gdn` @ `ad81560a1185599339762d8391981f2fd4d43df6`)
    - `AIL-wt-e2e` (`feat/p0-e2e` @ `7a9c87b9f63a22056ecea02548d5a8066a8f8f2c`)

### Agent Roles and Exclusive File Ownership

| Role / Track | Branch / Worktree | Exclusive Paths |
|---|---|---|
| Coordinator / M0 (`R0`, `P0-DT`, `T0` contracts) | `feat/p0-m0` (`AIL-wt-m0`) | `.gitignore`, `Makefile`, `README.md`, `pyproject.toml`, `upstream.lock`, `configs/{p0_default.toml,p0_local.example.toml}`, `runners/{__init__.py,cli.py,config.py,doctor.py}`, `ail/__init__.py`, `ail/contracts/{__init__.py,backend.py,errors.py}`, `tests/unit/test_contracts.py` |
| Worker B / M1 (`R1–R4` compute & residency) | `feat/p0-compute` (`AIL-wt-m1`) | `ail/backends/__init__.py`, `ail/backends/pypto/{__init__.py,backend.py,dtypes.py,handles.py,kernels.py}`, `tests/foundation/{conftest.py,test_backend_contracts.py,test_r1_add.py,test_r2_bf16_gemm.py,test_r3_cube_vector.py,test_r4_residency.py}` |
| Worker C / M2 (`P0-MK0`, `P0-MK1`) | `feat/p0-megakernel` (`AIL-wt-m2`) | `experiments/megakernel/{__init__.py,spec.py,dep_analysis.py,mk0_inspect.py,programs.py,timing.py,run_mk1.py}`, `tests/probes/test_mk0_mk1.py` |
| Worker D / M3 (`P0-GDN`) | `feat/p0-gdn` (`AIL-wt-m3`) | `experiments/gdn/{__init__.py,oracle.py,probe.py,run_gdn.py}`, `tests/probes/test_gdn.py` |
| E2E Testing Track (4-tier opaque-box suite) | `feat/p0-e2e` (`AIL-wt-e2e`) | `tests/e2e/{conftest.py,test_contracts_and_oracles_e2e.py,test_probes_mk_and_gdn.py,test_r0_env_and_cli.py,test_r1_add.py,test_r2_bf16_gemm.py,test_r3_composite_cube_vector.py,test_r4_residency_and_lifecycle.py}` |
| Coordinator / M4 Integration, Tier-5 & Receipt | `feat/p0-foundation` (`AIL`) | Integration merges (`4118217`, `b12062d`, `b14ccc3`, `173c22d`), integration/Tier-5 fixes (`90c300e`..`3b15bfc`), and `docs/P0_review.md` |

### Commit Log (`main..3b15bfc`, 25 commits)

- `b7bb1d8` — `feat: add AIL contracts and unit tests`
- `4bef1b4` — `chore: add M0 build, config, runner entrypoints, and upstream.lock`
- `1f62900` — `fix: harden doctor, config, cli, and Makefile env handling`
- `ec85355` — `feat: add PyPTOBackend and R1-R4 kernels`
- `0078153` — `test: add M1 CPU contract and Card 2 NPU R1-R4 tests`
- `a45de2f` — `fix: harden PyPTOBackend shape, handle identity, host array, and reset validation`
- `4c85ee8` — `test: add CPU regression tests for M1 contract and edge-case fixes`
- `3cf94f0` — `fix: fix PassContext runtime mapping and validate scalar BufferHandle and aliased outputs`
- `ed466af` — `test: add CPU regression tests for percounter/HBG compile, scalar BufferHandle, and aliased outputs`
- `df311d7` — `feat: add P0-MK0/MK1 megakernel oracle, probes, and CPU tests`
- `7da9b46` — `fix: fix tiled strides, DFX RunConfig path, and subprocess isolation for Card 2`
- `3435b45` — `feat: add P0-GDN independent oracle, PyPTO probe, and CLI entrypoint`
- `cf24659` — `test: add CPU and guarded NPU probes for P0-GDN`
- `ad81560` — `test: verify low-decay final_state and short_conv nonzero contrast on Card 2`
- `7a9c87b` — `test: add 4-tier opaque-box E2E test suite for P0`
- `4118217` — `merge: integrate M1 compute and resident state (feat/p0-compute)`
- `b12062d` — `merge: integrate M2 megakernel probes (feat/p0-megakernel)`
- `b14ccc3` — `merge: integrate M3 GDN probe (feat/p0-gdn)`
- `173c22d` — `merge: integrate E2E opaque-box test suite (feat/p0-e2e)`
- `90c300e` — `fix: decouple eager_assemble=False runtime lookup and fix MK dep_analysis/spec guards`
- `5f724fb` — `test: align E2E lifecycle/MK1 tests with Simpler invariants and add MK/CPU unit tests`
- `2472da0` — `fix: validate scalar/dynamic args and positional Out mapping in PyPTOBackend.run`
- `7ebf662` — `test: add Tier 5 regression tests for scalar validation, Out mapping, and GDN guards`
- `8ddfb99` — `fix: validate return_types and static Out shapes for return-style PyPTOBackend.run`
- `3b15bfc` — `test: add CPU regression tests for void @pl.program and dynamic-Out return-style rejection`

### Changed Interfaces (`ail/contracts/` and `ail/backends/pypto/`)

- `ail/contracts/errors.py`: `AILError`, `BackendError`, `CompilationError`, `UnsupportedShapeError`, `InvalidBufferHandleError`, `DevicePoisonedError`.
- `ail/contracts/backend.py`: `BackendTarget`, `ProgramSpec`, `BufferSpec`, `BufferHandle` (Protocol), `CompiledProgramHandle` (Protocol), `ProfileTrace`, `ExecutionResult`, `BackendStats`, and `DeviceBackend` (Protocol: `compile`, `register`, `unregister`, `alloc_buffer`, `free_buffer`, `copy_h2d`, `copy_d2h`, `reset_buffer`, `run`, `stats`, `close`). Zero `pypto` or `DeviceTensor` imports (TLA `T0` extension boundary preserved without implementing `ail/backends/tla/`).
- `ail/backends/pypto/`: `PyPTOBackend` implementing `DeviceBackend`; opaque `PyPTOBufferHandle` and `PyPTOCompiledProgramHandle` in `handles.py`; dtype/shape/metrics helpers in `dtypes.py` (`normalize_dtype_name`, `validate_bf16_gemm_shapes`, `compute_numeric_metrics`, etc.); P0 kernels and independent CPU golden oracles in `kernels.py`.

### Scope Deviations, Upstream Patches, License, and Uncommitted Items

- **Scope deviations**: None beyond `P0_TEAMWORK.md`. No full models, Serving, Continuous Batching, Hybrid Cache, automatic Megakernel Compiler/Pass, multi-model collaboration, MXFP8 optimization, CUDA backend, TLA runtime, or Modal compute (`$0`) were implemented. `P0-DT` is `NOT_RUN / BLOCKED` because the host has `3` `Ascend950PR` cards and `0` `Ascend950DT` devices (`Ascend950PR` is never substituted for `Ascend950DT`).
- **Upstream pins and patches** (recorded in `upstream.lock`, installed under `$AIL_DEPS_DIR` and `$AIL_VENV`):
  - `hw-native-sys/pypto` @ `79e2fb55b3d9b228b699f51acd5ea78219e7d674` (`dirty = false`, patches: none; license: CANN Open Software License Agreement Version 2.0).
  - `hw-native-sys/simpler` (`pypto/runtime` submodule) @ `dcb6a367f1783d8582e182fa4374b820e5039b73` (`dirty = true`; license: CANN Open Software License Agreement Version 2.0). **Patch**: 1-line CANN 9.3.0 (`V100R001C13B066`) compatibility fix in `src/a5/platform/onboard/host/ccu_domain_registration_hcomm.cpp:29` replacing `namespace ccu = AscendC::ccu;` with `namespace ccu = hcomm::ccu;` to match CANN `include/hcomm/ccu/ccu_primitives.hpp` (archived at `$AIL_EVIDENCE_DIR/r0/simpler_cann930_ccu_namespace.patch`).
  - `hw-native-sys/pto-isa` @ `45435c0624c1d0d056bf38aa60d4f56dc0ef3b6b` (`dirty = false`, patches: none; license: CANN Open Software License Agreement Version 2.0; `pto_isa_build.json` sha256 `27578f3e401e220191b36e2356e25cf37c580183b58b115c1e9abff18cf80f11`).
  - `hw-native-sys/PTOAS` `v0.79` (`7cd970b79963e051f35f6180b76f0350ffa64695`, `ptoas-0.79-cp312-cp312-manylinux_2_34_x86_64.whl`, sha256 `b8b805b181b03c744709e592c8f42f91e531501779caba8edba70c8e8292e958`; source header license: CANN Open Software License Agreement Version 2.0; pyproject metadata: Apache-2.0; root LICENSE file: `ABSENT`). Installed via `$AIL_VENV` / `PTOAS_ROOT` because CANN-bundled `ptoas 0.76` is incompatible.
  - `hw-native-sys/pypto-lib` @ `c8a48d1240f1dfde6d65f1079a1aad59e725b408` (`dirty = false`, source-only via `PYTHONPATH`; source headers: CANN Open Software License Agreement Version 2.0; root LICENSE file: `ABSENT`).
- **Uncommitted files**: `?? build_output/` in `AIL` (local JIT compilation scratch cache; zero uncommitted source, config, or test files).

---

## 2. Design and invariants / 设计与不变量

### Actual Execution Path

`caller` -> `ail.backends.pypto.PyPTOBackend.run` -> `pypto.runtime.RegistrationHandle / ChipWorker._dispatch` -> `simpler.worker.Worker.run` -> `_task_interface.ChipWorker._submit_chip_run_direct` -> `DeviceRunnerBase::launch_execution` (`a5/platform/onboard/host/device_runner.cpp`) -> **Ascend 950 PR Card 2** (`ASCEND_RT_VISIBLE_DEVICES=2`, logical `device_id=0`).

### Dependency Direction, Data Ownership, and Reachable Consumers

- **Directed dependency graph** (`docs/architecture.md §3.3`, `.agents/rules/00-engineering.md`):
  - `ail/contracts/` (backend-neutral contracts & error hierarchy; zero `pypto` or `DeviceTensor` imports)
  - `<- ail/backends/pypto/` (sole active P0 compute backend; owns `ChipWorker`, `RegistrationHandle`, and `DeviceTensor` strictly inside private `_BufferRecord` / `_ProgramRecord`)
  - `<- runners/` & `tests/{unit,foundation,e2e}/`
  - `experiments/megakernel/` and `experiments/gdn/` depend only on `ail/contracts/`, `runners/config.py`, and pinned `pypto` / `simpler` / `pypto-lib`, strictly isolated from `R0–R5` pass/fail acceptance.
- **Reachable consumers for every new module**:
  - `ail/contracts/{backend.py,errors.py}`: imported by `ail/backends/pypto/*`, `experiments/megakernel/timing.py`, `experiments/gdn/{oracle.py,probe.py}`, `tests/{unit,foundation,e2e}/*`.
  - `ail/backends/pypto/{backend.py,dtypes.py,handles.py,kernels.py}`: re-exported by `ail/backends/__init__.py` and `ail/backends/pypto/__init__.py`, exercised by `tests/foundation/*` (`make test-cpu`, `make test-npu`) and resolved via `DeviceBackend` in `tests/e2e/*`.
  - `runners/{config.py,doctor.py,cli.py}`: invoked by `Makefile` (`doctor`), `pyproject.toml` console scripts (`ail-doctor`, `ail-cli`), `experiments/{megakernel,gdn}`, and `tests/{unit,foundation,probes,e2e}/*`.
  - `experiments/megakernel/{spec,dep_analysis,mk0_inspect,programs,timing,run_mk1}.py`: invoked by `Makefile` (`bench-mk`), `python -m experiments.megakernel.run_mk1`, `tests/probes/test_mk0_mk1.py`, and `tests/e2e/test_probes_mk_and_gdn.py`.
  - `experiments/gdn/{oracle,probe,run_gdn}.py`: invoked by `python -m experiments.gdn.run_gdn`, `tests/probes/test_gdn.py`, and `tests/e2e/test_probes_mk_and_gdn.py`.

### State Lifecycle, Synchronization, Error Behavior, and Scope vs Task DAG

- **Resident buffer ownership & ABA safety**: `alloc_buffer()` calls `ChipWorker.alloc_tensor()` and returns an opaque frozen `PyPTOBufferHandle` stamped with `_owner_id = self._backend_id` and a monotonically increasing `handle_id`. `_BufferRecord` owns the underlying `DeviceTensor`; `PyPTOBufferHandle` holds zero pointers. `free_buffer()` calls `free_tensor()`, marks `rec.valid = False`, and removes the entry from `_live_buffers`. `_require_live_buffer()` rejects freed handles, ABA-stale handles, raw `DeviceTensor` objects (`_is_raw_device_tensor()`), and foreign backend handles (`_owner_id != self._backend_id`) with `InvalidBufferHandleError` on the host before any device dispatch.
- **Pre-dispatch argument & return-style validation**: Before invoking `RegistrationHandle` or `ChipWorker.run()`, `PyPTOBackend.run()` validates parameter counts, positional `Out` vs non-`Out` mapping (`_is_pure_out_param`), scalar argument types/integer bounds/float finiteness against `pypto.ir.param_info._DATATYPE_TO_CTYPE` (`_validate_scalar_arg`), dynamic-dim `HostArray` rank and static extents, output writeability/non-0-stride/non-overlapping strides/`requires_grad=False`, and return-style preconditions (`rec.has_return` from `compiled._get_metadata()`, positive static `Out` shapes, and `_can_auto_allocate_out_dtype`). Invalid calls raise `UnsupportedShapeError` pre-dispatch without poisoning the worker.
- **Post-failure poisoning & Simpler lifecycle invariants**: Any runtime exception inside `RegistrationHandle(...)` or `ChipWorker.run(...)` calls `self._poison(exc)`, setting `_poisoned = True`, invalidating all `_live_buffers`, marking registration handles closed, and causing all subsequent operations (`compile`, `register`, `alloc_buffer`, `free_buffer`, `copy_h2d`, `copy_d2h`, `reset_buffer`, `run`) to raise `DevicePoisonedError`. `close()` invokes `ChipWorker.close()` (`force_reset_device()`). Because `simpler` allows at most one `ChipWorker` per `(pid, device_id)` and an unresolved post-fault context records `TeardownProof::Unresolved` for the remainder of the process, callers must `close()` before opening a second backend on the same `(pid, device_id)` and isolate deliberate fault-injection tests in a child process before parent Card 2 recovery.
- **Compile-time Task Scope vs Runtime Task DAG**:
  - *Compile-time Task Scope* (`ScopeMode::AUTO` vs `ScopeMode::MANUAL`): In `AUTO` (default), `pypto` emits `SIMPLER_SCOPE(...)` with automatic creator retention and `ChipTensorMap` lookup/insert. In `MANUAL` (`with pl.manual_scope():`), creator retention and `ChipTensorMap` lookup/insert are disabled (`SIMPLER_SCOPE(ScopeMode::MANUAL)`), requiring explicit task submission and dependency lists (`pl.submit(..., deps=...)`, lowered to `.set_dependencies(...)` in emitted `orchestration/*.cpp`).
  - *Runtime Task DAG* (`tensormap_and_ringbuffer` vs `percounter` vs `host_build_graph`): `tensormap_and_ringbuffer` (`RuntimeKind.TENSORMAP_AND_RINGBUFFER`) performs AICPU orchestration using `ChipTensorMap` 3-level overlap checks (RAW/WAR/WAW) and AICPU schedulers dispatching to polling AICores (`aicpu_dlopen_count=1`, `host_dlopen_count=0`). `percounter` (`RuntimeKind.HOST_BUILD_GRAPH`) performs host orchestration with a static PGO calendar executed by AICore `percounter_calendar_loop` + SRAM `CntNotify` (`host_dlopen_count=1`, `aicpu_dlopen_count=0`). `host_build_graph` (`RuntimeKind.HOST_BUILD_GRAPH_EXPERIMENTAL`) performs host orchestration + dynamic ready-queue AICore Resident Scheduler (`simpler::hbg::resident::run`) (`host_dlopen_count=1`, `aicpu_dlopen_count=0`).

### Independent Review & Tier-5 Adversarial Findings and Resolutions

- **Phase 1 E2E & M2 Integration Fixes (`90c300e`, `5f724fb`)**:
  1. `[High]` `PyPTOBackend.compile(..., eager_assemble=False)` previously accessed `compiled.runtime_name` triggering `_ensure_runtime_loaded()` / `ASCEND_HOME_PATH` on CPU; resolved via `_read_compiled_runtime_name()` parsing `<compile_dir>/kernel_config.py`.
  2. `[Medium]` `experiments/megakernel/dep_analysis.py:390,398` had swapped `check_tensor_region_overlap` arguments relative to Simpler `tensormap.h`; resolved and covered by `test_dep_analysis_asymmetric_inout_covered_retirement`.
  3. `[Low]` `MK1ProblemSpec.input_scale` lacked `bool`/`math.isfinite` guard; resolved in `experiments/megakernel/spec.py`.
  4. `[E2E Alignment]` Aligned `tests/e2e/` lifecycle tests (`test_t2_r1_05`, `test_t2_r4_04`, `test_t2_r4_05`, `test_t3_r4_x_t0`, `test_t4_s4`) with Simpler's single-`ChipWorker` and `TeardownProof::Unresolved` invariants, and replaced the nondeterministic `prog_unordered` race check in `test_t2_mk1_03` with deterministic `dep_analysis.verify_dag_synchronization` missing-RAW edge detection. All `118/118` E2E tests subsequently passed on Card 2 (`5f724fb`).
- **Phase 2 Tier-5 Challenger Cycle 1 (`2472da0`, `7ebf662`)**:
  1. `[High]` Invalid Python scalars and negative-dim `HostArray` args previously raised `TypeError`/`ValueError` inside `_coerce_args` under `try: registration_handle(...)`, falsely poisoning the worker; fixed with pre-dispatch `_validate_scalar_arg()` and rank/extent checks raising `UnsupportedShapeError`.
  2. `[Medium]` `PyPTOBackend.run(..., outputs=[...])` concatenated `inputs + outputs`, breaking non-trailing `Out` signatures (`timeout_fault_kernel(a, out, n_iters)`); fixed via `_is_pure_out_param()` positional mapping.
  3. `[Low]` Cleaned up owned `mkdtemp` compile root on failed `__init__` and added `diff_thd`/`g_scale` validation guards in `experiments/gdn/{oracle,probe}.py`.
- **Phase 2 Tier-5 Challenger Cycle 2 (`8ddfb99`, `3b15bfc`)**:
  1. `[High/Medium]` `PyPTOBackend.compile()` previously discarded `return_types` from `compiled._get_metadata()`, permitting void `@pl.program`s (`return_types == []`), dynamic-`Out` shapes (`-1`), and unmapped `Out` dtypes (`hf8`) to enter `return_style = True` and trigger false worker poisoning; fixed by recording `has_return = bool(ret_types)` in `_ProgramRecord` and pre-validating `rec.has_return`, positive static `Out` shapes, and `_can_auto_allocate_out_dtype(out_dtype)`.
  2. Re-verified by `teamwork_challenger_m4_3` at `3b15bfc` with verdict **`NO_GAPS`** (`0` blocking P0 defects remaining).
- **Non-blocking observations**:
  - `teamwork_challenger_m1_3` noted 2 conservative `UnsupportedShapeError` rejections on `Out`/`InOut` views (`arr[None, :]` where `0 in strides`, and non-monotonic 3D/4D `as_strided` views).
  - `teamwork_reviewer_m2_1` noted `NormalAutoTiledProgram` uses `pl.tensor.create` + `pl.tensor.assemble` per-tile intermediates while `ManualFineProgram` writes caller `z`/`s` directly.
  - `teamwork_challenger_m3_1` & `teamwork_reviewer_m3_1` noted minor `experiments/gdn/` out-of-contract defensive items (`shape["g_scale"]` key parity between `compile_only` and `onboard`, `bool` elements in `starts`/`state_rows`, analytical `copy_bytes` vs `golden.run`).

---

## 3. Reproduction and evidence / 复现与证据

### Summary Matrix

| Case ID | Class | Target | Revision | Command / raw evidence | Outcome | Numeric result / reason |
|---|---|---|---|---|---|---|
| `R0` | required | Host + PR Card 2 | `6a8eea3` (code `3b15bfc`) | `make doctor AIL_STRICT_NPU=1`; `$AIL_EVIDENCE_DIR/r5/doctor.log`, `$AIL_EVIDENCE_DIR/r0/{doctor_latest.json,import_pin_check.log,pypto_hello_world.log,simpler_vector_example.log}` | `PASS` | Python 3.12.3 isolated (`PYTHONNOUSERSITE=1`), `ptoas 0.79`, `simpler@dcb6a367`, `pypto@79e2fb55`, `pto_isa@45435c06`, `pypto_lib@c8a48d12`, Card 2 `OK` (`2026-12-01T21:01:15Z`) |
| `R1` | required | PR Card 2 | `6a8eea3` (code `3b15bfc`) | `make test-npu` (`tests/foundation/test_r1_add.py`); `$AIL_EVIDENCE_DIR/r5/test_npu.log`, `$AIL_EVIDENCE_DIR/r1_r4/r1_add.json` | `PASS` | `(128, 128)` `fp32`, `seed=101`, `rtol=atol=1e-5`, `max_abs_err=0.0`, `rel_l2_err=0.0`, resident `copy_bytes_h2d=0, copy_bytes_d2h=0`, `exit=0` |
| `R2` | required | PR Card 2 | `6a8eea3` (code `3b15bfc`) | `make test-npu` (`tests/foundation/test_r2_bf16_gemm.py`); `$AIL_EVIDENCE_DIR/r5/test_npu.log`, `$AIL_EVIDENCE_DIR/r1_r4/r2_bf16_gemm.json` | `PASS` | Aligned `(128,128,128)` `seed=202`: `max_abs=2.384e-7`, `max_rel=4.065e-3`; Boundary `(17,128,24)` `seed=203` (`[32,32]` box): `max_abs=0.0`; `5` out-of-contract rejections; `rtol=atol=2e-2`, `exit=0` |
| `R3` | required | PR Card 2 | `6a8eea3` (code `3b15bfc`) | `make test-npu` (`tests/foundation/test_r3_cube_vector.py`); `$AIL_EVIDENCE_DIR/r5/test_npu.log`, `$AIL_EVIDENCE_DIR/r1_r4/r3_cube_vector.json` | `PASS` | `(64,64,64)` `bf16`->`fp32` Cube matmul + Vector bias+ReLU, `seed=303`, `max_abs=2.384e-7`, `max_rel=2.249e-5`, `rel_l2=5.082e-8`, `has_cube=true, has_vector=true`, `exit=0` |
| `R4` | required | PR Card 2 | `6a8eea3` (code `3b15bfc`) | `make test-npu` (`tests/foundation/test_r4_residency.py`); `$AIL_EVIDENCE_DIR/r5/test_npu.log`, `$AIL_EVIDENCE_DIR/r1_r4/r4_residency.json` | `PASS` | `aicpu_dlopen_count`: `0->1` after `register`, constant `1` across 5 loops; `loop_h2d_count_delta=0, loop_d2h_count_delta=0`; nonzero state `max_abs=0.0`; 2-slot isolation, `reset_buffer`, host handle rejection, fault `507018` poisoning & Card 2 recovery all `PASS` (`5 passed, 15 deselected in 63.37s`) |
| `E2E` (Tiers 1–4) | required (integration) | Host + PR Card 2 | `6a8eea3` (code `3b15bfc`) | `pytest tests/e2e -v` (CANN 9.3.0 + anti-shadowing); `$AIL_EVIDENCE_DIR/r5/e2e_full.log` | `PASS` | `118/118 PASSED` (`0` failed, `0` skipped) in `636.63s` |
| `CPU Tier-5` / `test-cpu` | required | Host CPU | `6a8eea3` (code `3b15bfc`) | `make test-cpu` (bare CPU, `ASCEND_RT_VISIBLE_DEVICES="" AIL_CANN_SETUP=""`), plus Tier-5 `tests/probes/ -m cpu`, `tests/e2e -m "not npu"`, `make bench-mk`; `$AIL_EVIDENCE_DIR/r5/test_cpu.log` | `PASS` | `make test-cpu`: `29 passed, 5 deselected in 0.79s` (plus Tier-5 `22 passed` + `51 passed` + `9 passed, 1 skipped` + `doctor` exit `0`; Challenger `NO_GAPS`) |
| `R5` | required | Host + PR Card 2 | `6a8eea3` (code `3b15bfc`) + final `docs:` commit | `make test-cpu`, `make doctor AIL_STRICT_NPU=1`, `make test-npu`, `pytest tests/e2e -v`, `make bench-mk`, `python -m experiments.gdn.run_gdn --mode npu --with-conv --record-a5-gaps`, `pytest tests/probes/test_gdn.py -v`; `$AIL_EVIDENCE_DIR/r5/{test_cpu,doctor,test_npu,e2e_full,bench_mk,gdn_cli,gdn_pytest}.log` | `PASS` | `teamwork_reviewer_m4_2` clean-revision `APPROVE`: CPU `29/29`, Doctor `4/4` (`P0-DT` `NOT_RUN / BLOCKED`), NPU `5/5`, E2E `118/118`, MK `10/10` (`15/15`), GDN `6/6` + `18/18`; Card 2 post-run `0` processes |
| `P0-DT` | probe | Ascend950DT | `6a8eea3` (code `3b15bfc`) | `make doctor AIL_STRICT_NPU=1` / `python -m runners.cli check-dt`; `$AIL_EVIDENCE_DIR/r5/doctor.log`, `$AIL_EVIDENCE_DIR/r0/{doctor_latest.json,dt_check.log}` | `NOT_RUN / BLOCKED` | Host has `3` `Ascend950PR` and `0` `Ascend950DT` devices; PR never substituted for DT |
| `P0-MK0` | probe | PR Card 2 | `6a8eea3` (code `3b15bfc`) | `make bench-mk` / `experiments.megakernel.mk0_inspect`; `$AIL_EVIDENCE_DIR/r5/bench_mk.log`, `$AIL_EVIDENCE_DIR/mk/{mk1_report.json,dfx/}` | `PASS` | All 3 A5 runtimes inspected & executed on Card 2 (`10 passed in 221.32s`); `tensormap_and_ringbuffer` `aicore_wall_us=NOT_RUN` (by design), `percounter` `pmu.csv=NOT_RUN` (no AICore PMU hook), `host_build_graph` emits `deps.json`, swimlane, `pmu.csv`, `aicore_wall_us` |
| `P0-MK1` | probe | PR Card 2 | `6a8eea3` (code `3b15bfc`) | `make bench-mk`; `$AIL_EVIDENCE_DIR/r5/bench_mk.log`, `$AIL_EVIDENCE_DIR/mk/{mk1_report.json,mk1_summary.md,strace/,dfx/}` | `PASS` | `15/15` `(runtime, variant)` cases `PASS` (`M=K=N=256`, `TILE=64`, `seed=20261201`, `warmup=5`, `rounds=20`): `max_abs_err=2.441e-04`, `0/65536` mismatches, `steady_state_copy_bytes_h2d=0, d2h=0` |
| `P0-GDN` | probe | PR Card 2 | `6a8eea3` (code `3b15bfc`) | `python -m experiments.gdn.run_gdn --mode npu --with-conv --record-a5-gaps` & `pytest tests/probes/test_gdn.py -v`; `$AIL_EVIDENCE_DIR/r5/{gdn_cli,gdn_pytest}.log`, `$AIL_EVIDENCE_DIR/gdn/{p0_gdn_latest.json,a5_compile_gaps.json}` | `PASS` | `6/6` NPU CLI cases + `18/18` pytest pass (`chunk_h` `FP16_io_FP32_state` + `short_conv` `BF16_io_FP32_weight`, `synthetic_random`); `4` upstream A5 blockers in `pypto-lib` recorded (`gdn_layer`, `out_proj`, `in_proj_qkv`, `T=1` decode) |

### Environment, Versions, and Hardware Inventory

- **Host**: Ubuntu 24.04.5 LTS (`x86_64`), glibc `2.39`, GCC `13.3.0`, CMake `4.4.2` (venv) / `3.28.3` (system).
- **NPU / Driver / CANN**: `Ascend950PR` (`9579`, board `A310-50-C00MM304A1`), Driver `25.7.rc1`, `ascend_hal` `7.35.23`, CANN `9.3.0` (`V100R001C13B066`, `25.7.rc1`, sourced via `$AIL_CANN_SETUP`). Physical cards: Card 0 (`Alarm` + external workload, untouched), Card 1 (`Alarm`, untouched), **Card 2 (`Health: OK`, `131072 MB` HBM, sole authorized card via `ASCEND_RT_VISIBLE_DEVICES=2`, logical `device_id=0`)**. `0` `Ascend950DT` cards.
- **Python Environment (`PYTHONNOUSERSITE=1`)**: `$AIL_PYTHON` (`Python 3.12.3` in `$AIL_VENV`), `torch 2.10.0+cpu`, `numpy 2.5.5`, `pytest 9.1.1`, `nanobind 2.15.0`, `cloudpickle 3.1.3`, `safetensors 0.8.0`.
- **Anti-shadowing rule**: `Makefile` (`RUN_WITH_ENV`) sources `$AIL_CANN_SETUP` first and then prepends `$AIL_VENV/bin` to `PATH` and `.:$AIL_VENV/lib/python3.12/site-packages` to `PYTHONPATH` so CANN's bundled `pypto 0.3.0` / `ptoas 0.76` do not shadow `hw-native-sys/pypto` and `ptoas 0.79`.

### Foundation (`R1–R4`) Evidence Details (`$AIL_EVIDENCE_DIR/r1_r4/`)

- **`R1` (`r1_add.json`)**: `vec_add` `(128, 128)`, `fp32`, `seed=101`, `rtol=1e-5, atol=1e-5`, compiled path `a5/tensormap_and_ringbuffer` (`$AIL_EVIDENCE_DIR/build_output/r1_vec_add_128x128_fp32_30e30ca1`), `exit_status=0`. Host run: `host_time_ms=35.510`, `copy_bytes_h2d=131072`, `copy_bytes_d2h=65536`, `max_abs_err=0.0`, `max_rel_err=0.0`, `rel_l2_err=0.0`, `cosine_sim=0.9999999999999947`. Resident run: `host_time_ms=3.563`, `copy_bytes_h2d=0`, `copy_bytes_d2h=0`, `wire_tensor_cached=true`, `aicpu_dlopen_count=1`, `host_dlopen_count=0`, `max_abs_err=0.0`.
- **`R2` (`r2_bf16_gemm.json`)**: `pl.matmul(..., out_dtype=pl.FP32)` + `pl.cast(..., pl.BF16, mode="rint")` vs `(a.float() @ b.float()).to(torch.bfloat16)`, tolerance `rtol=0.02, atol=0.02` (`BF16 FIXPIPE RNE downcast`), `execution_path="a5/tensormap_and_ringbuffer"`, `exit_status=0`.
  - Aligned `(128, 128) @ (128, 128)`, `seed=202` (`r2_bf16_gemm_aligned_f52e604d`): `host_time_ms=35.904`, `max_abs_err=2.384185791015625e-07`, `max_rel_err=0.0040650406504065045`, `rel_l2_err=2.679509724707148e-09`, `cosine_sim=1.0000000000000002`.
  - In-contract boundary `(17, 128) @ (128, 24)`, `seed=203`, physical box `[32, 32]` (`valid_shape`/`set_validshape`, `r2_bf16_gemm_boundary_b982f660`): `host_time_ms=4.697`, `max_abs_err=0.0`, `max_rel_err=0.0`, `rel_l2_err=0.0`, `cosine_sim=1.0`.
  - Explicit `UnsupportedShapeError` rejections verified: `k_unaligned_20`, `aligned_kernel_non16_m17`, `n_equals_1` (`N >= 2` contract), `runtime_k_mismatch`, `runtime_dtype_mismatch`.
- **`R3` (`r3_cube_vector.json`)**: Single `CORE_GROUP` composite program (`pl.cross_core_slot(slot_num=1)` + `pl.matmul(..., FP32)` + `pl.split_aiv(2, UP_DOWN)` + `pl.aiv_shard` + bias `pl.add` + `pl.maximum(..., 0.0)`), `(64, 64, 64)`, `bf16` inputs, `fp32` bias/output, `seed=303`, `rtol=0.02, atol=0.02`, `r3_cube_vec_relu_64x64x64_3a4624b1`, `exit_status=0`. Measured: `host_time_ms=34.317`, `max_abs_err=2.384185791015625e-07`, `max_rel_err=2.24901043540842e-05`, `rel_l2_err=5.0815452948127415e-08`, `cosine_sim=0.9999999999999996`, `has_cube=true`, `has_vector=true` (`.pto` contains `@cube_vec_relu_aic` `pto.tmatmul`+`pto.tpush_to_aiv` and `@cube_vec_relu_aiv` `pto.tpop_from_aic`+`pto.tadd`+`pto.tmaxs`+`pto.tstore`).
- **`R4` (`r4_residency.json`)**: `aicpu_dlopen_count_before_register=0`, `after_register=1`, `after_loop=1` (5 loops), `host_dlopen_count=0`, `loop_h2d_count_delta=0`, `loop_d2h_count_delta=0`, `resident_data_ptrs_unique_sets=1`, `wire_tensor_ids_unique_sets=1`. Nonzero initial state `max_abs_err=0.0` (`cosine_sim=0.9999999999999962`), `two_slot_isolation="PASS"`, `reset_buffer="PASS"`, `host_handle_rejection="PASS"` (`InvalidBufferHandleError` for freed, raw, ABA-stale, foreign handles). Post-failure poisoning in isolated child subprocess (`timeout_fault_kernel` -> code `507018`): `poisoned_after_fault=true`, `preexisting_handles_invalidated=true`, all 6 post-fault ops raised `DevicePoisonedError`, `closed_cleanly=true`, and fresh `PyPTOBackend` `R1` recovery on Card 2 `post_reset_card2_recovery="PASS"`.

### `P0-MK0` / `P0-MK1` Evidence Details (`$AIL_EVIDENCE_DIR/mk/mk1_report.json`, `2026-12-01T21:17:16Z`)

- **Fixed Semantics & Oracle**: `Z = A @ B` (`BF16 x BF16 -> FP32`), `S = SiLU(Z)` (`FP32`), `Y = cast_bf16(Z * S)` (`BF16`), `M = K = N = 256`, `TILE = [64, 64]`, `seed = 20261201`, `input_scale = 0.25`, `warmup = 5`, `rounds = 20`, synchronized per-round via `[STRACE]`. All `15/15` cases: `status=PASS`, `max_abs_err=0.000244140625`, `max_rel_err=0.007246`, `mismatch_count=0/65536` (`ratio_atol=ratio_rtol=0.003`, `allclose_atol=allclose_rtol=0.02`), `steady_state_copy_bytes_h2d=0`, `steady_state_copy_bytes_d2h=0`.

| Runtime | Variant | Tasks (Launches) | Compile (ms) | Init (ms) | H2D / D2H (ms) | Host Med (IQR) (us) | Dev Med (IQR) (us) | AICore Med (IQR) (us) | `dlopen` (aicpu/host) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tensormap_and_ringbuffer` | `standalone` | 48 (3) | 373.940 | 1078.461 | 2.904 / 0.287 | 7095.6 (62.5) | 229.2 (10.6) | `NOT_RUN` | 3 / 0 |
| `tensormap_and_ringbuffer` | `normal_auto_coarse` | 3 (1) | 247.169 | 889.388 | 2.654 / 0.312 | 2455.3 (34.6) | 138.5 (3.7) | `NOT_RUN` | 1 / 0 |
| `tensormap_and_ringbuffer` | `normal_auto_tiled` | 48 (1) | 212.882 | 1855.215 | 2.015 / 0.292 | 2393.1 (44.2) | 137.0 (7.0) | `NOT_RUN` | 1 / 0 |
| `tensormap_and_ringbuffer` | `manual_coarse` | 3 (1) | 247.416 | 1835.600 | 1.735 / 0.289 | 2372.9 (24.6) | 135.9 (4.6) | `NOT_RUN` | 1 / 0 |
| `tensormap_and_ringbuffer` | `manual_fine` | 48 (1) | 261.122 | 1918.522 | 2.068 / 0.256 | 2367.0 (23.7) | 129.5 (7.3) | `NOT_RUN` | 1 / 0 |
| `percounter` | `standalone` | 48 (3) | 377.947 | 1721.846 | 1.732 / 0.107 | 833.4 (14.2) | 157.7 (4.2) | 11.4 (2.1) | 0 / 3 |
| `percounter` | `normal_auto_coarse` | 3 (1) | 223.580 | 1678.923 | 1.754 / 0.111 | 333.3 (12.8) | 112.7 (1.4) | 69.1 (0.1) | 0 / 1 |
| `percounter` | `normal_auto_tiled` | 48 (1) | 273.830 | 1728.367 | 2.105 / 0.108 | 333.6 (8.5) | 58.7 (1.6) | 9.4 (1.0) | 0 / 1 |
| `percounter` | `manual_coarse` | 3 (1) | 226.663 | 1744.980 | 1.715 / 0.109 | 339.1 (8.9) | 112.9 (2.1) | 68.9 (0.3) | 0 / 1 |
| `percounter` | `manual_fine` | 48 (1) | 269.416 | 1763.587 | 1.803 / 0.108 | 316.1 (8.0) | 58.6 (1.7) | 9.4 (2.0) | 0 / 1 |
| `host_build_graph` | `standalone` | 48 (3) | 375.798 | 1417.280 | 1.735 / 0.155 | 1126.6 (22.3) | 376.8 (9.8) | 118.3 (3.4) | 0 / 3 |
| `host_build_graph` | `normal_auto_coarse` | 3 (1) | 225.088 | 1380.565 | 2.261 / 0.172 | 367.7 (17.8) | 159.5 (14.2) | 84.1 (13.8) | 0 / 1 |
| `host_build_graph` | `normal_auto_tiled` | 48 (1) | 240.954 | 1791.236 | 1.907 / 0.184 | 423.9 (11.3) | 168.1 (4.6) | 88.8 (2.4) | 0 / 1 |
| `host_build_graph` | `manual_coarse` | 3 (1) | 250.833 | 1892.566 | 1.778 / 0.183 | 387.3 (13.9) | 151.8 (5.2) | 81.1 (6.3) | 0 / 1 |
| `host_build_graph` | `manual_fine` | 48 (1) | 224.899 | 1990.783 | 1.867 / 0.164 | 412.3 (17.6) | 168.8 (3.4) | 86.1 (2.3) | 0 / 1 |

- **DFX artifacts** (`$AIL_EVIDENCE_DIR/mk/dfx/`): `deps.json` and `merged_swimlane_*.json` collected for both `normal_auto_tiled` and `manual_fine` on all 3 runtimes; `pmu.csv` collected on `tensormap_and_ringbuffer` and `host_build_graph`, and marked `NOT_RUN` on `percounter` (no AICore PMU hook).

### `P0-GDN` Evidence Details (`$AIL_EVIDENCE_DIR/gdn/p0_gdn_latest.json` & `a5_compile_gaps.json`, `20261201T211851Z`)

- **Precision, Weights, and Isolation**: `weight_source = "synthetic_random"` (not Qwen3.8-27B weights). `chunk_h` uses `FP16_io_FP32_state` (no INT8); `short_conv` uses `BF16_io_FP32_weight` (no INT8). Runtime: `a5/tensormap_and_ringbuffer`, Card 2 (`device_id=0`). Unowned pool rows verified bit-exact untouched (`-1.0` for `chunk_h`, `-99.0` for `short_conv`).

| Case | Kernel / Precision | `host_time_ms` | Error Metrics vs Float64 Oracle | Nonzero State / History Check |
|---|---|---:|---|---|
| `chunk_h_T128_resume1_starts0` | `gdn_chunk_h_final_test` (`FP16_io_FP32_state`) | 15430.01 | `state`: frob `2.072e-4`, max_abs `3.050e-5`; `v_new`: frob `4.237e-5`; `final_state`: frob `1.272e-4` (`0` ratio_reldiff errs) | `nonzero_state_delta_max=0.097656`, `unowned_sentinel_ok=True` |
| `chunk_h_T256_resume1_starts0` | `gdn_chunk_h_final_test` (`FP16_io_FP32_state`) | 20208.76 | `state`: frob `2.402e-4`, max_abs `3.236e-4`; `v_new`: frob `4.346e-5`; `final_state`: frob `1.057e-4` (`0` ratio_reldiff errs) | `nonzero_state_delta_max=0.097656`, `unowned_sentinel_ok=True` |
| `chunk_h_T256_resume0_starts0` | `gdn_chunk_h_final_test` (`FP16_io_FP32_state`) | 7799.59 | `state`: frob `2.434e-4`, max_abs `3.236e-4`; `v_new`: frob `3.131e-5`; `final_state`: frob `1.057e-4` (`0` ratio_reldiff errs) | `resume=False` baseline, `unowned_sentinel_ok=True` |
| `chunk_h_T256_resume1_starts0_gscale0.001` | `gdn_chunk_h_final_test` (`FP16_io_FP32_state`) | 9169.53 | `state`: frob `3.299e-4`, max_abs `1.055e-3`; `v_new`: frob `2.233e-4`; `final_state`: frob `2.805e-4` (`0` ratio_reldiff errs) | `nonzero_final_state_delta_max=0.041214` (initial state propagates to exit), `unowned_sentinel_ok=True` |
| `chunk_h_T512_resume1_starts0_256` | `gdn_chunk_h_final_test` (`FP16_io_FP32_state`) | 7809.91 | `state`: frob `2.353e-4`, max_abs `3.236e-4`; `v_new`: frob `3.729e-5`; `final_state`: frob `1.201e-4` (`0` ratio_reldiff errs) | `starts=[0, 256]` multi-sequence, `unowned_sentinel_ok=True` |
| `short_conv_T256_C10240_resume1` | `short_conv+short_conv_state` (`BF16_io_FP32_weight`) | 17029.24 | `y`: frob `1.218e-5`, max_abs `3.906e-3`, `bf16_error_ratio=0.0`; `conv_state`: frob `0.0`, max_abs `0.0` | `nonzero_history_delta_first_tokens=2.22394`, `unowned_sentinel_ok=True` |

- **Exact 4 Upstream A5 Blockers (`$AIL_EVIDENCE_DIR/gdn/a5_compile_gaps.json`)**:
  1. `gdn_layer(T=512)` (`pypto-lib/models/qwen3_8_27b/chunk_o_pipe.py:130` -> `expand_mixed_kernel_pass.cpp:1746`): `ValueError: Direct C2V promotion cannot mix an automatic write phase with authored cross-core events; use explicit tile moves or explicit AIC/AIV kernels`.
  2. `out_proj(BF16, T=512)` (`pypto-lib/models/qwen3_8_27b/out_proj.py:66` -> `cross_core_pipe.cpp:480`): `ValueError: pl.cross_core_slot(local_slot_num=...) is only supported on A2/A3; omit local_slot_num on A5`.
  3. `in_proj_qkv(W8A8, T=512)` (`pypto-lib/models/qwen3_8_27b/a8w8_linear.py:104` -> `cross_core_pipe.cpp:480`): `ValueError: pl.cross_core_slot(local_slot_num=...) is only supported on A2/A3; omit local_slot_num on A5`.
  4. `decode_gdn_kernels(T=1)` (`pypto-lib/models/qwen3_8_27b/`): `MissingKernelImplementation: Zero PyPTO T=1 decode kernel files exist in pinned pypto-lib/models/qwen3_8_27b/`.

---

## 4. Conclusion and human decision / 结论与人工决策

- **Foundation status**: **`ACCEPTED`**（所有 `R0–R5` 基础项已在 Card 2 上通过独立复测：`3b15bfc` / `6a8eea3` / `648dc0c`，项目负责人已正式验收收口）。
- **Research probe status (strictly separated from `R0–R5`)**:
  - `P0-DT`: **`NOT_RUN / BLOCKED`** — host has `0` `Ascend950DT` devices (`3` `Ascend950PR`); PR is never substituted for DT.
  - `P0-MK0`: **`PASS`** — `tensormap_and_ringbuffer`, `percounter`, and `host_build_graph` sources, entrypoints, and real Card 2 DFX artifacts verified (`tensormap_and_ringbuffer` `aicore_wall_us` and `percounter` `pmu.csv` unavailable in upstream runtime -> `NOT_RUN`).
  - `P0-MK1`: **`PASS`** — `15/15` `(runtime, variant)` combinations match the CPU oracle (`0/65536` mismatches, `warmup=5, rounds=20`, zero steady-state H2D/D2H, separated timings); uninstrumented `aicore_wall_us` cells marked `NOT_RUN`.
  - `P0-GDN`: **`PASS`** — `6/6` Card 2 cases (`chunk_h` + `short_conv`) match the independent Float64 oracle with synthetic random weights and verified nonzero state/history propagation; `gdn_layer(T=512)`, `out_proj(BF16)`, `in_proj_qkv(W8A8)`, and `T=1` decode are upstream-blocked in pinned `pypto-lib@c8a48d12`.
- **Independent reviewer identity/role, reviewed revision, and rerun results**:
  - Prior milestone gate reviews passed (`teamwork_reviewer_m0_2`, `teamwork_reviewer_m1_3`, `teamwork_reviewer_m2_1`, `teamwork_reviewer_m3_1`, `reviewer_e2e_r2`), Phase 1 E2E (`118/118`) passed at `5f724fb`, and Phase 2 Tier-5 Challenger (`teamwork_challenger_m4_3`) returned `NO_GAPS` at `3b15bfc`.
  - **Final `R5` Independent Reviewer (`teamwork_reviewer_m4_2`) clean-revision diff inspection & Card 2 rerun (`$AIL_EVIDENCE_DIR/r5/`)**: **`PASS` (`APPROVE`)** on `6a8eea3` (code `3b15bfc`) — `test_cpu.log` (`29/29`), `doctor.log` (`4/4` PASS, `P0-DT` `NOT_RUN / BLOCKED`), `test_npu.log` (`5/5`), `e2e_full.log` (`118/118`), `bench_mk.log` (`10/10`, `15/15` MK1 cases), `gdn_cli.log` (`6/6` + `4` A5 gaps), `gdn_pytest.log` (`18/18`); Card 2 post-run `0` processes.
- **项目负责人验收决议（P0 Acceptance Closure — `ACCEPTED`）**:
  - **验收结论**: 正式 **`ACCEPTED`** AIL P0 基础功能成果（`feat/p0-foundation` @ `648dc0c`），保留全部原始测试证据及 `P0-DT` 的 `NOT_RUN` / `BLOCKED` 状态不变。
  - **设备定位**: 确认 **Ascend950 PR** 为主力研发与验收设备；**Ascend950 DT** 降为可选扩展验证目标，且不阻塞后续研发与验收（仍禁止以 PR 替代 DT）。
  - **Runtime 角色分工**:
    - `tensormap_and_ringbuffer`（`TMR`）：作为 P1 功能开发默认 Runtime（核子覆盖面最广）。
    - `percounter`：用于静态 Megakernel 性能研究。
    - `host_build_graph`（`HBG`）：用于动态 Resident Scheduler 研究。
  - **沟通规范**: 默认使用简体中文与项目负责人交流（常驻规则见 `.agents/rules/40-communication.md`），代码标识符/注释/Commit/原始日志保留英文并保留 `PASS`、`FAIL`、`NOT_RUN`、`BLOCKED`、`ACCEPTED` 等状态关键字。
  - **权重与后续范围边界**: 完整模型权重（如 Qwen3.8-27B）下载**仍未授权**；本验收收口不启动 P1 或 MK2 功能实现（先完成 P0.1 工程化迁移至 AgentGates）。
- **建议的后续最小范围（仅作记录，本阶段未实现）**:
  - *P0.1 工程迁移（当前收口后唯一前置工程任务）*: 将机器环境、构建测试、设备租约、健康监控与自动换卡迁移至外部 AgentGates `ail-npu` Adapter，仅在完成 P0.1 审阅并获批准后进入 P1/MK2。
  - *后续拟议最小 P1 / MK2 范围（未启动）*: 修复或绕行上游 `pypto-lib` A5 GDN 4 项阻塞；构建最小 P1 逻辑模型状态与单请求 prefill/decode runner（不含 Serving / Continuous Batching / Hybrid Cache）；开展 `MK2` 多算子常驻融合对比；处理非阻塞 P0 加固记录（`arr[None, :]` 0-stride 处理与 `experiments/gdn/` `g_scale`/`bool` 边界校验）。
- **Human acceptance: `ACCEPTED`**（基于 `feat/p0-foundation` @ `648dc0c`）
- **P0.1 工程迁移与主动探测收口交叉索引（仅作收口记录，不改变上述 P0 `ACCEPTED` 与 `P0-DT` `NOT_RUN / BLOCKED` 原始记录）**:
  - **代码基线与本地合入**：`AgentGates` `main` @ `a6c7a953fef74440a9af3c5a3aec0797e0fbe84a`（已合入 `ail-npu` Adapter、`run-pool` 源码锁定与工作树选择、两层主动设备探测 L0/L1、`probe-devices` CLI 及 12 项离线验收场景；另有共享 `deps:`/`venv:` 互斥锁修复位于 `AgentGates-wt-p0.1-locks` `feat/ail-shared-resource-locks` @ `041995f` 待合入）；`AIL` `feat/p0-foundation` @ `09249f299f2628670b1479f4f7fb7ad151fc7040`（`feat/p1-gdn-cpu` 基于其开启收口与 P1 CPU 研发），未推送远端。
  - **正式本地部署与设备边界**：`~/.config/agent-gates/config.toml` 已注册 `[adapters.ail-npu]`、`[adapters.ail-npu.probe]`（`torch-npu` + `bf16_gemm = true`）与 `[workspaces.ail]`（经人工批准后更新为 `allowed_npu_devices = [0, 1, 2]`, `default_npu_device = 0`，其他项目策略未改动），`device_lock_root = "/run/lock/agent-gates"`。
  - **P0.1 人工验收与补测结果**：
    - **软件工程部分**：项目负责人正式 **`ACCEPTED`** P0.1 软件工程实现、AgentGates 集成、自动换卡、主动设备探测设计与本地正式部署成果。
    - **真机补测与遗留状态**：`ail-npu-build` 缺失产物恢复（`rebuiltNow=true`, Receipt `24224f3990bb5fdca1b403a966395bef`）与缓存命中（`rebuiltNow=false`, Receipt `7610d5a8af5f98082985b04fc50e6644`）均 `PASS`；物理 Card 0 恢复空闲健康后，`probe-devices --active`（L0 `0.453s` + L1 `torch-npu` `5.521s`, Vector `fp32MaxAbsError=0.0`, BF16 GEMM `bf16GemmMaxAbsError=0.062202`）与正式 `make gate-device`（Receipt `4ae89b9f2dc7377f3f7d00869140a637`, `status=PASS`, `verification.satisfied=true`, `activeDeviceProbe=6.511s`, `deviceWindow.heldSeconds=72.213s`, 总耗时 `84.004s`）均在 Card 0 上 **`PASS`**。物理 Card 1 与 Card 2 仍处于 `Alarm`（`8C4BA00C`），因此 `MULTI-CARD-LIVE` 与 `P0-DT` 保持 **`NOT_RUN / BLOCKED`**。
