# Milestone review receipt / 四联审阅回执 — AIL v0.4 P2-PERF（`Qwen/Qwen3.8-27B` 端到端性能优化与三 Runtime 实证评测）

> **Status note（验收状态）**: **基础研发与三 Runtime 实测收口 `READY_FOR_REVIEW`；全量 `test_qwen3_8_full_a5.py` 严格双参考契约 `PARTIAL`（`9/10 PASS`，见 §3.4 与 §4）；Human acceptance: `PENDING`**
> - **Code HEAD（所有 `ail/`、`tests/`、`experiments/`、`configs/` 代码最终验证提交）**: `3e2f9d41468a63754029e4fc23f991f49eadc028`（`3e2f9d41`，分支 `milestone/p2-perf`）
> - **AIL Base Commit（`main`）**: `9e94c43ac7689a42f41c3d5747fe5cd680ab43be`（`9e94c43a`）
> - **AgentGates Branch & Commit**: `feat/p2-perf-r0-gates` @ `62da2e54092b3471ca2df33e751d234a10a23bfa`（`62da2e54`，基于 `dd689d6b6fafdf1d663b8b811dd7d1fffdf680cd`）
> - **硬件与范围边界**: 所有真机测试均通过外部 `AgentGates` `open_device_window` 独占租约在授权 `Ascend950PR` 单卡（`npu:0`/`1`/`2`，其中集成终测独占 `npu:2`）上完成；`Ascend950DT` 保持 **`NOT_RUN`**（主机 `dt_count=0`，`pr_count=3`，按 `AGENTS.md` 属非阻塞扩展；PR 结果永不替代 DT）。未触碰 MK3 Compiler、Serving HTTP、Continuous Batching、Paged KV、TLA 或 Modal（`$0`）。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: AIL v0.4 `P2-PERF`（`R0`–`R6`）— 在不放宽 P2 精度契约（`FROZEN_P2_THRESHOLDS`、`P21_FULL_64L_DUAL_REF_CONTRACT`）、不修改 `ail/models/*` 模型数学定义与 `pypto` 编译器 Pass、不复制额外模型权重（维持 `<= 53.79 GB` 文本权重预算）的前提下，消除 Python/Host Dispatch 与非对齐 Tail Prefill 瓶颈，系统评测三类 Simpler Runtime（`tensormap_and_ringbuffer` / `percounter` / `host_build_graph`），并将实测最优路径推进至 64 层生产默认。
- **Model & Revision**: `Qwen/Qwen3.8-27B` BF16 文本主体（64 层 `LLLA × 16`：`48` GDN + `16` Gated FullAttn，Revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`，权重路径 `$AIL_WEIGHTS_DIR/qwen3_8_27b/`）。
- **Branch & Worktree**:
  - 集成工作树：`$AIL_WORKTREES/p2-perf-integ`（分支 `milestone/p2-perf`）
  - 外部 `AgentGates` 工作树：`$AIL_WORKTREES/perf-r0-gates`（分支 `feat/p2-perf-r0-gates` @ `62da2e54092b3471ca2df33e751d234a10a23bfa`）
  - 其余并行研发工作树：`p2-perf-r0` / `p2-perf-r1`（Worker A）、`p2-perf-r2-gdn`（Worker B）、`p2-perf-r2-attn-ffn`（Worker C）、`p2-perf-r3-tail`（Worker D）。
  - 注记：`run-pool` systemd daemon 在当前无独立特权服务环境下采用本机 `agent_gates run` + `agent_gates verify` + `device_runtime.open_device_window(..., exclusive=True)` 严格串行锁与健康检查替代执行。
- **External Dependencies & Upstream Lock**:
  - `CANN 9.3.0`（`V100R001C13B066`）、Driver `25.7.rc1`
  - `pypto@79e2fb55b3d9b228b699f51acd5ea78219e7d674`、`simpler@dcb6a367f1783d8582e182fa4374b820e5039b73`（仅保留 P0 审批的 1 行 CANN 9.3.0 `namespace ccu = hcomm::ccu;` 补丁，CANN Open Software License Agreement v2.0）、`pto-isa@45435c0624c1d0d056bf38aa60d4f56dc0ef3b6b`、`PTOAS v0.79`（Apache-2.0）、`pypto-lib@c8a48d1240f1dfde6d65f1079a1aad59e725b408`

### 1.1 Agent Roles, Milestones & Exclusive File Ownership

| Stage / Role | Branch / Worktree | Verified Commit | Scope & File Ownership |
|---|---|---|---|
| `Coordinator` (编排与集成) | `milestone/p2-perf` (`p2-perf-integ`) | `3e2f9d4146` | 契约冻结、分支合入、R4 渐进集成、`percounter` 胜出默认冻结（`3f88077`）、GDN Prefill FP32 精度修复（`3e2f9d41`）与 R5 64L 三 Runtime 对比 |
| `Worker A` (`R0` Gates/Telemetry + `R1` 统一与 CID 收敛) | `feat/p2-perf` (`perf-r1-base`) | `5583715` / `b6838b1` / `9d36951` | `ail/backends/pypto/{strace,backend,decoder_layer,qwen3_8_runner,p2_contracts}.py`、`ail/contracts/backend.py`、`experiments/p2_perf/{bench_baseline,bench_components,heldout_sequences}.py`、`tests/p2/{test_p2_perf_r0_cpu,test_p2_perf_r1_cpu}.py`、`AgentGates` (`ail-npu-gdn`, `ail-npu-model --model-mode perf`) |
| `Worker B` (`R2-GDN` 4 变体与 Chunk Prefill 组合) | `feat/p2-perf-r2-gdn` | `09286e4` / `166f054` | `ail/backends/pypto/{gdn_composite,gdn_block,gdn_decode,gdn_runner}.py`、`experiments/p2_perf/bench_gdn_variants.py`、`tests/p2/test_p2_perf_gdn_composite.py` |
| `Worker C` (`R2-Attn/FFN/Layer` 复合内核与三 Runtime 适配) | `feat/p2-perf-r2-attn-ffn` | `6529522` / `10124c9` | `ail/backends/pypto/{attn_block,attn_runner,mlp_norm,layer_composite}.py`、`experiments/p2_perf/bench_attn_ffn_composite.py`、`tests/p2/test_p2_perf_attn_ffn_composite.py` |
| `Worker D` (`R3` Resident Tail Prefill) | `feat/p2-perf-r3-tail` | `2ed4170` | `ail/backends/pypto/{gdn_prefill,token_io,tail_prefill}.py`、`tests/p2/test_p2_perf_tail_prefill.py` |
| `Docs` (`R6 Step 6A`) | `milestone/p2-perf` (`p2-perf-integ`) | 见当前 `HEAD` | 本次独立 `docs:` 提交：仅新增 `docs/P2_PERF_review.md` 与更新 `docs/architecture.md`（不触碰任何代码/测试/配置） |
| `Independent Reviewer` (`R6 Gate 1/2`) | `milestone/p2-perf` (`p2-perf-integ`) | `3d52bafe` (`APPROVE`, 见 §3.4(B) & §4) | Gate 1 独立复跑与 Gate 2 冷启动审阅已完成，本次仅回填收据并修复 `architecture.md` 数值对齐 |

### 1.2 Diff Summary (`9e94c43a..3e2f9d41`, Code HEAD)

- `git diff --stat 9e94c43ac7689a42f41c3d5747fe5cd680ab43be..3e2f9d41468a63754029e4fc23f991f49eadc028`：**37 files changed, 22,465 insertions(+), 883 deletions(-)**：
  - `ail/backends/pypto/`（13 文件）：新增 `strace.py`（+540）、`tail_prefill.py`（+866）、`gdn_composite.py`（+3,396）、`layer_composite.py`（+4,583）；重构与扩展 `decoder_layer.py`、`qwen3_8_runner.py`、`attn_block.py`、`attn_runner.py`、`mlp_norm.py`、`gdn_prefill.py`、`token_io.py`、`p2_contracts.py`、`backend.py`。
  - `ail/contracts/backend.py`（+18）：扩展 `BackendStats` 可选 CID/Handle 观测字段，补充 `RuntimeStats` 协议。
  - `experiments/p2_perf/`（6 文件）：`__init__.py`、`heldout_sequences.py`、`bench_baseline.py`、`bench_components.py`、`bench_gdn_variants.py`、`bench_attn_ffn_composite.py`。
  - `tests/`（13 文件）：新增 `tests/p2/test_p2_perf_{r0_cpu,r1_cpu,tail_prefill,gdn_composite,attn_ffn_composite}.py`、`tests/p1/_path_utils.py`，并兼容同步 `test_qwen3_8_full_a5.py`、`test_decoder_layers_real_a5.py`、`test_tier5_adversarial.py` 等既有测试（仅对齐新默认 Callable 数量与共享机制，未放宽任何数值/驻留/溢出断言）。
  - `Makefile`、`configs/p0_default.toml`、`runners/config.py`：P2-PERF 测试目标与 Runtime 配置支持。
- **Commit 序列**：`5583715` (`R0`) -> `b6838b1` + `9d36951` (`R1`) -> `2ed4170` (`R3`合入基线) -> `7d8d2d9` (`R4 Step 2` Tail 集成) -> `09286e4` + `166f054` (`R2-GDN`) -> `e841e72` (`R4 Step 3` GDN 集成) -> `6529522` + `10124c9` (`R2-Attn/FFN/Layer`) -> `f19676a` (`R4 Step 4` Layer Composite 集成) -> `3f88077` (`R5` `percounter` 胜出默认 + 多 `max_seq` 支持) -> **`3e2f9d41`**（`R5` GDN Prefill FP32 中间量修复，Code HEAD）。

### 1.3 Dependency Boundaries, Hygiene & Scope Compliance

- **有向依赖图（DAG）保持完整**：`ail/models/qwen3_8_gdn/` 未作任何修改（`0` 改动，零后端导入）；`ail/contracts/` 仅包含纯接口与统计结构；`ail/` 零 `AgentGates` 依赖。
- **代码卫生与静态检查**：本轮新增及主要修改文件 `ail/backends/pypto/{layer_composite,decoder_layer,qwen3_8_runner,gdn_composite,strace,tail_prefill}.py`、`tests/p2/test_p2_perf_{r0_cpu,r1_cpu,gdn_composite,tail_prefill}.py` 经 AST 与正则检查均实现 **`0` 个个人主目录绝对路径、`0` 个 `# type: ignore`、`0` 个 `typing.Any`/`typing.cast`**；全库未出现按层名/模型名硬编码绕过编译器 Pass 的情况。
- **严格排除项均未触碰**：未实现 MK3 Compiler、Serving API、Continuous Batching、Paged KV、Prefix Cache、多卡并行、W8A8/MXFP8 或 Modal 计算；所有 `P1` 原有组件类（`PyPTOGdnSharedExecutor`, `PyPTOGdnDecode`, `PyPTOGdnRunner`, 非复合路径）保持向后兼容。

---

## 2. Design and invariants / 设计与不变量

### 2.1 End-to-End Execution Path (`percounter` + `layer_composite` Default)

1. **Host 调用与多 Runtime 路由**：
   - `PyPTOQwen38Runner(backend, config, max_seq=DEFAULT_P2_MAX_SEQ, runtime=None)` 与 `PyPTODecoderLayerRunner` 在未显式传入 `runtime` 时自动从 `backend` 解析目标 Runtime（缺省生产默认 `DEFAULT_PRODUCTION_RUNTIME = "percounter"`），并保留 `"tensormap_and_ringbuffer"`（`TMR`）与 `"host_build_graph"`（`HBG`）完全可选切换能力；仅禁止同一请求链混用多个 Runtime。
   - **Prefill（`T >= 1`）**：`caller` -> `PyPTOTokenIO.embed_tokens(ids_padded_64, valid_t=valid_t)`（按 `chunk_tokens = 64` 切块，尾块 `1 <= valid_t < 64` 直接传入运行时标量 `valid_t`，`tail_decode_steps = 0`）-> `PyPTODecoderLayerRunner.forward_layers_resident(..., observer=...)` 代理至 `PyPTOCompositeLayerExecutor`：
     - `48` 层 `linear_attention` 每次仅 `1` 个 Host Launch（`comp_gdn_layer_prefill_*_ct64_rt_percounter`；`TMR` 自动路由为 `2`-launch split `cng` + `delta_ffn` 以规避 TMR single-scope multi-stage 竞争）；
     - `16` 层 `full_attention` 每次仅 `1` 个 Host Launch（`comp_attn_layer_prefill_*_ct64_ms{max_seq}_rt_percounter`）；
     - `final_norm`（`p2_rmsnorm_zc_*_t64`, 1 launch）+ `lm_head`（`p2_lm_head_t1_*`, 1 launch 取行 `valid_t - 1`；`return_all_logits=True` 时支持精确 `[seq_len, vocab_size]`）-> **Ascend950PR (`percounter` Runtime -> Simpler)** -> `deterministic_argmax`。
     - `T=134`（`3` 块：`64 + 64 + 6`）总提交精准为 **`3 × (1 embed + 64 layers + 0 norm) + 1 final_norm + 1 lm_head = 197`** 次 `Backend.run`。
   - **Decode（`T = 1`）**：`caller` 上传 `4 B` `token_id` -> `p2_embed_tokens_*`（`1` launch）-> 64 层 `PyPTOCompositeLayerExecutor`（`48 × comp_gdn_layer_dec_*` + `16 × comp_attn_layer_dec_*_ms{max_seq}`，每层将 `in_norm + mixer + res1 + post_norm + FFN + res2` 融合为 **`1` launch**）-> `p2_rmsnorm_zc_*_t1`（`1` launch）-> `p2_lm_head_t1_*`（`1` launch，`496,640 B` D2H）= 精准 **`67` launches/step**。
2. **Ping-Pong 双缓冲与 `observer` 契约**：
   - `forward_layers_resident` 在逐层迭代时严格交替使用两块常驻设备激活缓冲（`ws.hidden` / `ws.residual` 或 `io.hidden_a` / `io.hidden_b`），确保单 launch Decoder Layer 的输入 `x_buf` 与输出 `out_buf` 地址绝不别名（`x_buf is not target_out`）；在保持 **`inter_layer_h2d_bytes == 0`、`inter_layer_d2h_bytes == 0`** 的同时保留 `observer` 逐层采集（供 `T=17` 64 层隐藏状态对拍使用）。

### 2.2 Callable Budget (`9` CIDs << `64`) & Lifecycle Invariants

- **Simpler `cid` 硬上限治理（`MAX_REGISTERED_CALLABLE_IDS = 64`）**：因为 `RegistrationHandle.unregister()` 不会释放底层 `ChipWorker._cid_cache` 槽位，`R1` 在 `PyPTOBackend` 新增 `callable_resource_status()` 直接观测 `worker_occupied_cids` 与 `active_registered_handles`，并在 `p2_contracts.py` 保留 `build_default_p2_callable_ledger`（`23`）、新增 `build_p2_baseline_callable_ledger`（`31`..`35`）与 `build_p2_perf_callable_ledger`（目标 `<= 16`）。
- **R5 终态实测占用**：`prepare()` 注册且 `worker_occupied_cids = 9`（`comp_gdn_layer_dec`、`comp_gdn_layer_prefill`、`comp_attn_layer_dec`、`comp_attn_layer_prefill`、`p2_embed_tokens`、`p2_vt_embed_tokens`、`p2_rmsnorm_zc_t1`、`p2_rmsnorm_zc_t64`、`p2_lm_head_t1`），`return_all_logits=True` 时增加 `1` 个（`10/64`）；同时 `PyPTOCompositeLayerExecutor` 已支持按 `max_seq` 缓存 `_attn_decode_progs` / `_attn_prefill_progs` 字典（动态分配另一 `max_seq` 状态仅递增 Attn 对应 CID，复用已有 GDN 与 TokenIO CID），并在 `14` 长度变长 Prefill Sweep 中保持 **`cid_growth = 0`**，所有运行时变更前均强制校验 `< 64` 上限。
- **状态生命周期与异常不变量**：`HybridDeviceState.seq_pos` 按原子增量 `+valid_t`（Prefill）或 `+1`（Decode）提交；发生越界、容量溢出或设备错误时立即置 `is_valid=False` 并拒绝后续执行，仅在显式 `reset()` 时清零恢复。

### 2.3 Resident Tail Prefill (`valid_t` vs `physical_capacity = 64`)

- 在 `tail_prefill.py`、`gdn_prefill.py`、`token_io.py`、`layer_composite.py` 中统一实现逻辑有效长度 `valid_t`（`pl.Scalar[pl.INT32]`, `1 <= valid_t <= 64`）与物理 `[64, ...]` 缓冲区解耦：
  - GDN `conv_state` 直接从 `qkv_pad[valid_t : valid_t + 3, :]` 更新，`[valid_t : 128)` 的 `q/k/v/beta/g` 全部显式清零，保证 `delta_rule` 对尾部填充行执行精确恒等变换；
  - FullAttn 仅回写 `k_cache`/`v_cache` `[seq_pos : seq_pos + valid_t]` 并在因果掩码中隔离未来/填充位；
  - `PyPTOTokenIO` 的 `embed_tokens` 与 `lm_head` 在 `[64]`/`[64, 5120]` 物理缓冲上按 `valid_t` 执行，零解码回退（`tail_decode_steps = 0`）且零额外编译。

### 2.4 GDN 6 点数学/Layout/精度对齐审计与 FFN Step 1 vs Step 2 权衡

- **GDN 6 点审计（`gdn_composite.py` + `3e2f9d41` `layer_composite.py` 对齐）**：
  1. **Linear 权重布局**：直接消费 checkpoint 标准 `[N, K]` 句柄（`b_trans=True`），`0` 额外 HBM 转置拷贝；
  2. **Conv1d 权重布局**：直接消费 `[10240, 1, 4]` 句柄，`0` 额外 HBM；
  3. **`in_proj_*` 与 `gdn_o` 中间精度**：在 `gdn_composite.py` 及修复提交 `3e2f9d41` 的 `layer_composite.py`（`gdn_decoder_layer_prefill` 与 `split_kernels`）中，均将 `qkv_raw`、`z_raw`、`a_raw`、`b_raw` 与 `_chunk_o` 输出 `gdn_o` 全程保持在 **`pl.FP32`**（消除早期 BF16 截断）；
  4. **`qk_norm` / `gated_rmsnorm` `rsqrt`**：统一启用 `high_precision=True`；
  5. **Gate (`beta`, `g`) 计算**：`beta` 倒数启用 `high_precision=True`，`softplus` 采用防溢出 `max(u, 0) + log(1 + exp(-|u|), high_precision=True)`（`3e2f9d41` 同步更新 GDN Prefill 单块与拆分布局，使 `perf_seq_code_bit` Prefill `rel_l2` 从 `0.0374` 收敛至 **`0.0223`**、`perf_seq_en_arch` Decode 从 `31/32` 升至 **`32/32`**）；
  6. **`delta_rule` Tiling 与参数维度**：直接接收 1D `(48,)` / `(128,)` 参数，在 `percounter` / `HBG` 下主线采用实测最快的 `auto_jit` 单 Program DAG。
- **FFN Step 1 vs Step 2 实测权衡（`r2_attn_ffn/p2_perf_r2_composite_report.json`）**：
  - `ffn_step1_1launch_t1`（分块独立加载）：`TMR` `4,256.3 us` host / `1,926.6 us` dev（`percounter`: `6,675.0 us` / `5,744.1 us` AICore）；
  - `ffn_step2_shared_1launch_t1`（同输入复用 `w_gate`/`w_up` 句柄）：`TMR` `4,185.4 us` host / `1,920.7 us` dev（`percounter`: `6,597.5 us` / `5,682.5 us` AICore），**额外 HBM = `0` B**；
  - `ffn_step2_packed_1launch_t1`（预拼接 `gate+up` 权重）：`TMR` `4,085.8 us` host / `1,823.5 us` dev（`percounter`: `6,562.8 us` / `5,695.4 us` AICore），单层 Decode 仅节省 `~97 us`（`5.0%` FFN），但需跨 64 层复制或改写 `[2*17408, 5120]` 拼接权重（原样复制约 `22.86 GB` HBM）。主线在 `layer_composite.py` 中采用 **`ffn_step2_shared` 无额外拷贝机制**，兼顾接近极值的速度与 `50.10 GiB` 零膨胀权重驻留。

### 2.5 `[STRACE]` 非重叠计时契约 & `ORIGINAL_REQUEST.md` §17 八大问题实测作答

- **计时契约（`ail/backends/pypto/strace.py` + `experiments/megakernel/timing.py`）**：严格分层拆分 `total_step_host_ms = python_loop_glue_ms + output_token_selection_ms + host_dispatch_overhead_ms + device_wall_ms`（其中 `sync_wait_ms` 为 `host_dispatch` 中等待设备返回的同步子项，不可重复叠加；`device_wall_ms = device_init_teardown_ms + aicore_wall_ms` [`percounter`/`HBG`] 或 `effective_exec_ms + device_init_teardown_ms` [`TMR`]）。全轮测量 **`accounting_residual_ms == 0.0`（`0.0%`）**；不可得的硬件 PMU 流量、Task Count、Kernel Count、`percounter` 细粒度 `aicpu_orch/sched` 均严格标记为 **`NOT_RUN`**。

#### 对 `ORIGINAL_REQUEST.md` §17 八大诊断问题的完整实测回答

1. **947 次 `Backend.run` 的真实底层成本是多少？**
   - `R0` 基线（`TMR`，`T=134` Prefill + 32 步 Decode）实测：单步 Decode 总 Host 耗时 **`2,882.19 ms`**，其中芯片设备端 **`device_wall_ms` 仅 `153.66 ms`（`5.33%`）**（`effective_exec = 114.91 ms`, `aicpu_sched = 99.27 ms`, `aicpu_orch = 2.17 ms`, `device_init_teardown = 38.74 ms`）；高达 **`2,728.53 ms`（`94.67%`）为纯 Host 开销**——包含 `host_dispatch_overhead = 2,081.72 ms`（`72.23%`，含 `bind = 664.03 ms`、`prepare = 12.70 ms`、`dispatch_other = 1,404.84 ms`；其中 `sync_wait = 1,351.89 ms`）、`python_loop_glue = 639.37 ms`（`22.18%`）与 `output_token_selection = 7.43 ms`。每次 `Backend.run` 平均承受约 `2.20 ms` Runtime/Dispatch 税与 `0.68 ms` Python 循环开销。
2. **P2 与 MK2 的 GDN 性能差异主要来自哪里？**
   - 来自两方面：**（a）7-launch 与 1-launch 的跨核/GM 调度开销**，以及 **（b）Program 内算子 DAG 结构与中间精度**。Layer 0 实测（`r2_gdn/gdn_variants_benchmark.json`）：`TMR` 32 步单步中位由 7-launch 的 `21,675.2 us` host / `2,170.4 us` dev 降至 `auto_jit` 1-launch 的 **`3,509.2 us` host / `1,227.1 us` dev**（**`6.18x` Host 提速**）；`percounter` 与 `HBG` 下 `auto_jit` 分别为 **`3,730.0 us` / `3,139.6 us` dev（AICore `2,867.9 us`）** 与 **`3,748.0 us` / `3,096.8 us` dev（AICore `2,391.8 us`）**，显著优于过度串行化的 `coarse_dag`（`61,937.6 us` `percounter`）与手工细粒度调度 `fine_manual_dag`（`4,607.6 us`）。同时 `gdn_composite.py` 在保持 `[N, K]` 与 `[10240, 1, 4]` 原权重不转置、`in_proj_*` 与 `o` 全 `FP32`、`high_precision=True` 下即实现 `rel_l2 = 0.0023`，证实 **无需预先重排权重或牺牲精度即可获得 MK2 同级提交收益**。
3. **各项优化分别减少了多少提交数与多少端到端时间？**
   - 经真实 64L 渐进消融验证（均测于 `perf_seq_id_134`, `T=134` + 32 Decode）：
     - `R0 -> +R3 Tail Prefill`（`STEP2`, `TMR`）：消除 `5,682` 次尾部 Decode 回退，Prefill Launches **`7,658 -> 2,981`（`-4,677`）**，Prefill **`22,890.00 -> 9,636.28 ms`（`-57.9%`）**；Decode 维持 `947` L；
     - `+R2 GDN Composite`（`STEP3`, `TMR`）：Prefill **`2,981 -> 1,973`（`-1,008`）**、**`9,636.28 -> 7,135.90 ms`**，Decode **`947 -> 659`（`-288`）**、**`3,218.69 -> 2,115.98 ms`**（device `126.35 ms`）；
     - `+R2 Attn/FFN/Layer Composite`（`STEP4`, `TMR`）：Prefill **`1,973 -> 341`（`-1,632`）**、**`7,135.90 -> 1,793.44 ms`**，Decode **`659 -> 67`（`-592`）**、**`2,115.98 -> 288.83 ms`**（device `71.03 ms`）；
     - `+R5 Runtime Switch (percounter) + 3e2f9d41 FP32 Alignment`：Prefill **`341 -> 197`（`-144`）**、**`1,793.44 -> 713.14 ms`**（总计 **Prefill `-96.88%`, `32.10x`**），Decode 保持 `67` L，无插桩均值 **`288.83 -> 77.94 ms`（`12.83 tok/s`，总计 Decode `-97.30%`, `36.98x`**；`[STRACE]` device median `42.69 ms`）。
     - 对照组件级融合 `percounter_component`（`1,157` Prefill / `387` Decode，`1,069.09 ms` / `205.88 ms`, `4.86 tok/s`），Layer 级融合（`197` / `67`）额外带来 **`2.64x`** 的 Decode 提速。
4. **不同 Runtime 对真实完整模型的适用范围是什么？**
   - **`percounter`（R5 胜出默认）**：完全支持 64L 单 launch GDN/Attn Prefill 与 Decode，`9` CID 零增长，拥有最快 64L Prefill（`713.14 ms`）与 Decode（`77.94 ms`, `12.83 tok/s`, device median `42.69 ms`），并实现全部 3 条自然语言序列 `32/32` parity；唯一限制是 `[STRACE]` 未导出 `aicpu_orch`/`aicpu_sched` 子项。
   - **`host_build_graph`（HBG）**：同样完全支持 64L 单 launch 与 `9` CID，无插桩 Prefill `791.64 ms`、Decode `90.39 ms`（`11.06 tok/s`, device median `49.86 ms`），整体较 `percounter` 慢 `11–16%`。
   - **`tensormap_and_ringbuffer`（TMR）**：保留 P1 兼容并导出最完整 `effective_exec`/`aicpu_orch`/`aicpu_sched` trace，但在 64L GDN 复合 Prefill 上受 single-scope multi-stage 限制必须拆为 2 launch（`341` Prefill L、`10` CID），且单次 `Backend.run` Host Dispatch ~`2.3–2.4 ms` 税使 64L Decode 慢至 `286.95 ms`（`3.48 tok/s`），另外长跑未插桩测试曾偶发 NaN logits，不适宜作为 64L 生产默认。
5. **Tail Prefill 是否彻底解决非对齐问题？**
   - **是**。在 `T = 1, 17, 19, 63, 64, 65, 127, 128, 129, 130, 134, 255, 256, 257` 全部 `14` 档长度上实测 `tail_decode_steps = 0`、`worker_occupied_cids = 9`（`cid_growth = 0`）、层间 `H2D/D2H = 0`、`nan_inf = 0`，且 6 条真实权重测试序列 Prefill 100% 通过双参考对拍。
6. **在消除大部分 Launch 与 Host 开销后，剩余瓶颈是什么？**
   - 见 §3.1 实测分解（`3e2f9d41` `percounter_layer_strace`）：Decode `99.26 ms`（无插桩 `77.94 ms`）由两部分构成：
     1. **设备端 AICore 执行（`device_wall_ms = 42.70 ms` 中 `39.21 ms` 为 `aicore_wall_ms`，`3.49 ms` 为 `device_init_teardown`）**：48 个 GDN 层占计算耗时约 `70.4%`，16 个 FullAttn 层占约 `23.8%`；即便 Host 开销归零，67-launch 模式单步物理极值约为 `~42.7 ms`（`~23.4 tok/s`）；
     2. **剩余 67 次同步 `Backend.run` 的 Host/Sync 开销（无插桩下 `77.94 - 42.70 ≈ 35.24 ms`）**：每步仍由 Python 循环发起 67 次调用与 67 次设备完成同步等待。
7. **下一阶段是否需要转向通用 MK3 Compiler？**
   - **P3 阶段（Serving API / Batching）可直接基于当前 `12.83 tok/s` (`9` CID) 推进，无需阻塞等待通用 MK3 Compiler**；但若要从 `12.83 tok/s` 突破 `~23 tok/s` 以上，则必须超越单层手写融合，因为单层维度已降至极限 `67` launches/step，下一阶段需要 **跨层/全模型多图层级编译（将 `64` 层 + `embed` + `norm` + `lm_head` 降为 `1–4` 次提交）与低带宽/核内流水优化**，而非单纯针对单个算子的小范围融合。
8. **如果要开展 MK3，最值得研究的具体编译优化问题是什么？**
   - （1）**跨层图捕获与静态/半静态权重句柄切换规划（Multi-Layer Graph Capture with Slot-Swapped Weights）**：在保持 `worker_occupied_cids < 64` 的前提下消除 `67` 次 Host/Sync 边界（释放约 `35–38 ms`/step）；
   - （2）**GDN 48 层（占设备墙钟 `70%+`）与 FullAttn 复合层内的 Cube-Vector Overlap 与片上 Buffer 驻留规划**：优化 `in_norm -> qkvz -> conv/delta -> out_proj -> post_norm -> FFN` 层内跨核流水与访存复用；
   - （3）**面向 50.10 GiB 常驻权重带宽受限的 W8A8/MXFP8 自动混合精度 Lowering**：缩短当前 `39.21 ms` 访存密集型 `aicore_wall_ms`。

---

## 3. Reproduction and evidence / 复现与证据

### 3.1 Baseline (`R0`) vs Final Production Winner (`R5` `percounter` + `layer_composite` @ `3e2f9d41`) Full Comparison

> 所有数据均来自独占授权 `Ascend950PR`（`128 GiB` HBM，`occupancy == "free"`，`warmup = 3`，`decode_steps = 32`，`perf_seq_id_134`）真实 64 层 `Qwen/Qwen3.8-27B` BF16 实测；`R0` 见 `$AIL_EVIDENCE/p2_perf/r0/baseline_perf_report.json`，`R5` 见 `$AIL_EVIDENCE/p2_perf/r5_final/{r5_final_winner_report,r5_runtime_comparison}.json`。

| 指标类别 | 指标名称 | `R0` 基线 (`TMR` @ `5583715`) | `R5` 胜出终态 (`percounter` + `layer_composite` @ `3e2f9d41`) | 变化 / 提速比 |
|---|---|---|---|---|
| **Prefill (`T=134`)** | Host Wall / TTFT | `22,890.00 ms` (`5.85 tok/s`) | **`713.14 ms`** (`187.90 tok/s`, Uninst) / `775.68 ms` (`[STRACE]`) | **`32.10x`** (`-96.88%`) |
| | Device Wall (`[STRACE]`) | `1,567.15 ms` | **`601.06 ms`** | **`2.61x`** (`-61.65%`) |
| | `last_prefill_host_launches` | `7,658` | **`197`** (`64 × 3 + 3 embed + 1 norm + 1 lm_head`) | **`38.87x`** 减少 |
| **Decode (`32` 步稳态)** | Host 均值 / 吞吐 (Uninst) | `2,882.19 ms` (`0.347 tok/s`) | **`77.94 ms`** (**`12.83 tok/s`**) | **`36.98x`** (`-97.30%`) |
| | Host 分布 (`median` / `p95` / `IQR` / `min`–`max`) | `2,873.20` / `2,946.68` / `74.47` / `2,812.30–2,954.92 ms` | **`77.22`** / **`81.58`** / **`0.81`** / **`74.72–94.32 ms`** | `37.21x` (Median) |
| | `[STRACE]` Host 均值 / 吞吐 | `2,882.19 ms` (`0.347 tok/s`) | `99.26 ms` (`10.07 tok/s`, median `98.52 ms`, p95 `103.79 ms`) | `29.04x` |
| | `[STRACE]` Device Median / Mean / p95 | `153.62 ms` / `153.66 ms` / `154.20 ms` | **`42.69 ms`** / **`42.70 ms`** / **`42.75 ms`** (`stdev 0.035 ms`) | **`3.60x`** |
| **5 类显式执行计数** | `Backend.run` / Host Dispatch (Pre / Dec) | `7,658` / `947` | **`197` / `67`** | `-97.4%` / `-92.9%` |
| | Runtime Invocation Count (Pre / Dec) | `7,658` / `947` | `197` / `67`（注：`[STRACE]` parse 2,341 invocations 校验一致） | 一致 |
| | Task Count / Kernel Count | `NOT_RUN` / `NOT_RUN` | `NOT_RUN` / `NOT_RUN`（CANN/Simpler 未开放单 Task/Kernel 计数） | — |
| **`[STRACE]` 非重叠分解 (`Decode/step`)** | `python_loop_glue_ms` | `639.37 ms` | `34.82 ms`（`[STRACE]` 轮；Uninst Host+Sync 约 `35.24 ms`） | `-94.55%` |
| | `output_token_selection_ms` | `7.43 ms` | `1.00 ms` | `-86.54%` |
| | `host_dispatch_overhead_ms` (非重叠) | `2,081.72 ms` (`bind 664.03`, `stage 0.16`, `prep 12.70`, `other 1,404.84`) | `20.75 ms` (`bind 3.60`, `stage 0.003`, `prep 0.44`, `other 16.70`) | **`100.32x`** 减少 |
| | `sync_wait_ms` (含于 dispatch 观察值) | `1,351.89 ms` | `13.74 ms` | `-98.98%` |
| | `device_wall_ms` | `153.66 ms` | **`42.70 ms`** | `3.60x` |
| | `device_init_teardown_ms` | `38.74 ms` | `3.49 ms` | `-90.99%` |
| | `effective_exec_ms` / `aicpu_orch` / `aicpu_sched` | `114.91` / `2.17` / `99.27 ms` | `NOT_RUN` (`percounter` 未导出) | — |
| | `aicore_wall_ms` | `NOT_RUN` (`TMR` 未导出) | **`39.21 ms`** | — |
| | `accounting_residual_ms` (`pct`) | `0.0 ms` (`0.0%`) | **`0.0 ms` (`0.0%`)** | 零残差 |
| **组件分布（Uninst / `[STRACE]`）** | `gdn_48_layers` (`48` 层 GDN) | `952.21 ms` (Solo M4) / `52.96 ms` dev | Uninst `77.94 ms` 中核心计算 `~70%`；`[STRACE]` `device_wall` 内 `aicore` 为主 | 占计算主导 |
| | `full_attention_16_layers` (`16` 层 Attn) | `273.59 ms` (Solo M4) / `13.11 ms` dev | `[STRACE]` 设备核心约 `24%` | 次大计算项 |
| | `ffn_64_layers` + `norm_residual` | `784.88 + 679.82 ms` (Solo M4) | **已全部融合进 `64` 个 Decoder Layer Launch（`0` 独立 FFN Launch）** | `0` 额外提交 |
| **资源、驻留与流量** | `active_registered_handles` / `worker_occupied_cids` | `31` / `31` (`<= 64`) | **`9` / `9`**（`remaining_headroom = 55`, NL 生成含 `all_logits` 为 `10`） | `-71.0%` CID |
| | HBM `before_load` -> `after_load` / `after_run` (Total `128 GiB`) | `7.94` -> `57.50` / `57.50 GiB`（`delta 49.55 GiB`） | `30.99` -> `61.66` / `70.16 GiB`（`delta_load 30.67 GiB`，含系统常驻权重 `50.10 GiB` 与多会话缓冲） | `< 55%` HBM |
| | Host `VmRSS` / `VmHWM` (`< 12 GiB`) | `0.84 GiB` (`0.89` fin) / **`3.16 GiB`** | `0.78 GiB` (`0.93` fin) / **`3.09 GiB`** | 远低于 `12 GiB` |
| | 逻辑流量（`inter_layer_h2d` / `d2h`；Decode `H2D` / `D2H`） | `0` / `0`；`4 B` / `496,640 B` | **`0` / `0`；`4 B` / `496,640 B`** | 零层间搬运 |
| | 硬件 PMU 带宽/流量 (`measured_hardware_pmu`) | `NOT_RUN` | `NOT_RUN`（CANN 环境未开放硬件 PMU 计数器，不用逻辑字节/时间替代） | — |

### 3.2 `R0` 5×3 微基准与 `R5` 64L 三 Runtime + Component 消融对比表

#### (A) `R0` Component × Runtime `5×3` 微基准（`r0/components_microbench_final_report.json`，单位：`us` 中位数）

| Component | `TMR` (`host` / `dev` / `eff`, L) | `percounter` (`host` / `dev` / `aicore`, L) | `HBG` (`host` / `dev` / `aicore`, L) |
|---|---|---|---|
| `rmsnorm_1x5120` | `2,668.4` / `65.2` / `26.9` (`1`) | `294.8` / `53.1` / `6.1` (`1`) | `298.2` / `79.8` / `6.0` (`1`) |
| `residual_add_1x5120` | `2,338.1` / `64.9` / `26.1` (`1`) | `290.3` / `47.7` / `1.5` (`1`) | `286.3` / `70.4` / `2.4` (`1`) |
| `gdn_core_fused_1launch` | `2,639.4` / `289.2` / `251.0` (`1`) | `343.8` / `98.1` / `49.7` (`1`) | `382.7` / `145.7` / `75.0` (`1`) |
| `gdn_mixer_7launch` | `16,642.4` / `1,083.7` / `809.7` (`7`) | `2,075.7` / `569.9` / `233.5` (`7`) | `2,416.7` / `815.8` / `290.5` (`7`) |
| `ffn_swiglu_4launch` | `9,854.2` / `1,057.4` / `893.3` (`4`) | `1,627.5` / `560.0` / `367.5` (`4`) | `1,610.7` / `709.4` / `399.5` (`4`) |
| `full_attn_6launch_kv134` | `13,876.8` / `797.1` / `561.2` (`6`) | `1,836.1` / `501.2` / `205.0` (`6`) | `2,063.7` / `677.5` / `224.9` (`6`) |

#### (B) 64L 完整模型渐进消融与三 Runtime 实测总表（`perf_seq_id_134`, `T=134` + 32 Decode）

| 阶段 / 配置 | Runtime | 融合层级 | CIDs | Prefill L / Host / Dev (`ms`) | Decode L / Host Mean / Dev Med (`ms`) | 吞吐 (`tok/s`) | 备注 |
|---|---|---|---|---|---|---|---|
| `R0` 基线 (`5583715`) | `TMR` | 非融合基线 | `31` | `7,658` / `22,890.00` / `1,567.15` | `947` / `2,882.19` / `153.62` | `0.347` | 原始基线 |
| `R4 Step 2` (`7d8d2d9`) | `TMR` | `+Tail Prefill` | `32` | `2,981` / `9,636.28` / `981.50` | `947` / `3,218.69` / `—` | `~0.311` | 消除 5,682 tail launches |
| `R4 Step 3` (`e841e72`) | `TMR` | `+GDN Composite` | `23` | `1,973` / `7,135.90` / `894.58` | `659` / `2,115.98` / `126.35` | `~0.473` | GDN 7->1, Prefill 8->1 |
| `R4 Step 4` (`f19676a`) | `TMR` | `+Layer Composite` | `10` | `341` / `1,793.44` / `706.18` | `67` / `288.83` / `71.03` | `~3.46` | Layer 1-launch (TMR GDN Pre split=2) |
| `R5 tmr_layer_strace` | `TMR` | `Layer Composite` | `10` | `341` / `1,752.42` / `705.04` | `67` / `286.95` / `71.03` | `3.48` | 未插桩长跑 `tmr_layer` 触发 NaN logits 报错 |
| `R5 percounter_component` | `percounter` | `Component Composite` | `15` (`17`) | `1,157` / `1,069.09` / `NOT_RUN` | `387` / `205.88` / `NOT_RUN` | `4.86` | `perf_seq_id_134` `28/32` |
| `R5 hbg_component` | `HBG` | `Component Composite` | `15` (`17`) | `1,157` / `1,170.26` / `NOT_RUN` | `387` / `224.66` / `NOT_RUN` | `4.45` | `perf_seq_id_134` `28/32` |
| `R5 hbg_layer` (Uninst / Strace) | `HBG` | `Layer Composite` | `9` | `197` / `791.64` / `627.80` | `67` / `90.39` (med `90.37`) / `49.86` | **`11.06`** | AICore `44.06 ms`, Reset `PASS` |
| **`R5 percounter_layer` (修复前 `3f88077`)** | `percounter` | `Layer Composite` | `9` | `197` / `713.11` / `603.66` | `67` / `82.11` (med `81.30`) / `42.76` | `12.18` | `perf_seq_code_bit` Prefill `FAIL` (`0.0374`) |
| **`R5 胜出终态` (`3e2f9d41`)** | **`percounter`** | **`Layer Composite`** | **`9`** | **`197` / `713.14` / `601.06`** | **`67` / `77.94` (med `77.22`) / `42.69`** | **`12.83`** | **AICore `39.21 ms`；3 条 NL 序列全 `32/32 PASS`** |

### 3.3 14-Length Resident Tail Prefill Sweep (`percounter_layer` @ `3e2f9d41`, Card `2`)

> 全部 14 档测试共享完全同一套 `9` 个 `worker_occupied_cids`（`cid_growth = 0`），全部实现 **`tail_decode_steps = 0`、`inter_layer_h2d_bytes = 0`、`inter_layer_d2h_bytes = 0`、`nan_inf = 0`、`sweep_passed = True`**（数据源：`$AIL_EVIDENCE/p2_perf/r5_final/r5_final_winner_report.json`）：

| `seq_len` | `expected_chunks` | `actual_chunks` | `tail_decode_steps` | `last_prefill_host_launches` | `worker_occupied_cids` | `nan_inf` |
|---:|---:|---:|---:|---:|---:|---:|
| `1`, `17`, `19`, `63`, `64` | `1` | `1` | `0` | `67` | `9` | `0` |
| `65`, `127`, `128` | `2` | `2` | `0` | `132` | `9` | `0` |
| `129`, `130`, `134` | `3` | `3` | `0` | `197` | `9` | `0` |
| `255`, `256` | `4` | `4` | `0` | `262` | `9` | `0` |
| `257` | `5` | `5` | `0` | `327` | `9` | `0` |

### 3.4 Dual-Reference Parity, Greedy Generation, Reset Isolation & Gate Receipts (`3e2f9d41`)

#### (A) 6 序列双参考高精度对拍（`r5_final_winner_report.json`，Card `2`，未放宽任何契约阈值）

| 序列名称 (`len`) | Prefill (`bf16_rel` / `fp32_rel` / Pass) | Decode `32` 步通过数 | 失败步 (`step`) | 贪心/Teacher 一致性 & 说明 |
|---|---|---|---|---|
| `perf_seq_zh_sched` (`54`) | `0.0126` / `0.0112` -> **`PASS`** | **`32 / 32 PASS`** | 无 (`[]`) | `matches_teacher_forced_tokens = True` |
| `perf_seq_en_arch` (`41`) | `0.0236` / `0.0122` -> **`PASS`** | **`32 / 32 PASS`** | 无 (`[]`) | 修复前 `31/32` -> 修复后全过；`matches_teacher = True` |
| `perf_seq_code_bit` (`42`) | **`0.0223` / `0.0271` -> `PASS`** | **`32 / 32 PASS`** | 无 (`[]`) | 修复前 Prefill `0.0374 FAIL` -> 修复后 **Prefill+Decode 全过** |
| `perf_seq_id_134` (`134`) | `0.0147` / `0.0125` -> **`PASS`** | `28 / 32 PASS` | `[0, 1, 3, 10]` | `matches_teacher = True`，人工合成随机 Token `rel_l2` 敏感步 |
| `seq_t17` (`17`) | **`0.0059` / `0.0059` -> `PASS`** | `28 / 32 PASS` | `[12, 13, 16, 17]` | 修复前 `27/32` -> 修复后 `28/32`，`matches_teacher = True` |
| `seq_t130` (`130`) | `0.0197` / **`0.0155` -> `PASS`** | `31 / 32 PASS` | `[1]` (`pos=131`) | 见下文全模型 A5 套件详析 |

- **Reset & 状态隔离（`r5_final_winner_report.json`）**：`req1` 初跑与跨请求重置重跑 Token 精确匹配（`tokens_match = True`），`prefill_max_abs_diff = 0.0`，`decode_max_abs_diff = 0.0`，`cid_growth = 0`，`passed = True`。

#### (B) 核心门禁、CPU 与真实 NPU 套件收据表

| Case ID | Class | Target | Revision | Command / Raw Evidence | Outcome | Numeric Result / Reason |
|---|---|---|---|---|---|---|
| `CPU-FULL` | required | Host CPU | `3e2f9d41` | `make test-cpu AIL_PYTHON=$AIL_VENV/bin/python` | **`PASS`** | **`217 passed, 125 deselected in 79.54s`**（`0` fail, `0` skip） |
| `AG-CPU` | required | Host CPU | `3e2f9d41` | `agent_gates run --gate ail-npu-cpu` + `verify` (`$AIL_EVIDENCE/p2_perf/r5_final/agent_gates_evidence/runs/13de97a83bd29336c981f100e090c9f6/receipt.json`) | **`PASS`** | **`217 passed, 0 failed, 0 skipped`**, `valid=true`, `runId=13de97a83bd29336c981f100e090c9f6` |
| `R2-COMP-CPU` | required | Host CPU | `3e2f9d41` | `pytest tests/p2/test_p2_perf_{attn_ffn_composite,r1_cpu}.py -m "not npu" -q` | **`PASS`** | **`15 passed, 1 deselected in 27.05s`**（3 Runtime `ptoas` 编译全过） |
| `R0-GATE` | required | PR `npu:2` | `55837151` | `$AIL_EVIDENCE/p2_perf/r0/components_gate_final.json` (`runId=0faf39c489cb13043536a7a42ca650f7`) | **`PASS`** | `ail-npu-{cpu,build,device,model-perf}: PASS` |
| `R2-GDN-GATE` | required | PR `npu:1` | `09286e40` | `$AIL_EVIDENCE/p2_perf/r2_gdn/ail_npu_gdn_gate.json` (`runId=f801773b7988931dd69739ed25373772`) | **`PASS`** | `ail-npu-{cpu,build,device,gdn}: PASS` |
| `R4-STEP4-COMP-LLLA` | required | PR `npu:2` | `f19676a9` | `tests/p2/{test_p2_perf_attn_ffn_composite,test_attn_a5,test_mlp_norm_a5,test_decoder_layers_real_a5,test_p2_perf_tail_prefill}.py` (`step4_component_llla_npu.log`) | **`PASS`** | **`38 passed in 740.15s`**（L0/L3/4L LLLA/14 长度/Tail 全过） |
| `FULL-64L-A5` | required | PR `npu:2` | 同源字节 `3e2f9d41` | `pytest tests/p2/test_qwen3_8_full_a5.py -v` (`$AIL_EVIDENCE/p2_perf/r5_final/r5_full_a5_npu_fixed.log`, `$AIL_EVIDENCE/p2_perf/r5_final/p2_m4_full/`) | **`PARTIAL` (`9p / 1f`)** | 7 CPU 测试 + `reset_isolation_and_overflow` + `natural_language_generation_and_profiling`（`en_math`/`zh_qa`/`python_code`, `CODE_LOGITS dual_pass=True`）全 **`PASS`**；`test_npu_qwen3_8_64l_prefill_t17_and_t130_plus_32_decode_logits_parity` 在 `T=17` 全 64 层（`L00 rel_l2=0.00292`, `L63 cos=0.999856`）、`T=17` Logits、`T=130` Prefill（`fp32_rel=0.015455`, `bf16_rel=0.019671`, `argmax=True`）及 `31/32` Decode 步全部 **`PASS`**，仅 `DEC_01` (`pos=131`, `token_in=248045`) 在 `bf16_rel=0.035973 <= 0.045`、`cos=0.999463`、`topk=1.0` 下因 CPU 参考本身仅有 **`0.375` margin**（`74455=17.0` vs `248046=16.625`，64 层 BF16 差 3 ULP）翻转 `argmax_match=False` 而 **`FAIL`** |
| `GATE1-CPU-AG` | required | Host CPU | `3d52bafe` | Gate 1 (`teamwork_test_writer`, `1b2d919e`): `make test-cpu` + `agent_gates run --gate ail-npu-cpu` + `tests/test_adapters_ail_npu.py` (`runId=888945aba47d1ba1fbcd9510fc5923b1`) | **`PASS`** | `make test-cpu` **`217/217 PASS`**；`ail-npu-cpu` **`PASS`**（`valid=true`）；`test_adapters_ail_npu.py` **`24/24 PASS`** |
| `GATE1-NPU-REG` | required | PR `npu:0/1` | `3d52bafe` | Gate 1 (`1b2d919e`): `ail-npu-model-regression` (`runId=5965d6f75248d4646bfe9c7498393f3c`, Card `0`) + `tests/p2/test_p2_perf_tail_prefill.py` (Card `1`) | **`PARTIAL`** | Card `0` `ail-npu-cpu/build/device PASS`，`test_decoder_layers_real_a5` **`3/3`**、`test_p2_perf_attn_ffn_composite` **`10/10`**、`test_p2_perf_gdn_composite` **`15/15`**、`test_qwen3_8_full_a5` **`9/10 PARTIAL`**（复现 `DEC_01` `0.375` margin 平局翻转；第 59 个用例在 FP32 LM-head CPU 高负载下触发 `npu-smi` 5s 探测超时）；Card `1` `test_p2_perf_tail_prefill.py` 重跑 **`9/9 PASS`** |
| `GATE1-CARD2-64L` | required | PR `npu:2` | `3d52bafe` | Gate 1 (`1b2d919e`): Card `2` 64L `percounter` 独立实测复核 | **`PASS`** | `T=134` Prefill **`724.38 ms`** / Decode **`80.55 ms` (`12.41 tok/s`)**，`[STRACE]` Device Median **`42.81 ms`**，`9` CIDs，`0` inter-layer H2D/D2H（另验证 Card `0/1` 处于 `100 MHz` AICore 降频时为 `1.44–1.45 tok/s`，与 `AGENTS.md` 卡状态记录一致） |
| `GATE2-REVIEW` | required | Repo + Evidence | `3d52bafe` | Gate 2 (`teamwork_reviewer`, `a205b5bd`, 独立冷启动审阅) | **`APPROVE`** | Verdict **`APPROVE`**（`0 Critical / 0 Important / 1 Minor`；`docs/architecture.md` 186/188/226 行数值与字段勘误已于本次 `docs:` 最终提交修正） |
| `P0-DT` | probe | Ascend950DT | — | 主机探测 | **`NOT_RUN`** | 主机 `dt_count=0`，非阻塞 |

---

## 4. Conclusion and human decision / 结论与人工决策

- **Foundation status**: **`READY_FOR_REVIEW`（P2-PERF 性能优化目标达成）** / **`PARTIAL`（`test_qwen3_8_full_a5.py` 严格双参考契约 `9/10 PASS`）**
  - **已交付核心成果**：在零额外模型权重 HBM、零放宽精度阈值的前提下，通过 `Resident Tail Prefill`、`GDN/Attn/FFN/DecoderLayer` 复合内核融合及三 Runtime 64 层实权重对比，选定 **`percounter` + `use_layer_composite=True`** 作为 P2-PERF 胜出生产默认（`9` CID，无 `cid_growth`）：将 `T=134` Prefill 从 `7,658` 次提交 / `22,890.00 ms` 降至 **`197` 次提交 / `713.14 ms`（`32.10x`）**；将 64 层 Decode 从 `947` 次提交 / `2,882.19 ms`（`0.347 tok/s`）降至 **`67` 次提交 / `77.94 ms`（`12.83 tok/s`，`36.98x`）**，设备端 `[STRACE]` 单步中位 `42.69 ms`（AICore `39.21 ms`），全部 3 条自然语言 Held-Out 序列达到 **100% Prefill + 32/32 Decode `PASS`**。
  - **公开透明保留项（未篡改任何测试/契约）**：`tests/p2/test_qwen3_8_full_a5.py` 在严格冻结 `argmax_match=True` 契约下为 `9/10 PASS`（仅 `seq_t130` `DEC_01` `pos=131` 因 CPU 参考 top1-top2 仅差 `0.375` [3 ULP] 导致平局翻转；实际 `rel_l2=0.03597 <= 0.045`、`cos=0.99946 >= 0.999`、`topk=1.0`，且第 `2..31` 步全部通过）。
- **Research probe status**:
  - `Ascend950DT` (`P0-DT`): **`NOT_RUN`**（`dt_count=0`）。
  - `R5 Multi-Runtime Sweep` (`percounter` / `HBG` / `TMR` + Component 消融): **`COMPLETE`**（Card `2` 独占窗口实测完成）。
- **Independent reviewer status**:
  - **Gate 1 (`teamwork_test_writer`, `1b2d919e`, `GATE_RESULT.md`) — 独立测试复跑完成**：于 `3d52bafe` 上独立验证 `make test-cpu` **`217/217 PASS`**、`ail-npu-cpu` `runId=888945aba47d1ba1fbcd9510fc5923b1`（`PASS`, `valid=true`）、`test_adapters_ail_npu.py` **`24/24 PASS`**、`ail-npu-model-regression`（`runId=5965d6f75248d4646bfe9c7498393f3c`, Card `0`: `ail-npu-cpu/build/device PASS`, `test_decoder_layers_real_a5` `3/3`, `test_p2_perf_attn_ffn_composite` `10/10`, `test_p2_perf_gdn_composite` `15/15`, `test_qwen3_8_full_a5` `9/10 PARTIAL` 复现 `DEC_01` `0.375` margin；第 59 用例受 FP32 LM-head CPU 高负载影响触发 5s `npu-smi` 探测超时）、Card `1` `tests/p2/test_p2_perf_tail_prefill.py` 重跑 **`9/9 PASS`**，以及 Card `2` 64L `percounter` 独立实测确认（`724.38 ms` Prefill / `80.55 ms` Decode = `12.41 tok/s`，`[STRACE]` Device Median `42.81 ms`，`9` CIDs，`0` 层间 H2D/D2H，同步记录 Card `0/1` 在 `100 MHz` AICore 降频下为 `1.44–1.45 tok/s`）。
  - **Gate 2 (`teamwork_reviewer`, `a205b5bd`, 1 位独立冷启动 Reviewer) — Verdict: `APPROVE`**：给出 **`0 Critical / 0 Important / 1 Minor`**，其中唯一的 Minor 发现（`docs/architecture.md` 第 186 / 188 / 226 行数字与 `[STRACE]` 字段名偏差）已于本次最终 `docs:` 提交中逐项修复并对齐 `.ail_evidence/p2_perf/` 与 `strace.py` 实测实现；Code HEAD 保持 `3e2f9d41468a63754029e4fc23f991f49eadc028` 零改动。
- **Recommended next scope & human owner decision items**:
  1. **契约/验收裁决（待人工决策）**：对 `tests/p2/test_qwen3_8_full_a5.py` `DEC_01` 的 `top1_top2_margin=0.375` 极小 margin 平局翻转（`rel_l2=0.03597 <= 0.045`, `topk=1.0`, `cos=0.99946`），请决定：（a）若遵循 `low_margin` 边界处理语义，则可在独立审阅后按当前能力签批或仅对 `low_margin` 放开 tie-break；或（b）维持全步严格 `argmax_match=True` 不放宽，保持当前 `PARTIAL` 披露并在后续低比特/高精度研究中继续收敛 Decode 积累误差（注意 `layer_composite` 矩阵分块累加顺序本身合法且在 3 条自然语言 Held-Out 上 `32/32` 全过）。
  2. **下一阶段（P3 Serving vs 跨层融合）**：当前 `12.83 tok/s` + `9` CID 已为 P3 Serving API（HTTP/SSE）与 Hybrid Batching 提供扎实单请求基线；若后续追求突破 `~23 tok/s` 设备天花板，建议按 §2.5 问题 8 优先推进跨层图捕获减少剩余 `67` 次同步与 W8A8/MXFP8 降带宽研究。
- **Human acceptance: `PENDING`**
