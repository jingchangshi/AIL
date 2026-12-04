# Milestone review receipt / 四联审阅回执 — AIL v0.4 P2 (`Qwen/Qwen3.8-27B` BF16 完整模型 Ascend950 PR Prefill / Decode / 文本生成)

> **Status note（验收状态）**: **`ACCEPTED`**（**Human acceptance: `ACCEPTED` @ `2026-12-05T06:50:58+08:00`** — 本回执经项目负责人审阅签批 `ACCEPTED`，并授权执行本地 `ff-only` 合入 `main` 与工作区清理；不自动推送远端）。
> - **P2.0（核心组件、Decoder Layer 与 L0–3 真实权重集成，M0–M3）**: **`COMPLETE`** — 已验证收口代码提交 `ecd0621305f5bcb1e5f9a5cf19b4718f6c92ded7`（`ecd0621305`，分支 `feat/p2-qwen3-8-27b`）。
> - **P2.1（全量 64 层权重加载、单请求 Runner、E2E Tiers 1–4 与 Tier 5 对抗加固，M4–M5）**: **`COMPLETE`** — M4 里程碑提交 `9402411087d566babb3b61420d12342d1ab923ab`（`9402411087`）；M5 Phase 1（Tiers 1–4 严格 E2E `138/138 PASS`）提交 `39a166fe0c57d0113092caad3c17057ee924840f`（`39a166fe0c`）；M5 Phase 2（Tier 5 对抗加固与 `R2-1` 修复）最终已验证代码提交 **`338de94a280ab7ea63f1efabbffabf26941d7eb3`**（`338de94a28`）。
> - **代码修订版与文档提交边界说明**: **`338de94a280ab7ea63f1efabbffabf26941d7eb3`** 为经过完整功能/数值/对抗验证的可执行代码基线（Code HEAD）；`239880bf65a7f1cfa2728c9c635fdc072d0cc845` 提交了中文四联回执并通过最终干净修订版 Independent Reviewer（`APPROVE`）、Whole-Project Forensic Auditor（`CLEAN`）与独立 Victory Auditor（`VICTORY CONFIRMED`）三路终审；本收口 `docs:` 提交仅记录 `ACCEPTED` 签批、补齐终审闭环证据与 `CHANGELOG.md` 同步（不改动任何 `ail/`、`tests/` 或配置文件）。
> - **硬件与范围边界**: `Ascend950DT` 维持 **`NOT_RUN`**（主机 `dt_count=0`，`pr_count=3`，按 `AGENTS.md` 属非阻塞扩展；PR 结果永不替代 DT）；`npu:1` / `npu:2` 在本轮未启用（分别处于主动探针超时与前置隔离状态），全部真机验证均通过 AgentGates `ail-npu` 租约在健康授权单卡 `Ascend950PR`（`npu:0`）上串行执行。

---

## 1. Scope and diff / 范围与变更

- **Milestone**: AIL v0.4 P2（`P2.0` + `P2.1`）— 在单张 `Ascend950PR`（`128 GiB` HBM）上使用 PyPTO + Simpler（默认 Runtime 为 `tensormap_and_ringbuffer`）完成固定版本 `Qwen/Qwen3.8-27B`（Revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`）全量 64 层 BF16 模型的 Prefill、连续自回归 Decode 与自然语言文本生成。
- **Model & Revision**: `Qwen/Qwen3.8-27B` @ `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`
- **AIL Base Commit (`main`)**: `38b67695ef81840ba43d3032ecb55b72dfc3f472`（主仓库工作树保持完全干净未修改）
- **Verified Tested Code Commit (`feat/p2-qwen3-8-27b`)**: `338de94a280ab7ea63f1efabbffabf26941d7eb3`（`338de94a28`）
- **Final Docs Commit**: 本轮新增 `docs/P2_review.md` 的独立 `docs:` 提交（不改动生产代码与测试套件）
- **Branch & Worktrees (sanitized)**:
  - 集成工作树：`p2-integ`（分支 `feat/p2-qwen3-8-27b`）
  - 并行 Linked Worktrees：`p2-m0`（`feat/p2-m0` @ `cf3464cbae`）、`p2-m1`（`feat/p2-m1` @ `9f570bbadb`）、`p2-m2`（`feat/p2-m2` @ `f7240bfaa3`）、`p2-e2e`（`feat/p2-e2e` @ `d346639085`）
- **External Dependencies & Toolchain Revisions**:
  - `AgentGates`: `dd689d6b6fafdf1d663b8b811dd7d1fffdf680cd`（`feat/p1-mk2-gates`）
  - `ptoas`: `0.79`、`pypto`: `79e2fb55`、`simpler`: `dcb6a367`、`pypto_lib`: `c8a48d12`、`pto_isa`: `45435c06`
  - CANN `9.3.0`（`V100R001C13B066`）、Driver `25.7.rc1`

### 1.1 Agent Roles, Milestones & Exclusive File Ownership

| Milestone / Stage | Branch / Worktree | Verified Commit | Scope & Exclusive Files |
|---|---|---|---|
| M0 (`P2.0-R0` 规范冻结与 CPU Golden) | `feat/p2-m0` (`p2-m0`) | `cf3464cbae` | `ail/models/qwen3_8_gdn/{full_config,full_golden,full_state,full_weights,tokenizer}.py`、`ail/backends/pypto/p2_contracts.py`、`ail/backends/pypto/gdn_decode.py`（向后兼容新增 `compile_standalone_units=True`）、`tests/p2/test_p2_r0_spec_and_golden_cpu.py` |
| M_E2E (`Tiers 1–4` 黑盒测试开发) | `feat/p2-e2e` (`p2-e2e`) | `d346639085` | `tests/e2e/p2/{__init__,conftest,test_tier1_features,test_tier2_boundaries,test_tier3_combinations,test_tier4_scenarios}.py`（`11` 个 Feature、`134` 逻辑场景、`138` pytest 用例） |
| M1 (Gated Full Attention A5) | `feat/p2-m1` (`p2-m1`) | `9f570bbadb` | `ail/backends/pypto/{attn_block,attn_runner}.py`、`tests/p2/test_attn_a5.py` |
| M2 (FFN / RMSNorm / Residual / TokenIO A5) | `feat/p2-m2` (`p2-m2`) | `f7240bfaa3` | `ail/backends/pypto/{mlp_norm,token_io}.py`、`tests/p2/test_mlp_norm_a5.py` |
| M3 Part A (GDN 共享执行与 LLLA 合成集成) | `feat/p2-qwen3-8-27b` (`p2-integ`) | `f093c66833` | 集成 `M0+M1+M2`；修改 `ail/models/qwen3_8_gdn/full_weights.py`（`Content-Range` 校验）；新增 `ail/backends/pypto/{checkpoint,decoder_layer}.py`、`tests/p2/{test_weights_p2_cpu,test_decoder_layers_a5}.py` |
| M3 Part B (Gate 1 Option B & Option 1 真实 L0–3) | `feat/p2-qwen3-8-27b` (`p2-integ`) | `ecd0621305` | `ail/models/qwen3_8_gdn/{full_config,full_golden}.py`（`max_mismatch_ratio=0.0` / `real_bf16_max_mismatch_ratio=1e-3`）、`ail/backends/pypto/checkpoint.py`、`pyproject.toml`、`tests/p2/{test_decoder_layers_real_a5,test_p2_r0_spec_and_golden_cpu,test_weights_p2_cpu}.py`（**P2.0 COMPLETE**） |
| M4 Weights (Gate 2 全量文本权重下载) | `$AIL_WEIGHTS_DIR` | — | 单份下载剩余 `798` 个文本 BF16 Tensor 与 tokenizer 资产至 `$AIL_WEIGHTS_DIR/qwen3_8_27b/`（不改动 Git 源码） |
| M4 Runner (`PyPTOQwen38Runner` 64 层全模型) | `feat/p2-qwen3-8-27b` (`p2-integ`) | `9402411087` | `ail/backends/pypto/{qwen3_8_runner,checkpoint,p2_contracts,backend}.py`、`ail/models/qwen3_8_gdn/{golden,full_golden,weights}.py`、`pyproject.toml`、`tests/p2/test_qwen3_8_full_a5.py` |
| M5 Phase 1 (`Tiers 1–4` 全量黑盒 E2E 集成与严格复测) | `feat/p2-qwen3-8-27b` (`p2-integ`) | `39a166fe0c` | 合入 `feat/p2-e2e`（`00f1e6b`）并对齐流式 CPU Golden 与会话单次加载（`c466a24`、`39a166f`）；`ail/` 生产代码零改动 |
| M5 Phase 2 (`Tier 5` 对抗加固与 `R2-1` 修复) | `feat/p2-qwen3-8-27b` (`p2-integ`) | `338de94a28` | `a81407b` 修复 `challenger_t5_r1` 全部 13 项发现（`H1–H2`, `M1–M5`, `L1–L5`）；`8a4b46f` 新增 `tests/e2e/p2/test_tier5_adversarial.py`（`test_t5_01..12`）；`338de94a` 修复 `challenger_t5_r2` `R2-1` 常驻权重所有权/跨后端校验缺陷与清理 `fh_bytes` 别名（**P2.1 COMPLETE**） |
| Review Receipt (`docs/P2_review.md`) | `feat/p2-qwen3-8-27b` (`p2-integ`) | 见 `HEAD` | 仅新增 `docs/P2_review.md` |

### 1.2 Diff Summary (`38b67695..338de94a`, Code HEAD)

- `git diff --stat 38b67695..338de94a`：**32 files changed, 27,451 insertions(+), 19 deletions(-)**：
  - `ail/models/qwen3_8_gdn/`（7 文件）：`full_config.py`（+369）、`full_golden.py`（+757）、`full_state.py`（+310）、`full_weights.py`（+786）、`tokenizer.py`（+454）、`golden.py`（+34/-）、`weights.py`（+2/-）。
  - `ail/backends/pypto/`（10 文件）：`attn_block.py`（+1383）、`attn_runner.py`（+1020）、`backend.py`（+15）、`checkpoint.py`（+1577）、`decoder_layer.py`（+2659）、`gdn_decode.py`（+13/-）、`mlp_norm.py`（+1244）、`p2_contracts.py`（+726）、`qwen3_8_runner.py`（+1750）、`token_io.py`（+1024）。
  - `tests/p2/`（7 文件）：`test_p2_r0_spec_and_golden_cpu.py`（+1023）、`test_attn_a5.py`（+802）、`test_mlp_norm_a5.py`（+973）、`test_weights_p2_cpu.py`（+750）、`test_decoder_layers_a5.py`（+719）、`test_decoder_layers_real_a5.py`（+732）、`test_qwen3_8_full_a5.py`（+1638）。
  - `tests/e2e/p2/`（7 文件）：`__init__.py`（+1）、`conftest.py`（+983）、`test_tier1_features.py`（+1775）、`test_tier2_boundaries.py`（+1568）、`test_tier3_combinations.py`（+857）、`test_tier4_scenarios.py`（+262）、`test_tier5_adversarial.py`（+1262）。
  - `pyproject.toml`（+2：注册 `requires_p2_weights` 与 `requires_full_weights` pytest marker）。
- **Commit 序列（`38b67695..338de94a`）**：
  - `cf3464c` (`feat/p2-m0`), `ecd752b`..`d346639` (`feat/p2-e2e`), `0738129`..`9f570bb` (`feat/p2-m1`), `f7240bf` (`feat/p2-m2`), `bd6fd3a` (merge M1+M2), `f093c66` (M3 Part A), `75c95dc` -> `4dabb8e` -> `ecd0621` (M3 Part B / P2.0 Complete), `c62b670` -> `49a2868` -> `c37c3cf` -> `1cd6d98` -> `3bd5eba` -> `9402411` (M4), `00f1e6b` -> `c466a24` -> `39a166f` (M5 Phase 1 Tiers 1–4), `a81407b` -> `8a4b46f` -> `338de94` (M5 Phase 2 Tier 5 & `R2-1` Fix).

### 1.3 Changed Interfaces, Dependency Boundaries & Scope Compliance

- **严格有向依赖图（DAG）**：
  - `ail/models/qwen3_8_gdn/` 与 `ail/contracts/` 保持 **零 `pypto`、`simpler`、`transformers`、`torch_npu` 或 `agent_gates` 导入**（`tests/e2e/test_contracts_and_oracles_e2e.py` `10/10 PASS`、`test_p2_r0_models_package_ast_boundary_clean` `PASS`）。
  - `ail/` 全部生产代码中 **零 `torch_npu`、vLLM、SGLang、`typing.cast` 或未批准的 `Any` 滥用**（`ail/backends/pypto/attn_runner.py` 在外部 API 边界保留 5 处 `backend: Any` 标注 [L205, 236, 244, 280, 344] 及 1 处边界 `# type: ignore[arg-type]` [L508]，符合 `.agents/rules/00-engineering.md` 边界例外；各阶段 AST 与正则检查 `0` 违规），且 **零个人主目录绝对路径硬编码**。
  - 对已有 P1 接口仅做向后兼容扩展：`PyPTOGdnDecode.prepare(compile_standalone_units: bool = True)`（默认保持 P1 行为）与 `gdn_block_prefill` / `gdn_block_decode_step(..., linear_compute_dtype: torch.dtype | None = None)`（默认 `None` 比特级一致）。
- **Scope Deviations, Upstream Patches, Licence & Cleanliness**:
  - **严格排除项均未触碰**：未实现 MK3、自动 Megakernel Compiler、新 Device Runtime、跨 Task 片上复用改造、Serving API、Continuous Batching、Paged KV Cache、Prefix Cache、Speculative Decoding、多卡并行、W8A8/MXFP8、TLA Backend、CUDA Backend 或 Modal 云端计算（Modal 消费 `$0`）。
  - **Compiler / Upstream 约束（零专用旁路）**：未修改 `pypto@79e2fb55` 编译器 Pass，未在通用编译器中按层名或算子名设旁路；`simpler@dcb6a367` 仅保留 P0 已审批的 CANN 9.3.0 1 行 `namespace ccu = hcomm::ccu;` 兼容补丁（遵循 CANN Open Software License Agreement v2.0；`ptoas` pyproject 为 Apache-2.0）。
  - **工作树洁净度**：`p2-integ`（`feat/p2-qwen3-8-27b`）与主仓库（`main @ 38b67695`）的 `git status --short --untracked-files=all` 均为空。

---

## 2. Design and invariants / 设计与不变量

### 2.1 Verified Model Specification & Actual Execution Path

1. **权威模型规范冻结（`ail/models/qwen3_8_gdn/full_config.py`, `QWEN3_8_27B_FULL_CONFIG`）**：
   - 架构为 `Qwen3_5ForConditionalGeneration`（`text_config.model_type = "qwen3_5_text"`）：`num_hidden_layers = 64`，拓扑 `LLLA × 16`（`48` 层 `linear_attention` GDN + `16` 层 `full_attention` 位于索引 `3, 7, ..., 63`），`hidden_size = 5120`，`intermediate_size = 17408`（SwiGLU 无 bias），`vocab_size = 248320`，`tie_word_embeddings = False`（Embedding 与 LM Head 独立不共享），`rms_norm_eps = 1e-6`，`max_position_embeddings = 262144`。
   - **Zero-centered vs 1-centered RMSNorm 语义边界**：`input_layernorm`、`post_attention_layernorm`、`model.language_model.norm`、`self_attn.q_norm`、`self_attn.k_norm` 均采用 `Qwen3_5RMSNorm`（`(1.0 + weight)` 零中心化缩放）；**仅** GDN 内部的 `linear_attn.norm` 采用 `Qwen3_5RMSNormGated`（1-centered `weight`）。
   - **Gated Full Attention（`attn_block.py`, `attn_runner.py`）**：`q_proj`（`[12288, 5120]`）输出 `[T, 24, 512]` 并沿末维切分为 `Q [..., 24, 256]` 与 `Gate [..., 24, 256]`；`k_proj`/`v_proj`（`[1024, 5120]`）共享同一线性 Program；每头独立执行零中心化 `q_norm`/`k_norm` 与 Partial Half-Split RoPE（`partial_rotary_factor = 0.25`，`rotary_dim = 64`，`rope_theta = 10_000_000.0`，仅旋转 `[0:32]`/`[32:64]`，透传 `[64:256]`，Decode 使用真实绝对 `seq_pos` 绝不归零）；KV Cache 在 GM 维持 `[max_seq, 4, 256]` BF16（不扩展至 24 个 Query Head）；FP32 在线 Softmax（`kv_tile=64` 分块，不分配完整二次方 Attention 矩阵）后乘 `sigmoid(gate)`，Decode 阶段采用 `ATTN_DECODE_Q_TILE = 32`（`lane_rows = 16`）对齐 Ascend950 16 行 NZ 分形盒消除 `aic_gather` 越界。
2. **完整 64 层真实芯片执行路径（`PyPTOQwen38Runner`）**：
   - **Prefill（`T >= 1`）**：`caller` -> `PyPTOTokenIO.embed_tokens`（device-resident `[248320, 5120]` BF16 查表）-> 按 `chunk_tokens = 64` 切块送入 `PyPTODecoderLayerRunner`（`64` 层按 `layer_types` 分派：满 64-token chunk 走 `PyPTOGdnSharedExecutor` Prefill / `PyPTOAttnRunner` Prefill，不足 64 的尾部 Token 通过 `T=1` Decode 步推进以防零填充污染 GDN 状态；每层均含零中心化 `input_layernorm` / `post_attention_layernorm`、SwiGLU MLP 与 Residual Add）-> `PyPTOTokenIO.rmsnorm_zero_centered`（`final_norm`）+ `lm_head`（`[1, 5120] @ [248320, 5120]^T` 或 `return_all_logits=True` 分块）-> `PyPTOBackend.run` (`simpler` `tensormap_and_ringbuffer`) -> **Ascend950PR (`npu:0`)** -> `deterministic_argmax`。
   - **Decode（`T = 1`）**：`caller` 传入单个 `token_id`（`4 B` H2D）-> `embed_tokens` -> 顺序执行 64 个 Decoder Layer（48 层 `PyPTOGdnDecode` 真 `T=1` 递归 + 16 层 `PyPTOAttnRunner` `T=1` Decode，跨层共享 `SharedActivationWorkspaceSpec` 独立 `hidden`/`residual`/`normed`/`mixer_out` 句柄，`inter_layer_h2d_bytes = 0`, `inter_layer_d2h_bytes = 0`）-> `final_norm` -> `lm_head` -> `496,640 B` Logits D2H -> `deterministic_argmax`（最低索引破平局）。

### 2.2 Cross-Layer Program Sharing & `MAX_REGISTERED_CALLABLE_IDS=64`

- **Simpler `cid` 约束机制**：`RegistrationHandle.unregister()` 不会释放底层 Simpler `MAX_REGISTERED_CALLABLE_IDS = 64` 槽位。因此 P2 通过**跨层共享已编译 Program + 调度时交换层权重/状态 `BufferHandle`**消除按层编译膨胀：
  - M0 契约台账规划 `23` 个核心 Callable（`<= 25` 目标）；
  - M3 `PyPTODecoderLayerRunner` 标准化 `prefill_chunk_tokens=64`（匹配 GDN 块大小与 A5 `m_tile=64` C2V 管道安全上界），通过 `compile_standalone_units=False` 省去 2 个独立 GDN 单元 Program，并在 GDN `out_proj` 与 FullAttn `o_proj` 之间共享 `[T, 6144] @ [5120, 6144]^T` 句柄、在 `gate_proj`/`up_proj` 之间共享线性句柄、在 `in_proj_a`/`in_proj_b` 之间共享 `in_proj_ab` 句柄，总计 **`29`** 个 Callable；
  - M4/M5 `PyPTOQwen38Runner.prepare()`（含 `embed_tokens` + `lm_head_t1`）实测注册 **`31`** 个 Callable（在 M4 Test 2+3 同一后端上混用 `max_seq=512` 与 `max_seq=160` 状态时为 **`35`** 个；调用 `return_all_logits=True` 时为 **`32`** 个），全系列远低于 `64` 硬上限；
  - **Tier 5 加固（`a81407b`, `H1`）**：在 `alloc_state`、`prepare`、`prefill`、`decode_step` 前后均强制检查 `registered_callable_count < 64`，避免跨多组 `max_seq` 状态静默突破 64 上限；同时修复 `PyPTOAttnRunner.close()` 不注销外部注入的共享 `o_proj` 句柄，确保 `PyPTODecoderLayerRunner.prepare(prefill=True, decode=False)` 按需编译。
  - 所有长度 `T in {1, 17, 19, 64, 65, 128, 130, 134}` 与 32+ 步连续 Decode 期间，`aicpu_dlopen_count` 增量严格为 **`0`**。

### 2.3 Precision Contract & `FP16_IO_BOUNDARIES` Disclosure

- **主计算与状态精度**：模型权重与层间激活张量均为 `BF16`；Cube 矩阵乘累加、RMSNorm 方差/`rsqrt`、RoPE `cos`/`sin`、Attention 在线 Softmax 与门控均在 `FP32` 执行；48 层 GDN 状态全程使用 `FP32`（`conv_state [3, 10240]` 共 `5,898,240` B = `5.625 MiB`；`recurrent_state [48, 128, 128]` `[K, V]` 朝向共 `150,994,944` B = `144.00 MiB`，合计 `156,893,184` B = `149.625 MiB`）；16 层 FullAttn KV Cache 为 `[max_seq, 4, 256]` `BF16`（`max_seq=512` 时 `33,554,432` B = `32.00 MiB`）。
- **保留 P1 `FP16_IO_BOUNDARIES` 9 处阶段边界（`ail/backends/pypto/gdn_prefill.py:60-70`）**：
  1. `v_conv (short_conv -> wy_fast): FP32 -> FP16`
  2. `q_norm, k_norm (qk_norm -> scaled_dot_kkt/wy_fast/chunk_h/chunk_o): FP32 -> FP16`
  3. `a_out (scaled_dot_kkt -> solve_tril): FP32 -> FP16`
  4. `a_inv (solve_tril -> wy_fast): FP32 -> FP16`
  5. `w_out, u_out (wy_fast -> chunk_h): FP16`
  6. `state snapshots (chunk_h -> chunk_o): FP32 -> FP16`
  7. `v_new (chunk_h -> chunk_o): FP32 -> FP16`
  8. `vs16 (chunk_h K^T @ V_scaled): FP32 -> FP16`
  9. `gate_scores (chunk_o gated @ V_new): FP32 -> FP16`
  同时保持 Cube 累加、`g`、`beta`、`g_sum`、`solve_tril` 内部求逆、`conv_state` 与 `recurrent_state` 为 `FP32`。
- **同精度 CPU BF16 Golden 支持**：`golden.py` 与 `full_golden.py` 新增向后兼容可选参数 `linear_compute_dtype` / `gdn_linear_compute_dtype`（默认 `None` 保持 P1/P2.0 原语义），使 P2.1 双参考对拍可在 `bfloat16` 线性 GEMM + `float32` SSM 状态下建立同精度 CPU BF16 Golden，与跨精度 CPU FP32 Golden 并行比对。

### 2.4 Host RAM `< 12 GiB` Controls, State Lifecycle & Tier 5 Hardening

- **Host 峰值内存控制（`< 12 GiB` 红线与 `32 GiB` Cgroup 上限）**：
  - 修复早期 64 层加载 `VmHWM` 飙升至 `21.8 GB` 触发假死的问题：在 `checkpoint.py` 与 `weights.py` 所有 `.pt` 加载路径启用 `torch.load(..., map_location="cpu", mmap=True, weights_only=True)`；
  - `StreamingSafetensorsLoader.stream_model_to_device` 严格逐层加载至 NPU HBM 后立即 `del` 并调用 `release_host_memory()`（`gc.collect()` + `ctypes.CDLL("libc.so.6").malloc_trim(0)`）；
  - CPU Golden（`tests/p2/test_qwen3_8_full_a5.py` 及 `tests/e2e/p2/conftest.py`）改为逐层流式推进并配合 `chunked_fp32_lm_head` / `chunked_bf16_lm_head`；E2E 合成大矩阵 `_seed_bf16` 按 `16384` 行分块填充并在 `T1-F11-02` 中先释放 `embed_w` 再分配 `lm_head_w`；
  - 所有 P2.1 / E2E / 门禁执行统一注入 `OMP_NUM_THREADS=8 MALLOC_ARENA_MAX=2`。
  - **全部实测 `VmHWM` 严格低于 `12 GiB`**：`3.17 GiB`（`challenger_m4`）、`3.275 GiB`（`auditor_m4` 独占 Card 0 Test 3）、`3.29 GiB`（`worker_m4_runner` M4 全套）、`3.31 GiB`（`reviewer_m4` M4 全套）、`3.569 / 3.297 / 4.051 / 3.267 GiB`（`worker_m5_e2e` 分 Tier）、`3.678 GiB` / `5.066 GiB`（`reviewer_m5_e2e` Window A / B）、`4.815 GiB`（`auditor_m5_e2e` Tier 4）、`4.386 GiB`（`worker_t5_r1` `test_qwen3_8_full_a5.py` `10/10`）、`3.523 GiB`（`reviewer_t5_r1` Tier 5 `12/12`）。
- **单请求状态生命周期、容量边界与 Tier 5 对抗加固**：
  - `HybridDeviceState` / `Qwen38RequestState`（`MIN_P2_MAX_SEQ = 160`，默认 `512`）追踪 48 层 GDN 状态与 16 层 KV Cache；发生越界 Token、容量溢出或设备异常时立即置 `is_valid=False`（后续操作拒绝并抛 `RuntimeError`/`BackendError`），直至显式 `reset()` 清零恢复（多轮独立请求零状态残留，`req1_repeat_logits max_abs=0.0, rel_l2=0.0, cos_sim=1.0`）；设备级错误触发 `PyPTOBackend._poison()` 并抛 `DevicePoisonedError`。
  - **Tier 5 三轮对抗收敛**：
    - `challenger_t5_r1` 识别出 `2` High（`H1` 多 `max_seq` Callable 增长与外部 `o_proj` 注销泄漏、`H2` `mlp_norm(prefill_chunk_tokens=1)` 多 Token 传入 3 参数崩溃）、`6` Medium（`M1` `generate(max_new_tokens=0)`/`check_hbm_preflight()` 关闭态绕过、`M2` 中毒后 `close()` 遗漏关闭子 Runner、`M3` `load_weights()` 预释放旧权重与缺少 `ResidentModelWeights` 校验、`M4` `alloc_model_state(max_seq<160)` 与按需编译、`M5` Safetensors 偏移/负维度/HTTP header=0/tmp 清理、`M6` 覆盖盲区）与 `5` Low（`L1–L5`），均已在 `a81407b` + `8a4b46f`（`test_t5_01..12`）完整修复并经 `reviewer_t5_r1`（`APPROVE`）验证。
    - `challenger_t5_r2` 发现 `M3` 修复引入的 `R2-1`（`load_weights(runner.weights)` 自别名释放及跨后端 `ResidentModelWeights` 接收延迟失败）与复现 `R2-2`（单后端循环 `>=5` 次 `close/prepare` 的 Low 级信息注记）；`worker_t5_r2` 在 `338de94a28` 通过 `_backend._require_live_buffer` 全字段检验与 `keep_handle_ids` 过滤彻底修复 `R2-1` 并补齐 `test_t5_03` 回归；`reviewer_t5_r2` 给出 **`APPROVE`**，`challenger_t5_r3` 执行 28 个权重子字段全矩阵对抗探针后给出 **`NO_REMAINING_GAPS`**。

### 2.5 五项人工审批与契约裁决完整披露

| # | 审批 / 裁决时间 (UTC) | 事项名称 | 批准边界与工程约束 | 对应实测与验证结论 |
|---|---|---|---|---|
| 1 | `2026-12-03T06:08:45Z` | **P2.0 Gate 1 下载方案 B** | 复用已有 `linear_attn_layer0.pt`（`9` Tensor, `231,752,128` B），新下载 L0 缺失（`5`）+ L1（`14`）+ L2（`14`）+ L3（`11`）共 **`44` 个 BF16 Tensor**，精确 **`2,812,397,440` B**（`2.6192 GiB <= 3.0 GiB`），强制 HTTP `206` + `Content-Range` + SHA-256。 | 精确核验 `44` Tensor / `2,812,397,440` B；`reviewer_m3_b` 与 `auditor_m3_b` 全量 SHA-256 校验通过，无未授权 P2.1 权重。 |
| 2 | `2026-12-03T07:02:27Z` | **P2.0 契约方案 1（`max_mismatch_ratio` 口径）** | **冻结阈值零改动**（`rtol=3e-2, atol=3e-2, prefill_rel_l2<=3e-2, decode_rel_l2<=2e-2, cos>=0.995/0.999, nan_inf=0`）；显式引入 `max_mismatch_ratio`（**默认 `0.0`** 供合成/单算子使用；仅真实权重/多层 BF16 隐藏层及 KV Cache 显式传入 `real_bf16_max_mismatch_ratio = 1e-3` [`0.1%`]），并全量披露原始 `mismatch_count / numel`。 | 真实 L0–3 实测最大 `mismatch_ratio` 为 `0.000221`（`33/149504`，远低于 `1e-3`），合成测试维持 `0/numel`；`auditor_m3_b` `CLEAN`。 |
| 3 | `2026-12-03T08:33:21Z` | **Gate 2 P2.1 全量文本权重按需下载** | 复用已缓存 L0–3（`53` Tensor），仅按需 HTTP `206` 下载剩余 **`798` 个文本 BF16 Tensor**（`50,747,847,360` B）与 `tokenizer.json`（`12,809,320` B）/`tokenizer_config.json`（`17,928` B），汇总 **`851/851` 文本 Tensor（`53,791,996,928` B = `50.10 GiB`）**，跳过 Vision（`333`）与 MTP（`15`），单份存放于 `$AIL_WEIGHTS_DIR/qwen3_8_27b/`。 | `69` 个 `.pt` 文件全量 SHA-256 与 dtype/shape 核验通过，`0` Vision/`0` MTP/`0` `.tmp`，`tokenizer` 与 `transformers 5.17.0` `12/12` 精确匹配；`auditor_m4` `CLEAN`。 |
| 4 | `2026-12-04T03:34:54Z` | **P2.1 契约方案 1（64 层双参考验收）** | 保持 `FROZEN_P2_THRESHOLDS` 零改动；新增 `P21FullModelDualReferenceContract`：vs CPU FP32（`rel_l2 <= 0.06, cos >= 0.998, top_k >= 0.80, argmax=True`）、vs 同精度 CPU BF16（Prefill `rel_l2 <= 0.03, cos >= 0.999, top_k >= 0.80, argmax=True`）、64 层逐层隐层（`L0..L63` `rel_l2 <= 0.03, cos >= 0.995`；`L0..L3 mismatch_ratio <= 1e-3`；`L4..L63` 披露原始 `mismatch_count/numel`）。 | Prefill `T=17`、`T=130`、`python_code` 及 `L0..L63` 全部满足双参考与逐层约束（`L0..L63 max_rel_l2 = 0.025526 <= 0.03`, `L0..L3 mm = 0/87040`）。 |
| 5 | `2026-12-04T06:37:37Z` | **P2.1 契约方案 A（Decode BF16 边界与 Callable 约束）** | 保留 `FROZEN_P2_THRESHOLDS` 与 Prefill 同精度 BF16 `<= 0.03` 不变；依据 **`task-599` CPU 消融证据**，仅对 64 层 Decode 步新增 `matched_bf16_decode_logits_max_rel_l2 = 0.045`；Test 3 Callable 断言对齐 `prepare == 31` / `<= 35`（`<< 64`）。 | `32/32` 连续 Decode 步 `100% argmax=True`、`top_k >= 0.80`、最大 `vs_cpu_bf16 rel_l2 = 0.039909 <= 0.045`（`DEC_06..31` 回落至 `0.006170..0.019963`）；Callable `31..35 <= 35 << 64`。 |

---

## 3. Reproduction and evidence / 复现与证据

### 3.1 Software, Hardware & Verified Weight Inventory

- **硬件与系统**：`Ascend950PR`（`npu:0` Health `OK`，`128 GiB` HBM = `137,438,953,472` B；`pr_count = 3, dt_count = 0`；Ubuntu 24.04.5 LTS，CANN `9.3.0` `V100R001C13B066`，Driver `25.7.rc1`，Cgroup 内存上限 `32.0 GiB`）。
- **软件栈**：Python `3.12.3`（`$AIL_VENV`，`PYTHONNOUSERSITE=1`）、`torch 2.10.0+cpu`、`ptoas 0.79`、`pypto@79e2fb55b3d9b228b699f51acd5ea78219e7d674`、`simpler@dcb6a367f1783d8582e182fa4374b820e5039b73`、`pto_isa@45435c0624c1d0d056bf38aa60d4f56dc0ef3b6b`、`pypto_lib@c8a48d1240f1dfde6d65f1079a1aad59e725b408`、`AgentGates@dd689d6b6fafdf1d663b8b811dd7d1fffdf680cd`。
- **权重与分词器清单（`$AIL_WEIGHTS_DIR/qwen3_8_27b/`，`Qwen/Qwen3.8-27B @ 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`）**：
  - **Option B 缓存/新增（L0–3，6 个 `.pt` 文件，53 张量，`3,044,149,568` B Payload）**：
    - 复用：`linear_attn_layer0.pt`（`9` Tensor, `231,752,128` B, SHA-256 `81cf899ce02ed0761db57a2d7b82ff8bc0f32bde6aa5df80f2a28182aacf2098`）
    - 新增 `44` Tensor（`2,812,397,440` B）：`layer0_norms.pt`（`2`, `20,480` B）、`layer0_mlp.pt`（`3`, `534,773,760` B）、`layer1.pt`（`14`, `766,546,368` B）、`layer2.pt`（`14`, `766,546,368` B）、`layer3.pt`（`11`, `744,510,464` B）。
  - **Gate 2 新增全量文本权重（63 个 `.pt` 文件，798 张量，`50,747,847,360` B Payload）**：`embed_tokens.pt`（`2,542,796,800` B）、`final_norm.pt`（`10,240` B）、`lm_head.pt`（`2,542,796,800` B）、`layer4.pt`..`layer63.pt`（`60` 层 `795` Tensor, `45,662,243,520` B，含跨 Shard 层 `4, 15, 21, 29, 37, 45, 53, 61`）。
  - **全量文本汇总（`p2_1_text_inventory_manifest.json`）**：`69` 个 `.pt` 文件、`851/851` BF16 文本张量、`53,791,996,928` B Payload（`50.0977 GiB`）、`53,792,349,753` B `.pt` 文件磁盘占用、`0` Vision 张量、`0` MTP 张量、`0` 残留 `.tmp`；根分区剩余 `1,378,004,951,040` B（`1,283.37 GiB` 可用，`>= 100 GiB` 安全裕度通过）。
  - **Tokenizer 资产**：`tokenizer.json`（`12,809,320` B, SHA-256 `0997f410...`）、`tokenizer_config.json`（`17,928` B）、`generation_config.json`（`202` B）；`Qwen38Tokenizer` 与 `transformers 5.17.0` `AutoTokenizer` 在中/英/Python/特殊 Token/空白等 `12/12` 用例上 `encode`/`decode` 完全一致。

### 3.2 Summary Verification Matrix (M0–M5 & Tier 5)

| Case ID | Class | Target | Revision | Command / Raw Evidence | Outcome | Numeric Result / Reason |
|---|---|---|---|---|---|---|
| `P2.0-M0` (Spec/Golden/CPU) | required | Host CPU | `cf3464cbae` | `pytest tests/p2/test_p2_r0_spec_and_golden_cpu.py -v` & `ail-npu-cpu` (`fda3a5a5` / Rev `ead92195`) | `PASS` | `9/9 PASS`；`transformers 5.17.0` `max_abs=0.0`（Attn/Norm/RoPE/MLP/FullAttn层）；23-Callable 台账；`ail-npu-cpu PASS` |
| `P2.0-M1` (Gated FullAttn A5) | required | PR `npu:0` | `9f570bbadb` | `pytest -m npu tests/p2/test_attn_a5.py` + CPU `13/13` + `ail-npu-cpu` (`d7e54a6b` / Rev `31e80366`) | `PASS` | `3/3 PASS`（`T=1,17,19,64,128,130` + `18` Decode + KV边界 `70..73` + 跨层共享 `10` Callables，`rel_l2<=0.00603`, `cos>=0.999982`, `mm=0`） |
| `P2.0-M2` (FFN/Norm/Res/TokenIO A5) | required | PR `npu:0` | `f7240bfaa3` | `pytest tests/p2/test_mlp_norm_a5.py` + CPU `15/15` + `ail-npu-cpu` (`f85d2515` / Rev `97c47e08`) | `PASS` | `9/9 PASS`（`rmsnorm_zc/1c`, `residual_add`, `swiglu_mlp`, 2层共享, `embed`/`lm_head`/`argmax`，`10` 核心 Callables，`h2d=0` on dev buf） |
| `P2.0-M3A` (合成 LLLA + P1回归) | required | PR `npu:0` | `f093c66833` | `tests/p2/test_decoder_layers_a5.py` + P1 `test_gdn_block_resident.py` + `ail-npu-cpu` (`18ef938c` / Rev `031a9ea4`) | `PASS` | `27/27` P2 CPU、`3/3` Decoder NPU (`29` Callables, `inter_layer_h2d/d2h=0`, `rel_l2<=0.00586`, `mm=0`)、P1 回归 `1/1 PASS` (`69.32s`) |
| `P2.0-M3B` (真实 L0–3 + 契约方案1) | required | PR `npu:0` | `ecd0621305` | `test_decoder_layers_real_a5.py` + `test_decoder_layers_a5.py` + P1 回归 + `ail-npu-cpu` (`a1536db9` / Rev `ff18122f`) | `PASS` | Real `3/3` (`287.41s`, max `mismatch_ratio=0.000221 <= 1e-3`, `29` Callables)、Synth `3/3` (`0` mismatch)、P1 回归 `1/1` (`69.17s`), Auditor `CLEAN` |
| `P2.1-M4` (64L全模型 + 双参考 + 剖析) | required | PR `npu:0` | `9402411087` | `pytest -m npu tests/p2/test_qwen3_8_full_a5.py` + `ail-npu-cpu` (`091b1322` / Rev `1aff13ea` / Aud `d7b9ae3b`) | `PASS` | `3/3 PASS`（Worker `2584.52s` `VmHWM=3.29 GiB`；Reviewer `2558.21s` `VmHWM=3.31 GiB`；Auditor Solo Test 3 `1174.28s` `VmHWM=3.275 GiB`；Challenger `VmHWM=3.17 GiB`） |
| `P2.1-M5-E2E` (Tiers 1–4 严格全量) | required | PR `npu:0` | `39a166fe0c` | `AIL_P2_E2E_STRICT=1 pytest tests/e2e/p2/`（Window A + Window B）+ `ail-npu-cpu` (`d687088c` / Rev `15e99b99` / Aud `4178f466`) | `PASS` | **`138/138 PASS`**（`55+57+20+6`, `0` fail, `0` skip；Reviewer Window A `112/112` `1778.27s` `VmHWM=3.678 GiB` + Window B `26/26` `2761.49s` `VmHWM=5.066 GiB`；Auditor Tier 4 `6/6` `2357.94s` `VmHWM=4.815 GiB`, HBM `53,207 MB`） |
| `P2.1-M5-T5` (`R1` Tier 5 Card 0) | required | PR `npu:0` | `8a4b46f8fa` | `test_tier5_adversarial.py` + `test_qwen3_8_full_a5.py` + `ail-npu-cpu` (`2ee1634a` / Rev `fd7a6e72`) | `PASS` | Tier 5 **`12/12 PASS`**（Worker `625.37s`; Reviewer `645.27s`, `VmHWM=3.523 GiB`）；`test_qwen3_8_full_a5.py` **`10/10 PASS`**（`2401.89s`, `VmHWM=4.386 GiB`）；`0` 残留进程 |
| `P2.1-M5-T5-R2/R3` (`R2-1` 修复终态) | required | Host CPU | `338de94a28` | `pytest -m "not npu" tests/p2/ tests/e2e/p2/` + `make test-cpu` + `test_contracts_and_oracles_e2e.py` + `ail-npu-cpu` (`2a0d6ddb` / Rev `8dfa7bc2`) | `PASS` | P2+E2E CPU **`130/130 PASS`**（`0` skip）；`make test-cpu` **`50 passed, 5 skipped`**¹；Contract E2E **`10/10 PASS`**；`challenger_t5_r3` **`NO_REMAINING_GAPS`**；`reviewer_t5_r2` **`APPROVE`** |
| `Final-Clean-Rev-Gate` (终验闭环) | required | CPU + `npu:0` | `239880bf65` | `reviewer_final`（4 窗口 E2E+Tier5+P1+64L）、`auditor_final`（Run1+Run2）与独立 `teamwork_victory_auditor` 串行执行 | `PASS` | `reviewer_final APPROVE`（`112/112` `1738.07s` `7.573 GiB` + `26/26` `2855.2s` `7.818 GiB` + `13/13` `706.01s` `5.218 GiB` + `10/10` `2451.48s` `5.44 GiB`）；`auditor_final CLEAN`（Tier5 `12/12` `668.72s` `3.320 GiB` HBM `53,215 MB` + Tier4 `6/6` `No process`）；`victory_auditor VICTORY CONFIRMED`（`50p/5s`, `130p`, `10p`, `ail-npu-cpu 7e5c7e21`, Tier5 `12/12` `630.12s` `3.2764 GiB`, Tier4 `6/6` `2480.73s` `4.7213 GiB`） |
| `P0-DT` | probe | Ascend950DT | — | `runners.doctor --strict-npu --json` / `agent-gates probe-devices` | `NOT_RUN` | 主机 `dt_count=0`（仅 `3` 张 `Ascend950PR`），按 `AGENTS.md` 非阻塞 |
| `MULTI-CARD-LIVE` | probe | `npu:1/2` PR | — | `agent-gates probe-devices` | `NOT_RUN` | `npu:1/2` 本轮未启用（探针超时/前置隔离），全部测试串行于授权单卡 `npu:0` |

> **¹ `make test-cpu` 5 处 skip 说明**：在 Linked Worktree `p2-integ` 中运行 `make test-cpu` 时，`tests/p1/` 按仓库根目录父目录探查可选 `.ail_deps/pypto-lib` 与 `linear_attn_layer0.pt` 导致 `5` 处 P1 路径跳过（`0` 失败）；`tests/p2/` + `tests/e2e/p2/` 非 NPU 测试集共 `130/130 PASS`、`0` skip。

### 3.3 Real-Weight Numerical Evidence & Raw `mismatch_count / numel`

#### (A) P2.0 M3 Part B 真实 L0–3 实测数据（`ecd0621305`, `real_bf16_max_mismatch_ratio = 1e-3`, `$AIL_EVIDENCE_DIR/p2_m3_real/p2_m3_real/*.json`）

| 场景 / 层级 | 序列配置 | `mismatch_count / numel` (`mismatch_ratio`) | `rel_l2` | `cos_sim` | 状态与契约核验 |
|---|---|---|---|---|---|
| Real Layer 0 GDN | `T=1, 17, 64, 130` + `16` Decode + `conv`/`rec` 状态 | 全部 **`0/5120 .. 0/786432`** (`0.000000`) | Prefill `<= 0.003952`；Dec `<= 0.019397`；`conv <= 0.001680`；`rec <= 0.003168` | `>= 0.99992948` | `PASS` (`29` Callables) |
| Real Layer 3 FullAttn | `T=1` + `16` Decode | `0/5120` (`0.000000`) | `0.004297` (Pre) / `<= 0.005905` (Dec) | `>= 0.99998260` | `PASS` |
| Real Layer 3 FullAttn | `T=17` / `T=64` / `T=130` + `16` Decode | Pre: `1/87040` (`0.000011`), `2/327680` (`0.000006`), `2/665600` (`0.000003`)；Dec `T=64`: `max 1/5120` (`0.000195`)；`k/v_cache`: `0/149504` | Pre `<= 0.005456`；Dec `<= 0.007236`；`k_cache <= 0.000998`；`v_cache <= 0.000084` | `>= 0.99997520` | `PASS` (`<< 1e-3`) |
| Real 4L LLLA (`T=17`) | `L0..L3` | 全部 **`0/87040`** (`0.000000`) | `0.002739..0.003295` | `>= 0.99999483` | `PASS` |
| Real 4L LLLA (`T=64` 常驻) | 设备缓冲输入输出 | `1/327680` (`0.000003`) | `0.003259` | `0.99999469` | `PASS` (`h2d=0, d2h=0`) |
| Real 4L LLLA (`Req1 T=130`) | `L0` / `L1` / `L2` / `L3` | `21/665600` (`0.000032`), `20/665600` (`0.000030`), `23/665600` (`0.000035`), `27/665600` (`0.000041`) | `0.003599` / `0.003685` / `0.004443` / `0.004140` | `>= 0.99999013` | `PASS`（PyTorch CPU BF16 对照 `L3` 为 `2224/665600`） |
| Real 4L LLLA (`Req1 16 Decode`) | `pos=130..145` (`L0..L3`) | `L0 0/5120`, `L1 0/5120`, `L2 max 1/5120` (`0.000195`), `L3 max 1/5120` (`0.000195`) | `0.006535..0.008629` | `>= 0.99998689` | `PASS` |
| Real 4L LLLA (`Req1 Final States`) | `L0..L2 conv/rec` + `L3 K/V` | GDN `0/30720`, `0/786432`；`L3 k_cache`: **`27/149504`** (`0.000181`), `L3 v_cache`: **`33/149504`** (`0.000221`) | GDN `0.001652..0.006944`; `K 0.006451`; `V 0.007882` | `>= 0.99996894` | `PASS` (`0.000221 << 1e-3`) |
| Real 4L LLLA (`Req2 Reset`) | `T=17` + `4` Decode + 溢出恢复 | 全部 **`0/87040`** / **`0/5120`** (`0.000000`) | `0.003566` (Pre) / `<= 0.006052` (Dec) | `>= 0.99999257` | `PASS` |

#### (B) P2.1 M4 完整 64 层双参考与逐层隐层证据（`9402411087`, `$AIL_EVIDENCE_DIR/p2_1/{p2_m4_full,reviewer_m4}/`）

1. **64 层逐层隐层（`T=17` vs CPU FP32 Golden，`numel = 87,040`/层，`nan_inf_count = 0`）**：
   - 契约总评 `p2_1_option1_64l_hidden_states`：**`passed = True`**，`failed_layers = []`，`max_rel_l2 = 0.025526 <= 0.03`（峰值 `L54`），`min_cos_sim = 0.999702 >= 0.995`（最低 `L55`），`L0..L3 max_early_mismatch_ratio = 0.0 <= 1e-3`。
   - 分层原始 `mismatch_count / numel` 披露：
     - `L0..L3`：`0/87040` (`0.000000`)，`rel_l2 = 0.001898, 0.001924, 0.003370, 0.002855`，`cos = 0.999998..0.999994`；
     - `L4..L18`：`0..69/87040` (`0.000000..0.000793`)，`rel_l2 = 0.003237..0.007127`，`cos = 0.999995..0.999975`；
     - `L19..L49`：`148..3679/87040` (`0.001700..0.042268`)，`rel_l2 = 0.008552..0.014622`，`cos = 0.999964..0.999893`；
     - `L50..L63`：`4713..20234/87040` (`0.054148..0.232468`)，`rel_l2 = 0.014974..0.025526`，`cos = 0.999702..0.999888`（`L63` 收敛至 `rel_l2 = 0.015541`, `cos = 0.999879`）。
2. **64 层 Logits 双参考对拍（Prefill & 32 步连续自回归 Decode）**：
   - `T=17` Prefill (`dual_pass = True`)：`vs_cpu_bf16` (`rel_l2=0.005079 <= 0.03`, `cos=0.999988`, `top_k=1.0`, `argmax=True`, `max_abs=0.171875`, `margin=3.6875`)；`vs_cpu_fp32` (`rel_l2=0.005539 <= 0.06`, `cos=0.999988`, `top_k=1.0`, `argmax=True`, `max_abs=0.125`, `margin=3.75`)。
   - `T=130` 非对齐 `>=128` Prefill (`dual_pass = True`)：`vs_cpu_bf16` (`rel_l2=0.016385 <= 0.03`, `cos=0.999874`, `top_k=1.0`, `argmax=True`, `max_abs=0.296875`, `margin=17.3125`)；`vs_cpu_fp32` (`rel_l2=0.017890 <= 0.06`, `cos=0.999866`, `top_k=0.80`, `argmax=True`, `max_abs=0.34375`, `margin=17.25`)。
   - `32` 步连续 Decode（`pos=130..161`，**`32/32 PASS`**，`decode_32_h2d_bytes = 128` = `4 B/step`）：
     - 双参考全步满足 **`argmax_match = True`（32/32 = 100%）** 与 **`top_k_overlap >= 0.80`（0.80–1.00）**；
     - `vs_cpu_bf16`：`rel_l2` 范围 `0.006170`（`DEC_24`）.. `0.039909`（`DEC_05`），`cos >= 0.999208`，其中 30/32 步 `<= 0.027703`（`DEC_06..DEC_31` = `0.006170..0.019963`），仅 `DEC_04`（`0.039881`）与 `DEC_05`（`0.039909`）位于 `[0.03, 0.045]`；
     - `vs_cpu_fp32`：`rel_l2` 范围 `0.006965`..`0.050381`（`<= 0.06`），`cos >= 0.998797`（`>= 0.998`）。
   - **`task-599` CPU 消融对比证据（Option A `0.045` 裁决依据）**：CPU 消融直接证明 `DEC_04`（`</think>`）与 `DEC_05`（`\n`）属于 64 层 BF16 矩阵乘累加高敏感点——即便两个纯 PyTorch CPU BF16 参考之间（`Mix_vs_TrueBF16`）在 `DEC_04/05` 也产生 `0.03890` / `0.04532` 的 `rel_l2`（而 `TrueBF16_vs_FP32` 为 `0.03052` / `0.05448`）；Card 0 NPU 实测误差 `0.039881` / `0.039909`（`cos >= 0.999208`, `top_k=1.0`, `argmax=True`）不高于 PyTorch CPU BF16 内禀离散度，并在 `DEC_06..DEC_31` 迅速回落至 `0.006170..0.019963`。
   - `python_code` 提示词 Prefill (`dual_pass = True`)：`vs_cpu_bf16` (`rel_l2=0.021350 <= 0.03`, `cos=0.999773`, `top_k=1.0`, `argmax=True`)；`vs_cpu_fp32` (`rel_l2=0.039692 <= 0.06`, `cos=0.999224`, `top_k=1.0`, `argmax=True`)。
3. **两请求 Reset / 隔离 / 溢出与真实自然语言生成**：
   - `Test 2`：`req1` 重跑与初跑 Token 完全一致（`req1_tokens_match_exact = True`），Logits 差异 `max_abs = 0.0, rel_l2 = 0.0, cos_sim = 1.0, top_k_overlap = 1.0, argmax_match = True`；`max_seq=160` 溢出抛 `ValueError` 并使状态失效（`RuntimeError`），`reset(state)` 后洁净恢复。
   - `Test 3` 贪心生成实测输出：
     - `en_math` (`33+32 tok`): `'180 (15 × 10 = 150; 15 × 2 = 30; 150 +'`
     - `zh_qa` (`23+42 tok`): `'线性注意力通过引入核函数近似或重排计算顺序，将标准注意力机制中 $O(N^2)$ 的时间复杂度降低至 $O(N)$，从而实现对长序列的高效处理。'`
     - `python_code` (`27+48 tok`): `'```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    if n == 2:\n        return True\n    if n % 2 == 0:'`

### 3.4 HBM Residency, Host `VmHWM` & Latency Breakdown (Solo vs Contended)

> 遵循规则 `.agents/rules/20-validation.md`：**独占窗口（Solo）** 标为正式性能基线，**共享窗口（Contended）** 标为参考性探索数据，二者严格分离披露。

| 指标类别 | 指标名称 | 独占基线 — Solo Card 0 (`auditor_m4`, `task-116`, `150` decode steps) | 共享参考 — Contended Card 0 (`worker_m4_runner`, `shared(2)`, `222` decode steps) |
|---|---|---|---|
| **Prefill 性能** | `prefill_latency_ms` (`134` tok 非64对齐) | **`27,423.94 ms`** (**`4.886 tok/s`**) | `29,238.10 ms` (`4.583 tok/s`) |
| **Decode 性能** | `decode_latency_ms` (单步均值 / 吞吐) | **`2,710.55 ms/step`** (**`0.369 tok/s`**) | `2,919.74 ms/step` (`0.342 tok/s`; `min 2,718.67`, `max 3,380.11`) |
| **Decode 6 维拆分** | `gdn_48_layers` (48 层 GDN) | **`952.21 ms` (`35.13%`)** | `1,022.13 ms` (`35.01%`) |
| | `ffn_64_layers` (64 层 SwiGLU) | **`784.88 ms` (`28.96%`)** | `846.46 ms` (`28.99%`) |
| | `norm_residual_129n_128r` (`129` Norm + `128` Res) | **`679.82 ms` (`25.08%`)** | `734.54 ms` (`25.16%`) |
| | `full_attention_16_layers` (16 层 FullAttn) | **`273.59 ms` (`10.09%`)** | `295.47 ms` (`10.12%`) |
| | `lm_head_embed_argmax` | **`19.65 ms` (`0.73%`)** | `20.70 ms` (`0.71%`) |
| | `host_runtime_dispatch_overhead` | **`0.40 ms` (`0.015%`)** | `0.43 ms` (`0.015%`) |
| **初始化与编译** | `prepare()` 编译注册 / `load_weights()` | `44.43 s` (`31` Callables) / `197.65 s` | `54.87 s` (`54,873.62 ms`) / `205.14 s` (`205,135.82 ms`) |
| **HBM 常驻容量** | `resident_weights_bytes` / `measured_resident_weight_bytes` | `53,791,996,928` B (`50.10 GiB`) / `53,792,193,664` B | `53,791,996,928` B (`50.10 GiB`) / `53,792,193,664` B |
| | `hbm_before_load` -> `hbm_after_load` (`hbm_delta`) | `8,533,311,488` -> `61,905,829,888` (`53,372,518,400` B = **`49.71 GiB`**) | `8,247,050,240` -> `61,904,781,312` (`53,657,731,072` B = `49.97 GiB`) |
| | `hbm_free_after_load` / `device_total_hbm` | `75,533,123,584` B / `137,438,953,472` B (`128 GiB`) | `75,534,172,160` B (`70.35 GiB`) / `137,438,953,472` B |
| | State (`48` GDN + `16` KV `max_seq=512`) / Workspace / Temp | `156,893,184` B GDN (`5,898,240` conv + `150,994,944` rec) + `33,554,432` B KV = `190,447,616` B (`181.63 MiB`) | 同左 + `shared_workspace = 13,091,840` B (`12.49 MiB`) + `runtime_temp = 24,479,176` B (`23.35 MiB`) |
| **Host/Device 流量** | `inter_layer_h2d` / `inter_layer_d2h` | **`0` / `0`** | **`0` / `0`**（全程 `total_h2d = 56,243,687,228`, `total_d2h = 127,354,880`） |
| | `last_prefill` / `last_decode` H2D & D2H | Prefill: `536 B` H2D, `496,640 B` D2H；Decode: **`4 B`** H2D, `496,640 B` D2H | Prefill: `536 B` H2D, `496,640 B` D2H；Decode: **`4 B`** H2D, `496,640 B` D2H |
| | `last_decode_host_launches` / `registered_callables` | `947` / `31` (`<= 64`) | `947` (`last_prefill 7,658`, `total 426,951`) / `35` (`<= 64`) |
| **Host 峰值内存** | `VmHWM` / `VmRSS`（上限 `< 12 GiB`） | **`3.275 GiB`** (`3,516,530,688` B) / `0.80 GiB` | `3.29 GiB` (`3,536,027,648` B) / `0.83 GiB` |

> **其他阶段 Host `VmHWM` 与 E2E 实测补充**：`reviewer_m4` M4 `3/3` 为 `3.31 GiB`（`3,553,337,344` B）；`challenger_m4` 为 `3.17 GiB`（`3,402,887,168` B）；`reviewer_m5_e2e` Window A（Tiers 1–2 `112/112` `1778.27s`）为 `3.678 GiB`（`3,856,700 KiB`）、Window B（Tiers 3–4 `26/26` `2761.49s`）为 `5.066 GiB`（`5,312,112 KiB`）；`auditor_m5_e2e` Tier 4（`6/6` `2357.94s`）为 `4.815 GiB`（`5,048,936 kB`，`npu-smi info -t proc-mem -i 0` 实测 `53,207 MB` HBM）；`worker_t5_r1` `test_qwen3_8_full_a5.py` `10/10` 为 `4.386 GiB`（`4,709,773,312` B）；`reviewer_t5_r1` Tier 5 `12/12` 为 `3.523 GiB`（`3,694,552 KiB`）。全部远低于 `12 GiB` 红线，且每轮结束后 `npu-smi info -t proc-mem -i 0` 均确认 `No process in device.`。

### 3.5 AgentGates Gate Receipts Ledger (`ail-npu-cpu` & Doctor / P1 回归)

| Milestone | Revision | Gate / Command | Run ID / Execution ID | Outcome |
|---|---|---|---|---|
| M0 | `cf3464cbae` | `agent-gates run-pool --gate ail-npu-cpu --verify-requirements` | Worker `fda3a5a50e552fa5eb54593e15364a09` / Rev `ead92195caa182013c510ce41ff8fb59` | `PASS` (`satisfied=true`) |
| M1 | `9f570bbadb` | `agent-gates run-pool --gate ail-npu-cpu --verify-requirements` | Worker `d7e54a6b5b4ab8f68591ac1647a28288` / Rev `31e80366c9e455fa28b7d89f8a6becb6` | `PASS` (`satisfied=true`) |
| M2 | `f7240bfaa3` | `agent-gates run-pool --gate ail-npu-cpu --verify-requirements` | Worker `f85d25157ea18ffdad4622208669455d` / Rev `97c47e08a0d0e0602ec4015a9f38ca26` | `PASS` (`satisfied=true`) |
| M3 Part A | `f093c66833` | `agent-gates run-pool --gate ail-npu-cpu --verify-requirements` | Worker `18ef938ca4cb2e861acf2c4a49d4f24f` / Rev `031a9ea4e52322cd61048ae9df8d7527` | `PASS` (`satisfied=true`) |
| M3 Part B | `ecd0621305` | `agent-gates run-pool --gate ail-npu-cpu --verify-requirements` | Worker `a1536db96eadbe3e07207a2f86ab989a` / Rev `ff18122f926a6090fd157907c944db80` | `PASS` (`satisfied=true`) |
| M4 | `9402411087` | `agent-gates run-pool --gate ail-npu-cpu` | Worker `091b132228a764faa0d837797d8d80ab` (`exec 3b47f710...`) / Rev `1aff13ea9b3ee5633dc09ccd3a89203e` (`exec 8c0efd51...`) / Aud `d7b9ae3b77dd9b5fc376a6ae6432b681` (`exec 371cd0a2...`) | `PASS` (`50 passed, 5 skipped`) |
| M5 Phase 1 | `39a166fe0c` | `agent-gates run-pool --gate ail-npu-cpu` | Worker `d687088cd15624e19bd0a56de83f3d77` (`exec a0f97382...`) / Rev `15e99b995d04e66c2e26f024b4a95762` (`exec e50c9eb4...`) / Aud `4178f466ca8d1bc76173c145a15ba864` (`exec abc06f89...`) | `PASS` (`50 passed, 5 skipped`) |
| M5 Phase 2 (R1) | `8a4b46f8fa` | `agent-gates run-pool --gate ail-npu-cpu` | Worker `2ee1634a2eb9f38c21ff84cb6a63c976` (`exec d93c3b81...`) / Rev `fd7a6e72ff90af791e05a03067f36de8` (`exec 62db3cde...`) | `PASS` (`50 passed, 5 skipped`) |
| M5 Phase 2 (R2) | `338de94a28` | `agent-gates run-pool --gate ail-npu-cpu` | Worker `2a0d6ddbc77c18cf89a0104e829dc083` / Rev `8dfa7bc20bddab2020b654cfdd4ce71d` (`exec 6f02aa3c...`) | `PASS` (`50 passed, 5 skipped`) |
| Final-Clean-Rev (`victory_auditor`) | `239880bf65` | `agent-gates run-pool --gate ail-npu-cpu` + Card 0 W1/W2 | `runId 7e5c7e213dcd7ac9cbc434874b087488` (`exec d37bd04d7058aea5bfbf2a06b8b02fa3`) + `reviewer_final` / `auditor_final` | `PASS` (`VICTORY CONFIRMED` / `APPROVE` / `CLEAN`) |
| P1 回归（NPU & E2E） | `ecd0621305` / `39a166fe0c` | `tests/p1/test_gdn_block_resident.py -k test_npu_p1_e2e_real_layer0_full_block_prefill_decode_32` & `T1-F6-05` | AgentGates `open_device_window("0")` | `PASS` (`1/1 PASS` `69.17s` + `T1-F6-05 PASS`) |
| 环境体检 (`Doctor`) | `9402411087`..`8a4b46f8fa` | `python -m runners.doctor --strict-npu --json` | M4 / M5 Window 内部检查 | `PASS` (`python_isolation`, `cann_toolchain`, `hw_native_stack` 全 `PASS`, `dt_count=0`) |

---

## 4. Conclusion and human decision / 结论与人工决策

- **Foundation status**: **`ACCEPTED`**（`2026-12-05T06:50:58+08:00`）
  - **P2.0（M0–M3 @ `ecd0621305`）**: **`COMPLETE`** — 已完成 `Qwen/Qwen3.8-27B @ 1d4bf0f2` 规范冻结、`transformers 5.17.0` CPU 参考对拍、Gated FullAttn、FFN/RMSNorm/Residual/TokenIO、GDN 共享执行器、L0–3 真实权重验证与 P1 无回归。
  - **P2.1（M4 @ `9402411087`，M5 Tiers 1–4 @ `39a166fe0c`，M5 Tier 5 @ `338de94a28`）**: **`COMPLETE`** — 已完成 `851/851` 全量 BF16 文本权重单份加载（`50.10 GiB`）、64 层单请求常驻执行、双参考与逐层数值对拍、32 步连续自回归 Decode、两请求隔离复位、EN/ZH/Python 自然语言生成、`138/138` 严格黑盒 E2E 与 `12/12` Tier 5 对抗加固，全程 Host `VmHWM <= 7.818 GiB << 12 GiB`、Callable `31..35 << 64`、层间 H2D/D2H 均为 `0`。
- **Research / Hardware probe status**:
  - `Ascend950DT` (`P0-DT`): **`NOT_RUN`**（主机 `dt_count=0`，`pr_count=3`，按 `AGENTS.md` 非阻塞）。
  - `MULTI-CARD-LIVE` (`npu:1/2`): **`NOT_RUN`**（本轮全部实机测试串行于授权单卡 `Ascend950PR npu:0`）。
- **Independent reviewer & forensic auditor status**:
  - 里程碑阶段 `M0`–`M4`、`M5 Phase 1`（`39a166fe0c`）均已通过独立 Reviewer（`APPROVE`）、Challenger（`CONFIRM` / `PASS`）与 Forensic Auditor（`CLEAN`）三方验证；
  - `M5 Phase 2` 最终代码修订版 `338de94a28` 已通过 `challenger_t5_r3`（`NO_REMAINING_GAPS`）与 `reviewer_t5_r2`（`APPROVE`，CPU + 全量检查）；
  - **最终干净修订版闭环验证（`239880bf65`）**：**已完成闭环 `PASS`**——`reviewer_final` 在 4 个 Card 0 窗口实现 **`161/161 PASS`** 并给出 **`APPROVE`**；`auditor_final` 在 Phase 1–3（含 Card 0 Run 1 Tier 5 `12/12` 与 Run 2 Tier 4 `6/6`）给出 **`CLEAN`**；独立零上下文 `teamwork_victory_auditor`（`02dd5430`）独立重跑 CPU（`make test-cpu 50p/5s`, `130p`, `10p`, `ail-npu-cpu 7e5c7e21`）与 Card 0（`doctor PASS`, Tier 5 `12/12 PASS` `630.12s`, Tier 4 `6/6 PASS` `2480.73s`）后正式给出 **`VICTORY CONFIRMED`**。
- **Recommended next scope & tradeoffs**:
  1. 项目负责人已签批 `ACCEPTED` 并授权本地 `ff-only` 合入 `main` 与清理工作树（暂不推送远端，不提前启动 P3 或 MK3）。
  2. 后续优化方向提示（非 P2 阻塞项）：当前单卡 Decode 延迟为 `2,710.55 ms/step`（Host Dispatch 占比仅 `0.015%`，耗时集中于 64 层串行 Kernel 执行：GDN `35.13%`、FFN `28.96%`、Norm/Res `25.08%`、FullAttn `10.09%`），可作为后续独立 P3/MK3 性能优化阶段的输入基线。
- **Human acceptance: `ACCEPTED`**（`2026-12-05T06:50:58+08:00`）
