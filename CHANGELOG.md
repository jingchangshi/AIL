# Changelog

## AIL v0.4 P5 Default Production Path Promotion & AgentGates CPU Gate Extension (`ACCEPTED`) — 2026-12-11

- **人工验收与收口结论**：
  - 项目负责人正式 **`ACCEPTED`** P5 默认生产路径升格专项（AIL `feat/p5-default-prod @ 58090d62`）与外部 `AgentGates ail-npu-cpu` P5/P6 扩展（`feat/ail-npu-cpu-p5-p6 @ f02e9478`, `manifest.json` SHA-256 `eb2b9684...`），并完成双仓本地 `ff-only` 合入各自 `main`、推送 `origin/main` 与临时 Worktree 清理。
  - 双仓联合定版核验：`make test-cpu` **`264 passed, 136 deselected in 101.25s`**（独立审阅重跑 `264 passed in 121.22s`）、`AgentGates` `unittest tests/test_adapters_ail_npu.py` **`25 tests OK in 72.009s`**（独立重跑 `25 OK in 105.290s`）、`AgentGates ail-npu-cpu` **`PASS`**（`runId=91763db16249103db6870a1b5ceb60d7`, `264/264`, 已覆盖 `tests/p5`+`tests/p6`）、`Ascend950PR Card 2` `ail-npu-serving` **`PASS`**（`runId=80ca0e62250b5caf59ae89fdc2e8d4e3`, P3+P4 `2/2` `532.98s`）、`ail-npu-model` smoke **`PASS`**（`runId=35762761f1e3fb9207907e2a8629327c`, `7/7 + smoke PASS`）及冷启动独立审阅 **`VERDICT: APPROVE`**（`0 Critical / 0 Important / 0 Minor`）。
  - `Ascend950DT`（`P0-DT`：`dt_device_count=0`）与 P7 均继续严格标注为 **`NOT_RUN`**。
- **核心默认化交付（`13 files, +200/-58`）**：
  - **Runner 与 Serving 默认启用（`ail/backends/pypto/{qwen3_8_runner,serving_adapter,batched_adapter}.py`, `ail/serving/app.py`）**：`PyPTOQwen38Runner.__init__` 新增 `use_llla_block_decode: bool | None = None` 自动解析策略（`percounter` + `use_layer_composite=True` + `LLLA_PATTERN` 时自动开启，非 `percounter`/非 LLLA 安全回退 `False`，显式 `True` 维持 fail-closed）；`PyPTOQwen38ServingAdapter`、`PyPTOQwen38BatchedServingAdapter` 与 `ail/serving/app.py` 默认开启 `use_llla_block_decode=True` / `use_batched_llla_decode=True`（CLI 支持 `--no-use-llla-block-decode` 回退），并闭合 `BatchedServingAdapter.from_weights_dir` 资源关闭保护（`P5 R1-Minor-1`）。
  - **Card 2 实机表现与回归同步**：默认 `ail-npu-serving` P3 达 `11` CIDs（HBM `57826.0 -> 57826.0 MiB`, `VmHWM=3294.3 MiB`），P4 达 `13` CIDs（`prefix_hits=1`, 3 路并发 100% 等价, HBM `59038.0 -> 59037.0 MiB`, `VmHWM=3313.1 MiB`）；`ail-npu-model` smoke 达 `197` Prefill / **`18` Decode launches**、`11/64` CIDs、Caller Decode 中位 **`63.52 ms`**（均值 `74.08 ms / 13.50 tok/s`, TTFT `716.21 ms`）、`seq_t130 32/32 PASS`（`0` NaN/Inf）。
- **审阅回执**：签署并归档 [docs/P5_default_promotion_review.md](docs/P5_default_promotion_review.md)（`ACCEPTED`），并同步更新 [docs/architecture.md](docs/architecture.md)。

## AIL v0.4 P6 (协同推理算法框架、控制循环与质量-成本 Pareto 实验, `ACCEPTED`) — 2026-12-11

- **人工验收与收口结论**：
  - 项目负责人正式 **`ACCEPTED`** AIL v0.4 P6（`2026-12-11T15:53:34+08:00`），并完成 `feat/p6-collab` 本地 `ff-only` 合入 `AIL main`、推送 `origin/main` 与临时 Linked Worktree 清理；依已批准**方案 A**，继续延后 Token-Level Logits Fusion，先行推进 P5 `use_llla_block_decode` 与 `use_batched_llla_decode` 默认生产路径升格专项 PR（含可选 `AgentGates ail-npu-cpu` 补齐 `tests/p5` / `tests/p6`），随后启动 P7。
  - `Code HEAD @ f75ab623` 全套定版核验：`make test-cpu` **`263 passed, 136 deselected in 108.50s`**（`test_p6_collaboration_cpu.py` `5/5`）、`AgentGates ail-npu-cpu` **`PASS`**（`runId=a58cdf2d680b7779e405b40c31503ddb`, `249/249`）、`cpu-sim` 互补/对抗双机制（12 题 × 6 臂, Bootstrap `2000`, `seed=42`）、`Ascend950PR Card 2` 真机 `npu-real-single-model-dual-profile`（`1 passed in 566.70s`）与两轮冷启动独立审阅 **`VERDICT: APPROVE`**（R2 重跑 CPU `263/263` 确认全部 R1 缺陷 `CLOSED`，0 Critical / 0 Important / 0 Open Minor）。
  - `Ascend950DT`（`P0-DT`：`dt_device_count=0`）与物理第二模型/双卡协同（属 P7）均严格标注为 **`NOT_RUN`**；Card 2 实测期间检测到的外部容器共享卡争用（`pre_init_card_hbm_mb=6691.0 > 6500.0`, `external_contention_detected=true`）已如实披露。
- **核心架构与实验交付（`14 files, +2524/-2`）**：
  - **协同契约层（`ail/contracts/collaboration.py`）**：定义 `CollabBudget`、`ModelRoleSpec`、`SyncResult`、`StepGenerationResult`、`CollabStepRecord`、`TaskState`、`CollabTaskResult`、`ParetoPoint`、`ParetoReport`、`CollabSessionProtocol` 与 `CollabVerifierProtocol`（保持严格有向依赖，零逆向导入）。
  - **协同控制器与前沿评估（`ail/collaboration/{session,verifier,controller,pareto}.py`）**：实现 `EngineModelSession`（最长公共前缀匹配回滚与 `ServingEngineProtocol` 增量同步）、`ExactNumericVerifier`/`StructuredChoiceVerifier`/`CallableTaskVerifier`、`TaskController`（统一驱动六臂并严格前置拦截 `max_steps`/`max_total_tokens`/`max_sync_tokens`/`max_wall_seconds`）与 `evaluate_pareto_frontier`（含精确 `(rate, cost)` 打平与缺省基线自动触发 `defer_token_level_fusion`）。
  - **基准套件与真机遥测（`experiments/collaboration/{tasks,p6_benchmark}.py`）**：`cpu-sim` 互补机制中 `dynamic_collab`（`6` Early Exit + `6` Escalated）以 `12/12`（`1.0000`）将平均 `device_seconds` 从 `single_b` `8.6766s` 降至 **`4.6862s`（`-46.0%`）**，对抗机制默认配置稳定触发 `defer_token_level_fusion`；Card 2 `Qwen/Qwen3.8-27B` 单模型双 Profile（`percounter`, `11/64` CIDs, `ail_owned_bytes_delta=0`）达成 `4/6` 匹配高预算基线且 `rejected_tokens` 显著低于 `multi_b`/`independent_fusion`。
- **审阅回执**：签署并归档 [docs/P6_review.md](docs/P6_review.md)（`ACCEPTED`），并同步更新 [docs/architecture.md](docs/architecture.md)。

## AIL v0.4 P5 (PyPTO Program 粒度合并、零拷贝槽位池与真批处理解码, `ACCEPTED`) — 2026-12-10

- **人工验收与收口结论**：
  - 项目负责人正式 **`ACCEPTED`** AIL v0.4 P5（`2026-12-10T11:21:07+08:00`），并完成 `feat/p5-opt` 本地 `ff-only` 合入 `AIL main`、推送 `origin/main` 与临时 Linked Worktree 清理；经负责人批准，`use_llla_block_decode` 与 `use_batched_llla_decode` 当前保留 `False` opt-in 默认值（后续专项 PR 升格为默认生产路径），验收后直接启动 P6。
  - `Code HEAD @ d742e876` 全套定版核验：`make test-cpu` **`258 passed, 135 deselected in 106.62s`**、`AgentGates ail-npu-cpu` **`PASS`**（`runId=80422f54ba3eec65d252d0a212b32ec1`, `249/249`）、独占 `Ascend950PR Card 2` NPU **`7 passed, 9 deselected in 572.99s`**、冷启动独立审阅（`Gemini 4 Hydrogen High`）复跑 CPU **`258/258`** 后裁决 **`VERDICT: APPROVE`**（0 Critical / 0 Important / 4 Non-blocking Minor）。
  - `Ascend950DT`（`P0-DT`：`dt_device_count=0`）与同精度 `vLLM Ascend` 对照（`VLLM-ASCEND-MATCHED`）均严格标注为 **`NOT_RUN`**。
- **核心架构与性能交付**：
  - **P5-1 4 层 LLLA Decode 与融合 LM Head（`ail/backends/pypto/p5_program_granularity.py`, `layer_composite.py`）**：将 16 组 `LLLA`（`3 × linear_attention + 1 × full_attention`）内联为 4 层合一 `@pl.jit` DAG 并融合 `final_norm + lm_head`，单请求 64 层 Decode 发射次数由 **`67` 次收敛至 `18` 次**（`11/64` CIDs，层间 `H2D/D2H=0/0`）；真实 64 层 `Qwen/Qwen3.8-27B` BF16 实测 `8/8` 步 `rel_l2=0.0, argmax=8/8`，干净延迟 **`88.77 ms (11.27 tok/s) -> 68.39 ms (14.62 tok/s)`（`1.298x`）**。
  - **P5-2 零拷贝连续槽位池与真批处理 LLLA Decode（`p5_batched_decode.py`, `backend.py`, `handles.py`, `qwen3_8_runner.py`, `batched_adapter.py`, `serving_adapter.py`, `app.py`）**：新增 `alloc_buffer_view`（基于 `ChipWorker.view_tensor` 与 `simpler.Worker` 偏移拷贝 `_worker_copy_h2d` / `_worker_copy_d2h`）、`ContiguousSlotStatePool` 与 `PyPTOBatchedLLLAExecutor`，以每批总计 **`18` 次发射**执行 `1 <= active_b <= max_slots <= 16`（`13/64` CIDs）；`B=4` 异构位置 `24/24` 点 `rel_l2=0.0, argmax=24/24`，吞吐达 `B=1` `15.92 tok/s` -> `B=4` **`58.52 tok/s`（`3.675x`）** -> `B=8` **`105.55 tok/s`（`6.628x`）**（`[STRACE]` `B=8` `host_step=79.10 ms, device_wall=53.63 ms`）。
- **审阅回执**：签署并归档 [docs/P5_review.md](docs/P5_review.md)（`ACCEPTED`），并同步更新 [docs/architecture.md](docs/architecture.md)。

## AIL v0.4 P2-PERF (Qwen3.8-27B 64 层 Layer-Composite、Resident Tail Prefill、`percounter` 默认与返工闭环, `ACCEPTED`) — 2026-12-08

- **人工验收与收口结论**：
  - 项目负责人正式 **`ACCEPTED`** AIL P2-PERF（含 Rework Findings 1–6，`2026-12-08T10:14:21+08:00`），并完成双仓本地 `ff-only` 合入 `main`（`AgentGates` `feat/p2-perf-r0-gates` @ `d50e0f17d575714c79551abf136e3952a700731d`、`59 passed, 36 subtests`；`AIL` `milestone/p2-perf` @ 代码 `c0389176` + 文档 `6e780799`，`make test-cpu` `234 passed, 126 deselected in 86.18s`，暂未推送远端或清理 Worktree）。
  - 合入 `main` 后补充执行 `agent_gates run-pool --workspace ail --adapter ail-npu --gate ail-npu-model --device-pool 2 --verify-requirements` 全量 **`PASS`**（`runId=31f6c0317bf9469254737881aaf1cd43`, `verification.satisfied=true`, `ail-npu-cpu 234/0`, `build PASS`, `device 5/0`, `model 7/0`）。
  - `Ascend950DT`（`dt_count=0`）继续保留 **`NOT_RUN`**；全部真机验证串行运行于授权单卡 `Ascend950PR` `npu:2`（`1650 MHz`, `OMP_NUM_THREADS=8`, `MALLOC_ARENA_MAX=2`）。
- **核心架构与性能优化交付（绑定 `c0389176` / `d50e0f17`）**：
  - **默认生产入口与单一编排**：`PyPTOBackend.select_default_runtime()` + `PyPTOQwen38Runner.DEFAULT_PRODUCTION_RUNTIME = "percounter"` 使无覆写默认入口直达 `percounter` + `use_layer_composite=True`（显式指定 `TMR`/`HBG` 或已用 backend 严格保留原值）；`PyPTOQwen38Runner._run_chunk_device` 统一委派 `PyPTODecoderLayerRunner.forward_layers_resident`，消除重复编排。
  - **64 层 Layer-Composite 与 Resident Tail Prefill**：将 `48` 层 GDN 与 `16` 层 FullAttn 融合为单 Launch 层级 Program（Decode `947 -> 67` launches/step；`T=134` Prefill `7,658 -> 197` launches，`tail_decode_steps=0`），14 档变长扫描（`1..257`）共享 `9 / 64` CID（`cid_growth=0`, 层间 `H2D/D2H=0/0`），Reset 隔离 `max_abs_diff=0.0`。
  - **复合层数值与状态回归修复**：在 `ail/backends/pypto/layer_composite.py` 全部 4 处 `res1` 残差路径显式先将 `acc_o` 舍入 BF16 对齐 `full_golden`，彻底修复 `seq_t130` `DEC_01`（`32/32 PASS`, `test_qwen3_8_full_a5.py 10/10 PASS`）；修复 Attn 溢出前检、GDN `T=17` 设备 `BufferHandle` 回退、单层 ping-pong 防别名及 `_config_tag` 超参编码（专项 NPU `10/10 PASS`）。
  - **同卡同口径 5 臂配对基准（`ail-npu-model-perf` `c7268b1b`, `AIL_MODEL_PERF_STEP=paired`）**：`candidate_uninstrumented` 实测 Caller TTFT **`705.98 ms`**、Decode 均值 **`75.73 ms`**（中位 **`75.41 ms`**, `IQR=1.10 ms`, **`13.204 tok/s`**），相对同口径 `r0_tmr_uninstrumented` 实现 TTFT **`13.91x`**、Decode 均值 **`41.91x`**（中位 **`38.57x`**）；`[STRACE]` 同口径实现 Host 均值 **`36.10x`**、Device Wall 均值 **`3.91x`**（中位 **`3.55x`**, `42.81 ms`, AICore `39.32 ms`），`0` NaN/Inf。
  - **真机回归与透明边界**：`ail-npu-model` smoke（`e4868bd5`, `12.92 tok/s`）与 `ail-npu-model-regression`（`fc9bcbaf`, **`78/78 PASS`**）全过；6 条冻结序列 **`198/198` argmax 与 `192/192` 自由 `runner.generate()` 100% 匹配 CPU Oracle**，`seq_t130` 与 `perf_seq_code_bit` 严格双参考 **`32/32 PASS`**；3 条必测 `PERF_SEQ_*`（`id_134` `30/32`, `en_arch` `31/32`, `zh_sched` `31/32`）与 `seq_t17`（`27/32`）严格双参考如实记为 **`PARTIAL`**（`en_arch` Step 30 经纯 CPU `v3_lin_fp32_res1_bf16` 验证系 `L50->L51` BF16/FP32 边界固有放大）。
  - **AgentGates 收口**：`ail-npu` 收紧缺失文件与缺权重 fail-closed（`CONFIG / exit 75`）、在 `smoke`/`regression`/`perf` 全模式强制 `testsSkipped == 0` 并默认导出 `OMP_NUM_THREADS=8` 与 `MALLOC_ARENA_MAX=2`。
- **审阅回执**：签署并归档 [docs/P2_PERF_review.md](docs/P2_PERF_review.md)（`ACCEPTED`），并同步更新 [docs/architecture.md](docs/architecture.md)。

## AIL v0.4 P2 (Qwen3.8-27B BF16 完整模型 Ascend950 PR 执行, `ACCEPTED`) — 2026-12-05

- **人工验收与收口结论**：
  - 项目负责人正式 **`ACCEPTED`** AIL P2（`P2.0` + `P2.1`）全部成果（`2026-12-05T06:50:58+08:00`），并完成本地 `ff-only` 合入 `AIL main` 及 P2 Linked Worktrees / 历史分支清理（暂不推送远端）。
  - 最终已验证代码基线为 `feat/p2-qwen3-8-27b` @ `338de94a28`，文档基线 `239880bf65` 通过最终干净修订版 `reviewer_final`（Card 0 四窗口 `161/161 PASS`, `APPROVE`）、`auditor_final`（全项目取证 + Card 0 Run 1/2, `CLEAN`）与零上下文独立 `teamwork_victory_auditor`（`make test-cpu 50p/5s`, 非 NPU `130p`, 契约 `10p`, `ail-npu-cpu PASS` Receipt `7e5c7e213dcd7ac9cbc434874b087488`, Card 0 `doctor PASS` + Tier 5 `12/12 PASS` `630.12s` + Tier 4 `6/6 PASS` `2480.73s`, `VICTORY CONFIRMED`）。
  - `Ascend950DT`（`P0-DT`：`dt_count=0`, `pr_count=3`）与 `MULTI-CARD-LIVE`（`npu:1/2`）继续保留 **`NOT_RUN`** 状态；全部真机验证串行运行于授权单卡 `Ascend950PR`（`npu:0`, `128 GiB` HBM）。
- **P2.0 核心组件、Decoder Layer 与真实 Layer 0–3 集成 (`ecd0621305`)**：
  - **M0 (`P2.0-R0`, `cf3464cbae`)**：冻结 `Qwen/Qwen3.8-27B @ 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` 规范（`64` 层 `LLLA x 16`, `tie_word_embeddings=false`, zero-centered RMSNorm vs GDN 1-centered RMSNormGated）、独立 CPU Golden 与 `Qwen38Tokenizer`（`transformers 5.17.0` 精确对拍 `12/12`）；保持 `ail/models/qwen3_8_gdn/` 与 `ail/contracts/` 对后端零逆向导入。
  - **M1 (`9f570bbadb`) & M2 (`f7240bfaa3`)**：完成 Gated Full Attention（分块在线 Softmax、Partial Half-Split RoPE `rotary_dim=64`、`ATTN_DECODE_Q_TILE=32` 对齐 Ascend950 16 行 NZ 分形盒、`[max_seq, 4, 256]` BF16 KV Cache）及 FFN SwiGLU / Zero-Centered RMSNorm / Residual / TokenIO（Embed + LM Head + Argmax）。
  - **M3 (`f093c66833` -> `ecd0621305`)**：实现共享 GDN 执行器与复合 `PyPTODecoderLayerRunner`（`29` Callables, `inter_layer_h2d/d2h=0`）；执行 Gate 1 方案 B（新拉取 `44` 个 BF16 Tensor = `2,812,397,440` B 并复用 Layer 0 GDN），并按人工契约方案 1（`real_bf16_max_mismatch_ratio=1e-3`, 合成保持 `0.0`）完成真实 Layer 0–3 `LLLA` 验证与 P1 无回归。
- **P2.1 全量 64 层执行、E2E 与 Tier 5 对抗加固 (`9402411087` -> `39a166fe0c` -> `338de94a28`)**：
  - **Gate 2 全量文本权重**：单份 HTTP `206` Range 流式补齐 `798` 个文本 BF16 Tensor + Tokenizer（汇总 `851/851` Tensor = `53,791,996,928` B / `50.10 GiB`, SHA-256 全验通过），跳过 Vision 与 MTP。
  - **64 层单请求常驻执行（`PyPTOQwen38Runner`）**：`prepare()` 注册 `31` 个 Callable（全流程 `31..35 <= 64` 远低于 Simpler 上限），`50.10 GiB` 权重常驻 HBM（剩余 `~70.35 GiB`），层间 `H2D/D2H=0`、Decode `4 B/step`；保留 P1 `FP16_IO_BOUNDARIES` 9 处边界披露。
  - **Host 内存优化与实时探针加固**：全链路 `.pt` 加载启用 `torch.load(..., mmap=True, weights_only=True)`、逐层上卡/流式 Golden 立即 `del + gc.collect() + malloc_trim(0)` 并注入 `OMP_NUM_THREADS=8 MALLOC_ARENA_MAX=2`，Host `VmHWM` 从早期 `21.8 GB`（`exit 137`）压降至 `3.17–7.818 GiB << 12 GiB`；`query_live_npu_hbm_info()` 支持他卡繁忙超时自动回退单卡定向 `npu-smi` 查询。
  - **实测精度、生成与性能**：`L0..L63` 全层 `rel_l2<=0.025526`、`cos>=0.999702`；`T=17` / `T=130` / `python_code` Prefill 及 `32/32` 步连续 Decode 全部满足 `100% argmax=True`、`top_k>=0.80`、方案 1 (`vs_cpu_fp32 <= 0.06`) 与方案 A (`matched_bf16_decode_logits_max_rel_l2 = 0.045`)；中/英/Python Greedy 生成连贯正确，Reset 与溢出恢复 `max_abs=0.0, cos=1.0`。独占基线 Decode 延迟 `2,710.55 ms/step`（Host Dispatch 仅 `0.015%`，99.985% 集中在 64 层串行 Kernel 执行）；严格黑盒 E2E Tiers 1–4 **`138/138 PASS`**、Tier 5 对抗加固 **`12/12 PASS`**。
- **审阅回执**：更新并签批收口 [docs/P2_review.md](docs/P2_review.md)（`ACCEPTED`）。

## AIL v0.4 P1 (GDN Block A5) & MK2 Megakernel Research (`ACCEPTED`) — 2026-12-03

- **人工验收与收口结论**：
  - 项目负责人正式 **`ACCEPTED`** P1（`P1-R0` ~ `P1-R6`）与 MK2（`MK2-R0` ~ `MK2-R5`）成果，并完成双仓本地 `ff-only` 合入（`AgentGates` `feat/p1-mk2-gates` @ `dd689d6b` 合入 `main`；`AIL` `feat/p1-integration` @ 实测代码 `5477853e` + 收口文档合入 `main`，暂未推送远端）。
  - `P1-R6` Independent Reviewer 在最终测试代码 Revision `5477853e` 上顺序执行全套门禁并通过 `agent-gates verify-requirements --workspace ail --adapter ail-npu`（全部 `satisfied=true`）：`ail-npu-cpu`（`f9900ff4` `54/54`）、`ail-npu-gdn`（`088011ca` `67/67`）、`ail-npu-megakernel`（`ea71cdea` `17/17` + `13/13` 基准）与 `ail-npu-e2e`（`56c38f99` `118/118`，P0 零回归）；全部 Receipt 绑定 `AgentGates` `dd689d6b`（`ail-npu/manifest.json` SHA-256 `40e62267...`）及 `upstream.lock`（仅含可复现的 `simpler_cann930_ccu_namespace.patch`）。
  - `P0-DT`（无 DT 卡）与 `MULTI-CARD-LIVE`（`npu:1/2` 处于 `Alarm`）继续保留 **`NOT_RUN / BLOCKED`** 状态；MK2 13 组完整 27B 维度（合成 BF16 权重、完整 GDN Decode Block）性能对照因存在外部进程共享设备窗口记录均定位为**探索性数据**，明确跨任务 Kernel Fusion 与跨任务片上复用尚未实现。
- **P1 完整 Qwen3.8-27B GDN Block（Ascend950 PR, `tensormap_and_ringbuffer`）**：
  - **P1.1 GDN Prefill (`ail/backends/pypto/gdn_prefill.py`)**：以显式 `pl.split_aiv` + `pl.aiv_shard` + `pl.aic_gather` + `pl.cross_core_slot(slot_num=1)` C2V 写法替换 `chunk_o_pipe.py` 中触发 `expand_mixed_kernel_pass.cpp:1746` 的自动写阶段与手工 FFTS 事件混合冲突（零编译器专用旁路）；复用 `chunk_h` 补齐完整 GDN Prefill（含 `FP16_IO_BOUNDARIES` 显式披露与量化误差），支持对齐/非对齐 `T >= 1` 与零/非零初始 `[K, V]` 状态。`ail-npu-gdn`（`f72e0a71` `41/41 PASS`，`088011ca` `67/67 PASS`）。
  - **P1.2 `T=1` GDN Decode & Short Conv (`ail/backends/pypto/gdn_decode.py`)**：实现真 `T=1` Vector-only 纯 FP32 递归更新（禁止重算 Prefill 或大段无效填充），原地更新常驻 `conv_state [3, 10240]` 与 `recurrent_state [48, 128, 128]`。`ail-npu-gdn`（`082d2aeb` `31/31 PASS`、`64/64` 指标块通过）。
  - **P1.3 BF16 投影、`out_proj` A5 修复与 `PyPTOGdnRunner` (`ail/backends/pypto/{gdn_block,gdn_runner}.py`)**：移除 `out_proj` 中 A2/A3 专用 `local_slot_num`，新增 `make_gated_rmsnorm_kernel`（含 `d % 16 == 0` Vec 守卫）与 `WeakValueDictionary` 编译缓存；使用真实 Layer 0 BF16 权重（`Qwen/Qwen3.8-27B@1d4bf0f`）完成 `11/11` 端到端用例（Prefill + 2/8/32 Decode、`Prefill(64)` vs `Prefill(60)+4*Decode(1)`、双 Slot 隔离、Reset 重跑、`0/0` 稳态 H2D/D2H 与故障中毒恢复），`ail-npu-gdn`（`985d9d88` & `088011ca` `67/67 PASS`）。
- **MK2 GDN Decode Block Megakernel 独立研究 (`experiments/megakernel/mk2_*`, `docs/mk2_scheduler_analysis.md`)**：
  - 完成 Simpler A5 (`TMR` / `percounter` / `HBG`) 源码分析与 10 个核心调度问答（251/251 符号与 99/99 行号引用验证通过）。
  - 完成完整 27B 维度 `T=1` GDN Decode Block 粗粒度（`9` Tasks: `4 AIC + 4 AIV + 1 MIX`）与细粒度（`118` Tasks: `34 AIC + 74 AIV + 10 MIX`，`360` 两两冒险边 vs `264` 显式边，零 dummy 屏障任务）Task DAG 建模与 3 种 Runtime 下 `13/13` 组探索性真机对照（`warmup=5, rounds=20`，Receipt `4f773d96` & `ea71cdea` `17/17 PASS`）；明确区分 `156.8 KiB` 中间缓冲容量、`313.5/453.5 KiB` 临时逻辑读写字节与 `NOT_RUN` 实测 GM/HBM 流量，严格界定跨任务融合与片上复用均未实现并凝练 `MK2-R5` 最小自动编译研究问题。
- **审阅回执**：更新收口后的 `docs/P1_review.md` 与 `docs/MK2_review.md`（均标记 `ACCEPTED`）。

## AIL v0.4 P0.1 收口补测与 P1 CPU 侧研发启动 — 2026-12-02

- **P0.1 人工审阅结论与正式补测**：
  - 项目负责人接受 P0.1 软件工程实现、AgentGates 集成、自动换卡、主动设备探测设计与本地正式部署成果；授权将 AIL 设备池扩展至物理 Card 0/1/2（禁止跨项目改动与擅自 Reset）。
  - 统一 `Makefile` 显式设备（`AIL_NPU_DEVICE_ID`）与默认 `run-pool --verify-requirements` 验收路径；在 `AgentGates` 分支补充共享 `deps:`/`venv:` 资源互斥锁。
  - 完成 `ail-npu-build` 缺失产物真实重建（Receipt `24224f3990bb5fdca1b403a966395bef`）与缓存命中（Receipt `7610d5a8af5f98082985b04fc50e6644`）验证；在恢复空闲健康的物理 Card 0 上完成 `probe-devices --active` 与 `make gate-device` 实机联合验证（Receipt `4ae89b9f2dc7377f3f7d00869140a637` `PASS`）。Card 1/2 保持 `Alarm (8C4BA00C)`，`MULTI-CARD-LIVE` 与 `P0-DT` 保持 `NOT_RUN / BLOCKED`。
- **P1 CPU 侧研发与 MK2 调研（零 NPU 声明）**：
  - 完成 `Qwen/Qwen3.8-27B@1d4bf0f` Layer 0 最小 BF16 `linear_attn` 权重切片（221.02 MiB）受限 HTTP `206` Range 下载与验证。
  - 新增 `ail/models/qwen3_8_gdn/`（`config.py`、`state.py`、`weights.py`、`golden.py`）与 `tests/p1/test_gdn_p1_cpu.py`，覆盖单请求状态契约、BF16/FP64 独立 Golden 及 Prefill/Decode 数值等价性。
  - 输出 `docs/p1_a5_blocker_analysis.md` 与 `docs/mk2_gdn_experiment_design.md`。

## AIL v0.4 P0.1 工程迁移至 AgentGates — 2026-12-02

- **工程执行迁移至外部 AgentGates（`ail-npu`）**：
  - 将机器环境初始化（anti-shadowing 顺序）、`upstream.lock` 校验、Simpler CANN 9.3.0 兼容补丁（`hcomm::ccu`）管理与构建、设备窗口租约、健康监控、自动换卡（`run-pool`）与 Receipt 签发委托给外部 AgentGates `ail-npu` Adapter（`ail-npu-cpu`、`ail-npu-build`、`ail-npu-device`、`ail-npu-e2e`、`ail-npu-megakernel`、`ail-npu-gdn`）。
  - 退役冗余的 `runners/cli.py`（`ail-cli`）与 `Makefile` 中重复的 `RUN_WITH_ENV` CANN 环境包装；保留 `runners/config.py`（供 `experiments/` 与 `tests/` 消费）和 `runners/doctor.py`（新增 `--cpu-only` 隔离模式及 `loaded_runtime` / `upstream.lock` / 补丁摘要校验）。
  - `Makefile` 新增/迁移 AgentGates 委托目标（`gate-cpu`、`gate-build`、`test-npu`/`gate-device`、`test-e2e`/`gate-e2e`、`bench-mk`/`gate-megakernel`、`probe-gdn`/`gate-gdn`、`gate-all`、`gate-pool`），同时保留离线 `test-cpu` 与 `doctor`；`ail/` 生产代码保持对 AgentGates 零依赖。
- **规则与文档更新**：
  - 更新 `AGENTS.md`、`.agents/rules/30-device-and-security.md`、`docs/architecture.md`、`docs/engineering_rationale.md` 与 `README.md`，明确 Ascend950 PR 主力与 DT 可选非阻塞定位、物理 Card 2 唯一授权边界（严禁自动选用 Card 0/1）及 P0.1 Runtime 分工（`TMR` / `percounter` / `HBG`）。

## AIL v0.4 P0 验收收口 — 2026-12-02

- 项目负责人正式 **`ACCEPTED`** AIL v0.4 P0 基础功能成果（`feat/p0-foundation` @ `648dc0c`，对应代码 `3b15bfc` 与 `R5` 复测 `6a8eea3`）。
- 保留全部 P0 原始测试与数值证据（`R0–R5`、`E2E` `118/118`、`P0-MK0`/`P0-MK1` `15/15`、`P0-GDN` `6/6` + `18/18`），`P0-DT` 保持 `NOT_RUN` / `BLOCKED` 原始状态。
- 明确后续设备与 Runtime 策略：
  - **Ascend950 PR** 为主力研发与验收设备，**DT** 降为可选、非阻塞扩展验证目标。
  - `tensormap_and_ringbuffer`（`TMR`）作为 P1 功能开发默认 Runtime；`percounter` 用于静态 Megakernel 性能研究；`host_build_graph`（`HBG`）用于动态 Resident Scheduler 研究。
  - 完整模型权重下载仍未授权；本轮仅开展 P0.1 工程迁移，不启动 P1 或 MK2 实现。
- 新增并持久化 `.agents/rules/40-communication.md`（默认使用简体中文与项目负责人交流），并在 `.gitignore` 中忽略 `build_output/`。

## AIL v0.4 — 2026-12-01

基于 v0.3 启动包更新。本包替代 v0.3 的设计和任务，不要求立即实现未来组件。

- 计算语义、编译与设备执行解耦。PyPTO Program 移入后端目录。TLA 仅保留未来扩展边界。
- 明确 TLA 独立 Launcher、TLA/Simpler ABI 接入和独立 Runtime 三条候选路线。混合执行需要真机验证。
- 保留 Megakernel M0–M3 和 MK0–MK7 研究路线，不把自动编译列为 P0 依赖。
- 参考用户提供的 TileFoundry 规则 R-0 至 R-3，加入下三角依赖、契约先行、Linked Worktree、双类提交与四联审阅回执。
- 区分基础必需项 R0–R5 和 DT、GDN、HBG、MK1 研究探针。基础待审不等于研究完成。
- 首轮不下载完整模型、不实现 Serving、多模型、TLA 或 CUDA，不消耗 Modal 额度。

设计取舍：PR 为主验证目标，DT 独立验证；未验证的高级能力不阻止已通过的基础范围提交人审阅。用户可拒绝缩减范围或要求补齐探针。此包未运行 AGY 或 Ascend 测试。上游参考来自此前调研，实际版本由 P0 固定。
