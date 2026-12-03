# Changelog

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
