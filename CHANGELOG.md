# Changelog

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
