# Changelog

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
