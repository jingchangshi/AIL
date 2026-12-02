# AIL v0.4 — P0 + MK0/MK1 foundation sprint

> **历史里程碑状态（已验收）**：本 P0 冲刺范围（`feat/p0-foundation` @ `648dc0c`）已于 2026-12-02 获项目负责人正式 **`ACCEPTED`**，完整证据、设备策略与后续边界见 `docs/P0_review.md`。下表为历史 P0 验收矩阵，保留原始定义不变。

## 1. Coordinator task

你是 AIL 的 Coordinator。执行本轮任务，不只输出方案。先读取 `AGENTS.md`、`.agents/rules/`、`docs/architecture.md` 和本文。使用项目批准的 AGY 环境。推荐 `/teamwork`；若本地版本提供 General 路径与 development Integrity Mode，选择这两项。不要猜测 CLI 参数。先检查本地帮助与团队工作区的实际映射。若无 `/teamwork`，采用普通 Coordinator 加独立 Worker 会话；有 `/swarm` 时可分配独立任务。模式名称不改变权限与验收要求。

目标：建立真实 Ascend950 PR 的 PyPTO 计算链路。核查 DT、GDN 和 Megakernel 的能力边界。保留 TLA 接入边界，不实施 TLA。人审阅并接受 P0 后，才开始 P1。

本轮不下载完整 27B 权重，不实现完整模型、Serving、Continuous Batching、Hybrid Cache、自动 Megakernel Pass、协同推理、MXFP8 优化、TLA 或 CUDA 后端。Modal 消耗为零。不提前创建未来目录或接口空壳。PyPTO 是唯一活跃计算路径。CPU/PyTorch 仅作独立 Golden。允许复用上游开源代码并注明来源；不得调用外部完整推理框架来冒充 AIL。

警告：先确认公司服务器、设备、源码、Agent 接入及日志使用已获授权。不得向外部 Agent、Modal、GitHub 传输未经批准的内部资料。禁止 sudo、共享驱动或 CANN 升级、改动系统配置、终止他人任务、自动推送和合并 main。权限不明时停止对应访问，记录 BLOCKED。

## 2. Team and ownership

Coordinator 先检查 Git 状态、基线 Commit、现有规则和文件，保留用户修改。建立 milestone 分支 `feat/p0-foundation`，分配独立 Worker Worktree。团队只创建有实际任务的角色。优先使用可靠模型担任 Coordinator 和 Reviewer；不得假定特定子模型可选。

| Role | Goal | Proposed exclusive paths |
|---|---|---|
| Coordinator / A | 环境、版本、集成、命令入口 | `configs/`, `upstream.lock`, `runners/`, 根项目配置、报告 |
| Worker B | 最小计算与常驻状态 | `ail/backends/pypto/`, `tests/foundation/` |
| Worker C | HBG/TMR、Task DAG、MK1 | `experiments/megakernel/`, 对应独立测试 |
| Worker D | GDN 最小探针及独立 Golden | `experiments/gdn/`, 对应独立测试 |
| Independent Reviewer | 审查集成 Diff、复测 | 默认只读；缺陷由对应 Worker 修复 |

以上为初始路径，不要求创建全部目录。Coordinator 根据已有仓库调整白名单，并在派单前确定共享签名、设备 Buffer 所有权与 Golden 接口。B 的公共适配层在 C/D 接入前冻结；C/D 可以先读源码及写独立 CPU Oracle。共享文件仅 Coordinator 或指定 Writer 修改。每张 NPU 同时只分配一个测试 Owner。若 PR/DT 分属不同服务器，只使用已授权连接，不推断拓扑。

派单四要素：目标与可证伪判据；所属模块与独占路径；提交拆分；实际测试命令与证据。避免 Worker 相互修改或各建一套 Runtime。不要通过建立 Gate 框架约束 Worker。

## 3. Tasks and acceptance matrix

`R` 为基础必需项，`P` 为研究探针。R 通过且 Reviewer 独立复测后，基础阶段才可 READY_FOR_REVIEW。P 应尝试并报告，但失败不应伪装为基础通过或研究完成；人决定是否接受剩余范围。

| ID | Class | Target | Task | Pass evidence |
|---|---|---|---|---|
| R0 | R | Host + PR | 授权、环境及版本固定 | 真实设备、驱动、CANN、Python、PyPTO/Simpler/PTOAS/ISA 组合；可复现命令 |
| R1 | R | PR | PyPTO Add | AIL 调用真实编译程序；固定输入与独立 Golden 一致 |
| R2 | R | PR | BF16 GEMM | 对齐 Shape 和一个契约内边界 Shape；实际误差与容差 |
| R3 | R | PR | Cube/Vector 组合 Program | 真实组合任务与完整输出正确；说明执行路径 |
| R4 | R | PR | Program 重复执行及常驻 Buffer | 权重和状态不重复搬运的分配/拷贝证据；非零状态、两 Slot 隔离、Reset |
| R5 | R | Host + PR | 复现及独立审阅 | 干净集成 Revision 的复测；报告、命令、真实日志位置 |
| P0-DT | P | DT | 重跑 R1–R4 | DT 独立记录；不能以 PR 代替 |
| P0-MK0 | P | PR, DT if allowed | HBG/TMR 实际入口与 Resident Scheduler | 源码 Revision、实际选中路径、设备 Trace 或等价真机证据 |
| P0-MK1 | P | PR | GEMM → SiLU → Mul 的粗/细任务依赖 | 至少普通路径正确；细粒度及 HBG 各自证据，未启用者单独 BLOCKED |
| P0-GDN | P | PR | 最小 GDN 非零状态更新 | 独立 Oracle 比较输出与状态；注明量化、随机或真实权重 |

R0 未通过时只做获准的 CPU/源码工作。不得因研究探针失败延长任务至自研编译器或 Runtime。DT 可作为独立探针，若 PR 不可用，不得自动以 DT 替代 PR 必需验收；报告替代方案供人批准。

## 4. Execution order

### A — Inspect and pin

1. 查询设备及权限，记录 PR/DT、可用 HBM、Host 资源和已安装版本。
2. 区分 hw-native-sys/PyPTO 与 CANN PyPTO Tensor/Pro。
3. 核查上游编译、运行和依赖版本，先运行最小上游例子。
4. 写入 `upstream.lock`，记录实际来源、Revision、版本和补丁。无法确定的值写 UNKNOWN，并记录查询方法；不要制造兼容锁。
5. 建立最小 README、配置、依赖和测试入口。路径来自环境变量或配置，不硬编码个人路径。

若需要安装用户空间依赖，先核对许可与版本。使用获准的隔离路径。不得擅自改变共享环境。当前不部署 vLLM Ascend 全模型；仅记录基线可用环境和后续部署条件。

### B — Compute and resident state

运行 Add、BF16 GEMM 和组合 Cube/Vector Program。每项先验证上游，再接入最小 AIL 路径。固定输入、种子、独立 CPU Oracle 与 dtype 容差。对齐和尾块测试以真实 API 契约为准；不支持的 Shape 要明确报错，不宣称通用支持。输出不应只比较打印文本；保存数值误差与实际退出状态。

使用实际版本支持的 DeviceTensor 或等价 API 注册 Program。验证同一权重/状态在至少两次调用中保持驻留；证明权重和状态未重复 H2D/D2H。检查两 Slot 独立、非零初始状态、Reset、释放后 Host 侧拒绝无效 Handle；不向设备提交已释放地址。验证普通执行失败后状态失效或明确不再使用。不要开发通用缓存池。

### C — MK0/MK1

核查 HBG、TMR、A5 Resident Scheduler 的源码、编译入口、运行参数及真实路径。若可用，保留实际设备 Trace 或等价证据。一次 Host 提交、编译成功或函数符号存在均不足以证明 M3。

使用固定 GEMM → SiLU → Elementwise Mul 数学语义与 CPU Oracle，比较可运行的独立 Kernel、普通组合 Program、粗/细粒度依赖，以及实际支持的 TMR/HBG。记录每组精度、输入、Tile、Task 数、输出误差、Host 时间、设备时间和同步边界。若无法匹配算法与 Tile，只报告功能结果及差异，不声称因果加速。预热 5 次、测量至少 20 次为初始参数；不满足时说明原因和实际次数。报告中位数和离散程度，分开编译、初始化、传输和稳态时间。若无 Trace 或计数器，标为 NOT_RUN，不估算为实测。

依赖分析覆盖真实 Tensor Region、归约、RAW/WAR/WAW、Buffer 复用和前进性。不要为了制造流水收益删去必要同步。不以 P0 加速比为验收条件。HBG 不可用时保留普通执行结果，记录最小复现，不自行重写 Resident Scheduler。

### D — GDN probe

阅读固定版本 pypto-lib 的 Qwen3.8 GDN 目录。选择可运行的最小 Chunk 或单步递归更新。优先复用现有实现，另建独立数学 Oracle。验证输出、非零初始递归状态和最终状态；若涉及卷积则检查历史状态。随机权重可以使用，但不能称为真实模型验证。W8A8、BF16 结果分开。若 A5 路径阻塞，保留最小源码、编译/运行命令和失败证据；不要用 CPU 或 torch_npu 替换真实 PyPTO 结果。

### E — Integrate and review

Coordinator 集成 Worker 的独立 Commit。对重构与语义变化分开提交，不制造无意义重构。Reviewer 从干净的集成 Revision 检查 Diff，复跑 R1–R4 及受影响的研究探针；确保复测使用同一真实路径。若无法独立复测，R5 不能 PASS。缺陷由原 Worker 修复，Coordinator 再集成并复测。

宜提供 `make doctor`、`make test-cpu`、`make test-npu`、`make bench-mk`。命令应调用真实代码；如使用其他入口，记录等价命令。测试按需运行，不写模拟成功的占位脚本。使用现有 pytest/lint 工具，不新建 AgentGates 或额外工作流引擎。

## 5. Deliverables and stop condition

交付任务分支、最小代码、README、`upstream.lock`、可复现命令、原始证据（批准的本地路径）和 `docs/P0_review.md`。使用 `docs/review_receipt_template.md`。四联回执绑定集成代码 Commit；若报告另有 Commit，记录两者。记录全部 R/P 结果，不能遗漏 FAIL、NOT_RUN 或 BLOCKED。

- `READY_FOR_REVIEW`：R0–R5 全部 PASS；研究探针均有明确结果和缺口。此状态只代表基础范围待人审阅，不代表 GDN、DT 或 Megakernel 全部完成。
- `PARTIAL`：基础项有真实进展，但任何 R 项未通过或缺少证据。
- `BLOCKED`：关键权限、环境或设备问题阻止基础链路建立。

仅人类 Owner 可以 ACCEPTED。Agent 不得合并 main、push、修改规则或开始 P1、MK2、T1。最终列出拟议的 P1/MK2 最小任务，不实施。若有阻塞，给出具体命令、错误、原因、已尝试修复和需要人决定的事项。
