# AIL v0.4 启动包

本包包含完整长期架构、工程规则、首轮团队任务及审阅模板。不包含推理引擎代码，不代表已完成任何真机测试。

## 1. 初始化

在获准的服务器上新建独立工作区。已有 AIL 仓库时先比较 v0.3 与 v0.4；不要直接覆盖用户修改。解压应保留隐藏目录 `.agents/`。

```bash
mkdir -p ~/workspace/AIL
cd ~/workspace/AIL
unzip /path/to/AIL_v04_bootstrap.zip
ls -la .agents/rules
git init -b main
git add AGENTS.md .agents docs P0_TEAMWORK.md START_HERE.md CHANGELOG.md
git commit -m 'docs: initialize AIL v0.4 design and agent rules'
```

上述命令适用于新仓库。已有仓库不应再次初始化或覆盖规则。人工审阅规则和设计后再提交。

## 2. 启动 AGY

```bash
agy --version
agy --help
agy
```

推荐 `/teamwork`；若实际版本提供 General 与 development，选择对应模式。CLI 模式和参数以本机帮助及 UI 为准。若没有团队模式，使用 Coordinator 与独立 Worker 会话，不依赖未确认的命令。确认外部 Agent 接入及设备授权。保持受限工具权限。

复制以下任务入口给 Coordinator：

```text
Read AGENTS.md and all files in .agents/rules/.
Read docs/architecture.md and P0_TEAMWORK.md.
Use P0_TEAMWORK.md as the only implementation scope for this sprint.
Act as coordinator, assign isolated worker worktrees and an independent reviewer.
Implement and run the real PyPTO foundation tests on authorized Ascend devices.
Report required tests and research probes separately using the four-block receipt.
Stop for human review. Do not implement P1, MK2, TLA, serving or collaboration.
Do not push, merge main, consume Modal credits or change shared system software.
```

### Worktree 隔离示例（Coordinator 执行）

以下命令适用于干净的新仓库；团队模式若已创建隔离分支，复用已有分支。先记录实际基线 Commit，不覆盖用户工作。

```bash
base=$(git rev-parse HEAD)
git worktree add -b feat/p0-foundation ../AIL-p0 "$base"
git worktree add -b feat/p0-compute ../AIL-p0-compute "$base"
git worktree add -b feat/p0-megakernel ../AIL-p0-mk "$base"
git worktree add -b feat/p0-gdn ../AIL-p0-gdn "$base"
```

Coordinator 记录共享契约后再启动 Worker。若公共适配层需要先合入，则让后续 Worker 基于实际集成 Commit 创建或更新 Worktree。Coordinator 将 Worker Commit 集成到 `feat/p0-foundation`，独立 Reviewer 复测该分支。不要在多个 Worktree 同时编辑共享文件。人类接受前不修改 main。

## 3. 审阅与合入

检查 `docs/P0_review.md` 及其绑定的代码 Commit。独立复测和 Agent 通过不等于人工接受。人接受具体范围后，才可合入与授权下一阶段。若分支不满足 fast-forward 条件，先审阅变更并明确集成方式，不强行 reset。

```bash
# Only after human acceptance; substitute the actual reviewed branch.
git status
git log --oneline main..feat/p0-foundation
git diff --stat main...feat/p0-foundation
git merge --ff-only feat/p0-foundation
```

合入后仅回收已完成且无未审阅修改的 Worktree。勿删除其他工作区。人工检查报告的四联回执及所有失败项。

## 4. 文件索引

- `docs/architecture.md`：长期设计及 PyPTO、Megakernel、TLA、协同推理路线。
- `P0_TEAMWORK.md`：本轮可执行任务及 R/P 验收矩阵。
- `AGENTS.md`、`.agents/rules/`：常驻工程规则。
- `docs/review_receipt_template.md`：四联回执模板。
- `docs/engineering_rationale.md`：TileFoundry 规则来源与取舍。
- `CHANGELOG.md`：v0.4 变更说明。

AGY 参考链接（沿用此前调研；实际功能以本机版本为准）：
- https://antigravity.google/docs/teamwork/
- https://antigravity.google/docs/rules/
