# Ascend Inference Lab (AIL) v0.4 — P0.1 工程迁移与使用说明

本仓库实现 AIL v0.4 P0 基础功能（已于 `feat/p0-foundation` @ `648dc0c` 正式 `ACCEPTED`），并在 P0.1 将机器环境管理、上游构建、设备租约、健康监控、自动换卡与工程门禁执行迁移至外部 **AgentGates**（`ail-npu` Adapter）。

## 职责边界

- **AIL 仓库**（本仓库）：负责模型语义与契约（`ail/contracts/`）、PyPTO 后端与 Program（`ail/backends/pypto/`）、单元测试/基础测试/E2E 测试（`tests/`）、研究探针（`experiments/{megakernel,gdn}/`）、配置与环境体检（`runners/config.py`、`runners/doctor.py`）以及唯一上游真源 `upstream.lock`。`ail/` 生产代码对 AgentGates **零依赖**。
- **外部 AgentGates 仓库**（`<workspace>/AgentGates`）：通过 `ail-npu` Adapter、共享 `device_runtime` 与 `run-pool` 负责本机环境初始化（anti-shadowing 顺序）、`upstream.lock` 校验与 Simpler CANN 9.3.0 兼容补丁应用/构建、设备窗口租约、健康监控、自动换卡与 HMAC 签发 Receipt。
- **已退役入口**：`runners/cli.py`（`ail-cli`）及 `Makefile` 中重复的 `RUN_WITH_ENV` CANN 环境包装已在 P0.1 退役；`runners/config.py`（供 `experiments/` 与 `tests/` 使用）和 `runners/doctor.py`（供 AgentGates 与离线体检复用）保留。

## 设备授权与 Runtime 分工

- **设备策略**：**Ascend950 PR** 为主力研发与验收设备；**Ascend950 DT** 为可选、非阻塞扩展验证目标（禁止以 PR 替代 DT）。
- **物理卡授权边界**：当前**仅物理 Card 2 已获授权**；Card 0 和 Card 1 未获授权，严禁自动选用。物理卡号不由提交的源码硬编码，而是由 AgentGates 本机 `config.toml`（`allowed_npu_devices = [2]`）或 `--device-id` 控制，映射为子进程内 `ASCEND_RT_VISIBLE_DEVICES=<device_id>` 与逻辑 `device_id=0`。
- **P0.1 已固定 Runtime 分工**：
  - `tensormap_and_ringbuffer`（`TMR`）：P1 功能开发默认 Runtime。
  - `percounter`：静态 Megakernel 性能研究。
  - `host_build_graph`（`HBG`）：动态 Resident Scheduler 研究。

## 唯一真源（`upstream.lock`）与本机未跟踪配置

- **`upstream.lock`**：记录主机环境、CANN `9.3.0`（`V100R001C13B066`）、`pypto@79e2fb55`、`simpler@dcb6a367`、`pto-isa@45435c06`、`PTOAS v0.79`（`ptoas-0.79-*.whl` SHA-256）及 `pypto-lib@c8a48d12`。AgentGates `ail-npu` 直接解析 `upstream.lock`，不维护重复版本表。
- **Simpler CANN 9.3.0 补丁**：由 `ail-npu` Adapter 随 `patches/simpler_cann930_ccu_namespace.patch` 及 SHA-256 摘要统一管理与校验（解决 `ccu_domain_registration_hcomm.cpp:29` 的 `hcomm::ccu` 命名空间兼容问题）。
- **本机未跟踪配置**（严禁写入 Git）：
  - AgentGates Adapter 配置：`<workspace>/AgentGates/agent_gates/adapters/ail-npu/env.sh`（从 `env.example.sh` 复制，包含 `AIL_NPU_PYTHON`、`AIL_NPU_CANN_SETUP`、`AIL_NPU_DEPS_DIR`、`AIL_NPU_PTOAS_ROOT`、`AIL_NPU_BUILD_SUBDIR`、`AIL_NPU_EVIDENCE_DIR`；禁止在 `env.sh` 中写入 `AIL_NPU_DEVICE_ID`）。
  - AgentGates 主配置：`~/.config/agent-gates/config.toml`（注册 `ail` workspace 指向当前工作树、`ail-npu` adapter 与 `allowed_npu_devices = [2]`）。
  - 可选本地覆盖：`configs/p0_local.toml`（参考 `configs/p0_local.example.toml`）。

## 通过 AgentGates 执行工程门禁（推荐）

`ail-npu` Adapter 提供以下 6 个 Gate（均支持通过 `agent-gates run` 或 `Makefile` 委托目标调用）：

| Gate ID | 设备窗口 | 依赖 | 说明 |
|---|---|---|---|
| `ail-npu-cpu` | 无（不加载 CANN） | — | 运行 `runners.doctor --cpu-only --json` 与纯 CPU 测试（`tests/unit` + `tests/foundation -m "not npu and not e2e"`） |
| `ail-npu-build` | 无 | — | 解析 `upstream.lock`、校验/应用 Simpler CANN 9.3.0 补丁、核验 `build_package_a5` 与 `ptoas 0.79` 及加载版本防遮蔽 |
| `ail-npu-device` | `windowed` | `ail-npu-cpu`, `ail-npu-build` | 申请设备窗口租约、运行 `runners.doctor --strict-npu --json` 与 `tests/foundation -m npu` |
| `ail-npu-e2e` | `windowed` | `ail-npu-device` | 运行 `tests/e2e -v` |
| `ail-npu-megakernel` | `windowed` | `ail-npu-device` | 运行 `tests/probes/test_mk0_mk1.py` 与 `experiments.megakernel.run_mk1 --npu --warmup 5 --rounds 20` |
| `ail-npu-gdn` | `windowed` | `ail-npu-device` | 挂载 `pypto-lib` 运行 `tests/probes/test_gdn.py` 与 `experiments.gdn.run_gdn --mode npu --with-conv --record-a5-gaps` |

常用命令示例：

```bash
# 1. 直接调用 AgentGates CLI 执行单个 Gate（同步生成 Receipt）
AGENT_GATES_PY="<workspace>/AgentGates/.venv/bin/python"
PYTHONPATH="<workspace>/AgentGates" "$AGENT_GATES_PY" -m agent_gates run \
  --adapter ail-npu \
  --source "$(pwd)" \
  --gate ail-npu-device \
  --device-id 2

# 2. 通过 AgentGates run-pool 执行带设备候选池与有限自动换卡的异步门禁（生产仅授权 Card 2）
PYTHONPATH="<workspace>/AgentGates" "$AGENT_GATES_PY" -m agent_gates run-pool \
  --workspace ail \
  --adapter ail-npu \
  --gate ail-npu-device \
  --device-pool 2 \
  --verify-requirements \
  --json

# 3. 通过 Makefile 委托目标调用 AgentGates（可覆盖 AGENT_GATES_ROOT / AGENT_GATES_PYTHON / AIL_EVIDENCE_ROOT / AIL_NPU_DEVICE_ID）
make gate-cpu AGENT_GATES_ROOT="<workspace>/AgentGates"
make gate-build AGENT_GATES_ROOT="<workspace>/AgentGates"
make test-npu AGENT_GATES_ROOT="<workspace>/AgentGates" AIL_NPU_DEVICE_ID=2
make test-e2e AGENT_GATES_ROOT="<workspace>/AgentGates" AIL_NPU_DEVICE_ID=2
make bench-mk AGENT_GATES_ROOT="<workspace>/AgentGates" AIL_NPU_DEVICE_ID=2
make probe-gdn AGENT_GATES_ROOT="<workspace>/AgentGates" AIL_NPU_DEVICE_ID=2
make gate-pool AGENT_GATES_ROOT="<workspace>/AgentGates" AIL_NPU_DEVICE_POOL=2 AGENT_GATES_GATE=ail-npu-device
```

## 保留的离线 CPU / 体检 / 实验直连命令

以下轻量命令不依赖 AgentGates，可离线运行：

```bash
# 离线 CPU 单元测试与契约检查（不加载 CANN、不申请 NPU）
make test-cpu AIL_PYTHON="<workspace>/.ail_venv/bin/python"

# 纯 CPU 隔离体检（JSON）
make doctor AIL_PYTHON="<workspace>/.ail_venv/bin/python" AIL_CPU_ONLY=1 AIL_DOCTOR_JSON=1

# 仅运行 P0-DT 可用性检查（主机器无 Ascend950DT 时在 dt_check.log 记录 NOT_RUN / BLOCKED）
PYTHONNOUSERSITE=1 "<workspace>/.ail_venv/bin/python" -m runners.doctor --dt-only --evidence-dir "<evidence-dir>"

# 纯 CPU 研究探针自检（无 NPU）
PYTHONNOUSERSITE=1 "<workspace>/.ail_venv/bin/python" -m experiments.megakernel.run_mk1 --cpu-only --evidence-dir "<evidence-dir>/mk"
PYTHONNOUSERSITE=1 "<workspace>/.ail_venv/bin/python" -m experiments.gdn.run_gdn --mode cpu-oracle --with-conv --evidence-dir "<evidence-dir>"
```

## `P0-DT` 状态说明

当主机不存在 `Ascend950DT` 设备时，`runners/doctor.py` 在 `${AIL_EVIDENCE_DIR}/r0/dt_check.log` 中将 `P0-DT` 记录为 `NOT_RUN / BLOCKED`。`Ascend950PR` 的测试结果永远不能替代 `Ascend950DT`。
