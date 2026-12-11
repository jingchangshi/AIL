# Ascend Inference Lab（AIL）架构设计与实施方案

版本：0.4（P0 已验收收口，P0.1 工程化迁移至外部 AgentGates，2026-12-02）  
替代版本：0.3。P0 基础功能与 P0-MK0/MK1、P0-GDN 探针已完成 Ascend950 PR Card 2 真机验收，P0-DT 维持 `NOT_RUN / BLOCKED`。

## 1. 目标与范围

AIL 是面向 Ascend950 的推理研究引擎。项目自研请求级 Runtime，使用 PyPTO 实现模型计算，复用 Simpler 执行设备任务。项目以 Qwen3.8-27B 为首个目标，依次验证功能、性能、Megakernel 编译和多模型协同推理。首轮只执行 P0 与 MK0–MK1 探针，不实施完整模型。

| 项目 | 决策 |
|---|---|
| 主力设备 | 950 PR 主力；950 DT 可选非阻塞扩展（当前仅授权 Card 2，严禁自动选用 Card 0/1） |
| 计算栈 | hw-native-sys/PyPTO + Simpler + PTOAS + PTO ISA；首轮唯一活跃后端 |
| 未来后端 | TLA + AscendNPU-IR；预留边界，不在 P0 实现 |
| 模型计算参考 | pypto-lib；优先复用已有计算程序和 Golden |
| 首个模型 | Qwen3.8-27B 文本模型，BF16、TP1 为首选，须实测 |
| 后续精度 | MXFP8；W8A8 INT8 作为现有 GDN 复用实验，独立评测 |
| 服务基线 | 同设备 vLLM Ascend；PyPTO Serving 作为生态参考 |
| GPU | ModalTests，月度计算额度 30 美元；不自研高性能 CUDA 后端 |
| 第二模型 | 小型 Qwen 先验证接口；Qwen MoE 或跨家族模型按实测选择 |
| 自研范围 | 请求调度、Hybrid Cache、BatchPlan、模型集成、服务、多模型协同 |
| 暂缓 | 视觉、多卡 TP、PD 分离、通用 IR、训练、生产级容灾 |

### 1.1 PyPTO 选型与证据

CANN 9.2 文档区分 PyPTO Tensor（`pypto.frontend.jit`，MPMD）和 PyPTO Pro（`pypto_pro.language.jit`，SPMD）。公开的 hw-native-sys/PyPTO 使用 `pypto.language`、`pl.at`、`ir.compile`，并依赖 Simpler。API 与 ABI 不可默认互换。AIL 选择 hw-native-sys 技术栈作为主线。如果服务器仅安装 CANN Tensor/Pro，应先核对权限和兼容性，再决定是否安装主线依赖，不应混用 API。

公开 PyPTO Lib 的 Qwen3.8 GDN 目录提供 W8A8 Block、Chunk Delta Rule、短卷积和独立参考。公开文档确认 A2/A3 真机验证，A5 证据仅有模拟器记录的版本；尚不能将 950 真机、BF16、任意 Packed Batch 或完整模型 Serving 视为已交付。不同页面版本对量化投影和 Packed 支持描述不一致，P0 应固定 Git revision 并读源码确认。PyPTO Serving 已公开 Qwen3-14B 与 DeepSeek V4 Flash 服务路径，但不能据此推定 Qwen3.8 或 V4.1 已完成目标设备部署。

## 2. 代码组织

```text
AIL/
  ail/
    serving/                 # HTTP / SSE / tokenizer
    runtime/                 # engine / scheduler / batch / cache
    models/                  # config / loader / qwen38 / reference
    backends/pypto/          # worker / resident buffers / compiled registry
      programs/qwen38/       # GDN / attention / MLP / full forward / sampling
    backends/tla/            # future, create only on demand
    collaboration/           # task state / routing / fusion (later)
    compiler/megakernel/     # upstream extensions, only after experiments
  upstream.lock              # compiler, runtime, lib, PTOAS, ISA revisions
  configs/
  tests/                     # CPU golden / device / model / serving
  benchmarks/
  runners/                   # config.py（实验/测试配置）与 doctor.py（AgentGates 复用）；cli.py 已退役
  experiments/
  docs/
  AGENTS.md
  .agents/rules/             # project rules
  Makefile
  pyproject.toml
```

AIL 使用已固定版本的 PyPTO 和 Simpler（统一记录于 `upstream.lock`）。PyPTO Lib 可作为独立依赖或通过小型适配层复用，保留许可证、出处和修改记录。不得复制整套 Serving 后将其包装为自研引擎。需要修改上游时，优先提交小型补丁；不提前 fork 编译器和设备运行时。机器环境配置、上游依赖构建、NPU 设备租约、健康监控与自动换卡统一复用外部 `AgentGates`（`<workspace>/AgentGates` 中的 `ail-npu` Adapter、共享 `device_runtime` 与 `run-pool`），`ail/` 生产代码保持零 AgentGates 依赖。ModalTests 继续维护 GPU 论文实验。TileFoundry 不再是主线依赖，可保留独立 Compiler 实验。

## 3. Runtime 架构与接口

```text
OpenAI API / SSE
        |
AIL Task Controller (later)
        |
AIL Engine / Request Scheduler / Hybrid Cache Manager
        |
Model semantics + BatchPlan / logical state contract
        |
Model Runner (PyPTO only initially)
        |
Optional Megakernel planning (later)
        |
PyPTO programs / compiler / orchestration
        |
Simpler device task execution + PTOAS / PTO ISA kernels
        |
CANN / Ascend950 PR / DT
```

AIL Scheduler 选择请求和 Token Budget。PyPTO Program 描述 Batch 内的计算任务、数据依赖和编排。Simpler 调度设备任务。三者不是同一个调度器。AIL 不直接管理 AICore ready queue，也不再实现通用 ACLGraph Capture/Replay 框架。Graph reuse 按固定版本 Simpler 的实际能力启用，P0 核对 A5 runtime mode；不默认支持动态拓扑、任意异步完成或跨 run Graph cache。

### 3.1 Host 侧接口（AIL 拟议 API）

```python
@dataclass
class BatchPlan:
    model_id: str
    mode: str                 # prefill / decode / verify
    request_ids: list[str]
    input_ids: tuple[int, ...]
    positions: tuple[int, ...]
    query_offsets: tuple[int, ...]
    seq_lens: tuple[int, ...]
    kv_block_tables: tuple[tuple[int, ...], ...]
    gdn_state_slots: tuple[int, ...]
    active_rows: tuple[bool, ...]
    output_indices: tuple[int, ...]
    epoch: int

class ModelRunner:
    def init_model(self, model_config, weight_source): ...
    def cache_capacity(self): ...
    def execute(self, plan: BatchPlan, reservation): ...
    def reset_slots(self, slots): ...
    def close(self): ...
```

上述接口为未来设计示例，不是 P0 的代码清单。逻辑 ID 不等于设备地址。实际批量元数据可用 Host 数组表示，不必为每个元素创建 Python 对象。BatchPlan 的元数据从 Host 映射到已驻留的设备 Buffer。模型适配层负责物理 Layout、Padding、ABI 参数次序和设备地址。首版采用同步执行；后续用 completion handle 代替同步等待。AIL 应在完成事件确认后发布缓存状态与输出。

### 3.2 PyPTO Program 粒度

首版先验证单个 GDN Block、Attention Block、FFN，再组合 Decoder Layer，最后编译 Prefill Forward 和 Decode Forward。不得以 Python 循环逐个提交 64 层作为最终性能路径。允许分组 Forward 作为可测的中间版本。比较单层、多层分组、全模型编排的编译成本、Workspace、Host Launch、设备调度开销和端到端性能。全模型编排不代表单个 AICore Kernel；Program 可含多个 Cube/Vector 任务。

### 3.3 常驻权重和缓存

PyPTO 文档给出 `CompiledProgram`、`ChipWorker.register()`、`alloc_tensor()` 和 `DeviceTensor`。AIL Worker 持有常驻权重、KV、GDN、Conv、Metadata、Scratch 和 Logits Buffer。权重加载一次；每次 Step 上传变化的输入和元数据。正常采样只传回必要结果；调试和融合可按需读取完整 Logits。普通 Host Tensor 参数可能触发 H2D/D2H，不能用它代替常驻权重。DeviceTensor 属于创建它的 Worker，不得直接跨 Worker 使用。若引用 pypto-serving 的 worker 适配层，应采用该版本公开的等价接口，不假定和 ChipWorker API 完全相同。

编译键至少包含上游版本、设备目标、模型配置、精度、Program 入口、容量规格、Layout ABI 和编译选项。实际长度放入 Runtime Metadata；只有需要静态特化的容量或布局变化才触发编译。预编译常用规格，记录 cache hit 和 JIT 编译耗时。不能假定全部算子支持任意动态 Shape。

### 3.4 依赖方向与状态所有权

使用下三角依赖原则，但不强制在 P0 创建六层目录。以下为长期模块边界，调用方向不等于 Python import 方向。组合入口注入实际实现；公共契约不反向导入实现。

| 模块 | 可依赖 | 不应依赖 |
|---|---|---|
| 模型语义、逻辑数据契约 | 标准库、必要的通用类型 | PyPTO、TLA、Simpler、Serving |
| Device Backend | 模型语义、逻辑契约、对应工具链 | 请求调度、协同策略、HTTP |
| Megakernel 规划 | 模型语义、任务与资源契约 | Serving、请求私有状态、特定模型名分支 |
| Request Runtime | 逻辑契约、Model Runner 接口 | 后端专属 Tensor、编译器内部 IR |
| Collaboration | Runtime 公共接口、TaskState | 私有设备 Buffer 与 Kernel 入口 |
| Serving/组合入口 | Runtime、Collaboration、具体实现注册 | 修改底层状态所有权 |

模型语义定义数学计算、权重映射、状态更新和误差标准。Backend 拥有物理 Layout、Buffer、编译产物和同步机制。Runtime 拥有请求生命周期、逻辑缓存分配和完成后的提交。Backend 不应改变请求的逻辑序列长度。请求状态不应持有 PyPTO `DeviceTensor` 或 TLA 专属类型。P0 可直接使用具体 Runner；第二实现出现后，再提取共享 Protocol。

## 4. Qwen3.8 模型实现

### 4.1 模型组成

模型文本主体包含 64 层：48 层 GDN、16 层 Gated Attention。首版不启用视觉或 MTP。GDN Block 包含 QKV/Z/A/B 投影、短卷积、QK Norm、Gate、Delta Rule、Gated RMSNorm、输出投影。GDN Block 不等于完整 Decoder Layer；还需输入归一化、Residual、FFN、后归一化和模型头。

| 部件 | 来源与实施 |
|---|---|
| 权重 | safetensors，核对 config、张量名和层序；Host lazy staging |
| GDN Prefill | 复用 pypto-lib `gdn_layer.py`、`gdn_block.py` 的算法；验证 A5；补 BF16 投影版本 |
| GDN Decode | 独立单 Token recurrence + causal conv update；不直接套用大 Chunk |
| Gated Attention | 复用 Qwen3-14B Paged Attention 的机制；补 Gating、QK Norm、RoPE 和不同 head geometry |
| FFN | PyPTO GEMM、SwiGLU、Residual / RMSNorm 组合 |
| Embedding / LM Head | PyPTO Program，保留完整 Logits 的调试路径 |
| Sampling | 首版 Host greedy；后续设备端 greedy/top-k/top-p，按需输出 Logits |
| MXFP8 | 独立权重与精度路径；先验证 A5 MX matmul、scale、packing 与累积 dtype |

GDN 数学参考使用 FP32/FP64 CPU 计算。对真实权重测试 Prefill 与逐 Token Decode 的等价性、短卷积历史和非零初始状态。BF16 和 INT8 W8A8 不能混为同一精度路径。若 BF16 适配阻塞，则先完成 GDN W8A8 组件验证，同时保留 BF16 完整模型目标；不能以局部量化测试宣布 BF16 全模型通过。

### 4.2 动态请求

优先用稳定容量与 Runtime Metadata 表达 Packed Prefill 和 Decode。Prefill 元数据记录每个请求的 Token 范围、真实长度、Conv/GDN owner。Decode 元数据记录每个请求的有效行及 Cache Slot。Padding 不得改变缓存和状态。先测试请求长度 1、127、128、129、255、256、257、长短混合、空活跃行及 Chunk Boundary；不假定上游对任意 ragged shape 已验证。

## 5. Hybrid Cache 与 Scheduler

### 5.1 两级内存管理

AIL 管理跨 Step 的持久模型状态。Simpler 管理 Program 内任务临时 Buffer、依赖和执行资源。不得让两个 allocator 同时拥有一段内存的释放权。按当前模型参数估算，BF16 KV 约 64 KiB/Token，FP32 GDN 矩阵约 144 MiB/活跃请求；另计卷积、Workspace、Padding、快照与权重。根据真机内存测量设定池容量。

逻辑 CacheHandle 包含 `model_id`、`request_id`、`generation`、`computed_len`、`kv_pages`、`gdn_slot`、`conv_slot`。KV Page 可引用计数共享；GDN 和 Conv 工作状态按请求隔离。Prefix 命中需要匹配的 KV 与递归状态快照，或者从最近一致的快照重算。缓存键包含模型 revision、精度与 token prefix；禁止跨模型直接复用数值缓存。

### 5.2 状态提交

1. 分配 KV Page 与 GDN/Conv Slot。
2. 绑定 BatchPlan、输入元数据及常驻设备 Buffer。
3. 执行 PyPTO Program。
4. 等待设备完成事件。
5. 提交已计算 Token 的缓存长度和状态版本。
6. 发布采样 Token，并更新请求生命周期。

新采样 Token 与已计算 Token 应区分。失败时，如果 Program 已原位修改 GDN 或 Conv，释放 reservation 不能撤销修改。首版使受影响请求失效；设备错误时按 runtime 契约隔离或重启 Worker。后续通过 Copy-on-Write、Checkpoint + Replay 或双缓冲支持真正的 abort。取消请求须等待在途任务停止访问 Buffer 后才回收。

### 5.3 调度器路线

S0：单请求 Prefill/Decode。S1：Continuous Batching + Paged KV + GDN Slot。S2：Chunked Prefill，先分离 Prefill/Decode Batch。S3：Hybrid Prefix Cache、资源准入、Mixed Batch。S4：多模型请求调度。AIL 保留 Python Host 控制；根据 CPU Profiling 决定是否引入 C++。

## 6. PyPTO 编译与设备优化

PyPTO 负责 Tensor/Tile Lowering、Orchestration、设备代码生成。Simpler 负责 DAG 任务派发和依赖执行。任务依赖以 Buffer 契约为基础；`manual_scope` 和显式 `deps` 只在 Profiling 证明有收益后启用。手工依赖应覆盖 RAW/WAR/WAW 与状态复用，不能只核对数学数据流。对 stateful Program 做 Profiling replay 时先恢复初始状态；不得重复更新真实请求状态。

在 P2-PERF 中，AIL 已将多算子分散发射收敛为 **64 层统一 Layer-Composite 执行架构**：
- `PyPTODecoderLayerRunner` 通过 `PyPTOCompositeLayerExecutor`（`use_layer_composite=True` 默认开启，配合 `PyPTOBackend.select_default_runtime()` 与 `PyPTOQwen38Runner.DEFAULT_PRODUCTION_RUNTIME = "percounter"` 在默认入口自动启用 `percounter`，同时保留 `tensormap_and_ringbuffer` 与 `host_build_graph` 显式切换能力）将 GDN 层（48 层）与 Attention 层（16 层）分别编排为 Decoder Layer 级 Program，使单请求 **Decode 从 947 次发射收敛至 67 次发射（64 个 Decoder Layer 各 1-launch/step + Token IO/final_norm 共 3-launch/step），`T=134` Prefill 从 7,658 次收敛至 197 次（`percounter` 默认 1-launch/layer；`TMR` GDN 2-split 路径为 341 次）**，同卡同口径未插桩配对基准下 `T=134` Prefill 达 `705.98 ms`（`13.91x` vs `r0_tmr_uninstrumented` `9,821.74 ms`）、Decode 均值达 `75.73 ms/tok`（中位 `75.41 ms/tok`，`13.204 tok/s`，`41.91x` mean / `38.57x` median vs `r0_tmr_uninstrumented`；vs 初轮未开 Tail 的 `R0` 基线 `22,890 ms / 2,882.19 ms` 分别为 `32.42x` / `38.06x`）。在复合层 4 处 `res1` 残差路径中显式先将 `acc_o` 舍入至 BF16 再加残差，严格对齐 `full_golden` 数值语义（修复 `seq_t130` `DEC_01`）。
- **Resident Tail Prefill**：GDN/Attn Prefill 在 `physical_capacity=64` 静态编译常驻空间下引入逻辑有效长度 `valid_t`（覆盖 `T % 64 != 0` 尾部块与短提示词，避免重编译与尾块回退单步 Decode，`tail_decode_steps=0`），实现 64 层 `worker_occupied_cids = 9` 稳定常驻（`64-chunk` 固定 Program 集合）。
- **Non-overlapping `[STRACE]` Telemetry 契约**：`ail/backends/pypto/strace.py`、`ail/backends/pypto/qwen3_8_runner.py` 与 `experiments/megakernel/timing.py` 严格划分不重叠时间片（`python_loop_glue_ms` / `output_token_selection_ms` / `sync_wait_ms` / `host_dispatch_overhead_ms` / `device_wall_ms` / `aicore_wall_ms` / `device_init_teardown_ms`），防止在 `launch`/`sync` 边界重复计入时间。
- **P5 阶段 Program 合并与真批处理解码（已完成默认生产路径升格专项，`READY_FOR_REVIEW`；`use_llla_block_decode` / `use_batched_llla_decode` 默认启用，支持显式 `False` / `--no-use-llla-block-decode` 回退）**：
  - `PyPTOQwen38Runner.__init__` 采用 `use_llla_block_decode: bool | None = None` 自动解析策略：在 `percounter` + `use_layer_composite=True` + 符合 `LLLA_PATTERN` 的模型上默认启用 4 层 LLLA Decode 与融合 LM Head（单请求 `18` launches / `11` CIDs）；显式传入 `tensormap_and_ringbuffer` / `host_build_graph` / 非 LLLA 结构或 `use_llla_block_decode=False` 时安全回退至 `False`（显式传入 `True` 时维持 fail-closed 报错）。`PyPTOQwen38ServingAdapter`、`PyPTOQwen38BatchedServingAdapter` 与 `ail/serving/app.py` 均将 `use_llla_block_decode` 与 `use_batched_llla_decode` 默认设为 `True`（CLI `--no-use-llla-block-decode` 可显式关闭；批处理共享 `18` launches / `13` CIDs）。
  - **4 层 LLLA 块级 Decode 与融合 LM Head（`ail/backends/pypto/p5_program_granularity.py`）**：将 `Qwen3.8-27B` 的 16 组 `LLLA` 单元（每块 3 GDN + 1 FullAttn）内联为 4 层合一 Program（激活通过双隐藏 Ping-Pong Buffer 传递、零层间 H2D/D2H），并将 `final_norm + lm_head` 融合为单个 Program，使单请求 **64 层 Decode 发射次数从 67 次降至 18 次**（`percounter`，`11/64` CIDs；Card 2 PR 实测 `68.39 ms` mean / `14.62 tok/s`，相对同轮 67 次发射基线 `88.77 ms / 11.27 tok/s` 提速 **`1.298x`**，`8/8` 步 `rel_l2 = 0.0`）。
  - **真批处理 LLLA Decode 与零拷贝连续槽位池（`ail/backends/pypto/p5_batched_decode.py`、`backend.py`、`handles.py`）**：通过 `PyPTOBackend.alloc_buffer_view`（`ChipWorker.view_tensor` 包装，单一物理 owner 与视图偏移拷贝 `_worker_copy_h2d`/`_worker_copy_d2h`）与 `ContiguousSlotStatePool`（`[max_slots, ...]` 连续设备状态池）为 P4 调度器提供零拷贝单请求预填充及跨多请求批处理解码复用，以 **每批总计 18 次发射**执行 `1 <= active_b <= max_slots <= 16`；Card 2 PR 实测 `B=4` 异构 24 点 `rel_l2 = 0.0`（`24/24 argmax_match`），吞吐从 `B=1` `15.92 tok/s`（`62.80 ms`）提升至 `B=4` **`58.52 tok/s`**（`68.36 ms`，`3.675x`）与 `B=8` **`105.55 tok/s`**（`75.79 ms`，**`6.628x`**，`13/64` CIDs）。

| 优化层 | 首选工作 |
|---|---|
| Host | 预注册 Program、常驻权重、减少 Metadata copy、合并 dispatch |
| Program | GDN Block、Layer Group、全模型编排；减少 GM 中间结果与重复调度 |
| Device DAG | AIC/AIV overlap、任务粒度、ready queue、Graph reuse |
| A5 Kernel | MXFP8、Cube/Vector 协作、片上 Buffer、Tile、流水、Layout |
| Serving | Batch、Hybrid Cache、Prefix、请求延迟与吞吐 |

PyPTO Toolkit、`[STRACE]` 非重叠遥测、Simpler trace、CANN msprof（若环境支持）用于定位瓶颈。每次记录 Host wall time、graph build、device execution、kernel、H2D/D2H、冷启动与常驻内存。Simulator 仅用于功能调试，不作为真机性能证据。PyPTO Lib `PYPTO_BENCH` 等工具可作为 Microbenchmark，端到端以真实客户端为准。

## 6.1 Megakernel 研究架构

Megakernel 是一条可选编译优化路径，不是 AIL 的启动依赖。AIL 保留普通 PyPTO 执行路径（Component 组合模式与 Layer-Composite 融合模式共存）。PyPTO 表达 Tensor、Tile 和 Orchestration。Simpler 提供设备调度。研究模块优先扩展上游 Pass 或 Scheduler，不创建第二套编译器或设备 Runtime。

| 执行层级 | 含义 | 验证依据 |
|---|---|---|
| M0 | 独立算子提交 | Host 提交次数及 Kernel trace |
| M1 | 算子融合或 Mixed Kernel | 编译产物、数据搬运及同步 |
| M2 | 多 Task 的 Program | Task DAG 与实际执行路径 |
| M3 | AICore 常驻任务执行 | Resident Scheduler 入口与真机 trace |

一次 Host 提交不等于一个物理 Kernel。常驻调度不保证中间数据留在片上。HBG（Host Build Graph）和 TMR（TensorMap and RingBuffer）应按实际版本区分。公开 A5 HBG 文档描述 AICore Resident Scheduler，但 AIL 尚未验证 PR/DT 的实际集成路径。不能将异步完成设计文档视为已实现能力。

未来编译优化应围绕五类决策：Task Decomposition、Dependency Refinement、Resource Scheduling、Memory Planning、Execution Lowering。Task Region 描述真实读写范围与资源需求。依赖分析覆盖 RAW、WAR、WAW、别名、归约及 Buffer 复用。运行时完成信号保证正确性；静态 Cost Model 只用于选择执行策略。优先复用 PyPTO 现有 IR 和依赖表达。若需要额外描述，先从最小实验数据结构开始。

| 阶段 | 任务 | 验收 |
|---|---|---|
| MK0 | 核查 HBG/TMR 及 A5 Resident Scheduler | 源码 revision、入口、真机 trace 或阻塞 |
| MK1 | GEMM → SiLU → Mul，对比粗/细依赖 | 同一数学语义、输入、精度、Tile；真机输出与原始 trace |
| MK2 | GDN Decode Block | 与普通 Program 对照；验证非零递归状态 |
| MK3 | 自动 Task 划分与依赖细化 | 至少两个非同构计算图共用机制；无按模型名分支 |
| MK4 | 资源和内存规划 | 验证 AIC/AIV、GM、片上 Buffer 与前进性 |
| MK5 | Decoder Layer / Model Decode | 测量编译时间、Workspace、TPOT、吞吐 |
| MK6 | 动态 Batch、MTP、MoE | 动态数据依赖及状态提交正确 |
| MK7 | 多模型联合任务图 | 私有模型状态；仅在资源互补时启用 |

MK1 不要求获得加速。若 HBG 无法运行，保留 TMR 或普通 Program 结果，明确 MK0 的 HBG 子项阻塞。P0 基础必需项与研究探针分别验收，详见 `P0_TEAMWORK.md`。记录粗粒度依赖与细粒度依赖，不将源码中的可达分支当作执行证据。先测单算子、相同算子的组合执行、TMR、HBG；若设备支持，则增加 ACLGraph 对照。在 P2-PERF 三 Runtime 全量 64 层真机实测与同卡同口径返工复测中，**`percounter` + `PyPTOCompositeLayerExecutor` 综合胜出并成为 64 层生产默认路径**（配对未插桩 Decode `75.73 ms/tok` mean / `75.41 ms/tok` med、`13.204 tok/s`，`T=134` Prefill `705.98 ms`，`[STRACE]` Device Wall 中位 `42.81 ms`，`worker_occupied_cids = 9`；`TMR` 同口径未插桩为 `3,173.97 ms` Decode / `9,821.74 ms` Prefill，`TMR` layer-composite 为 `286.95–288.83 ms` Decode 且 uninstrumented 长跑曾复现 NaN 失败；`HBG` 为 `90.39 ms` Decode、`11.06 tok/s` / `791.64 ms` Prefill、`aicore_wall` `44.06 ms`，单卡可运行但整体开销高于 `percounter`，留作动态调度研究路径）。比较需固定精度、Layout、工作量和 Tile；报告 Host 时间、设备时间、Task 数量、同步、GM 流量（若可测）、Workspace。无硬件计数器时标记 NOT_RUN，不用估算值替代。

参考：
- https://www.pypto.ai/simpler/zh-cn/a5-hbg-aicore-walkthrough/
- https://www.pypto.ai/simpler/zh-cn/a5-hbg-aicore-walkthrough/02-ready-execution/
- https://arxiv.org/abs/2512.22219
- https://arxiv.org/abs/2604.13327

## 6.2 TLA 扩展边界（未来研究）

TLA 是 Triton-Ascend 的硬件亲和 Kernel 编程接口。公开 main 中的 `@tla.jit`、`alloc`、DMA、Cube/Vector Scope、SIMD VF、`scope.cube.task`、`scope.vector.task`、`pipeline` 和 Buffer Token 为 Ascend950 核内流水提供语言基础。Task Scope 属于编译期 Kernel 区域，不等于 Simpler Runtime Task DAG。源码存在接口不代表目标服务器已支持对应功能。

```text
Model semantics / BatchPlan / state effects
                 |
       Model Runner contract
       /                    \
PyPTO model programs       TLA kernels + external orchestration (future)
       |                    |
PyPTO compiler             AscendNPU-IR / BiSheng
       |                    |                 \
Simpler execution          Triton launcher    Simpler task ABI adapter (research)
       |                    |                 |
                  Ascend950 PR / DT
```

| 路线 | 执行方式 | 前提 |
|---|---|---|
| TLA 独立后端 | TLA 编译，Triton Launcher 执行 | Kernel 真机正确；Buffer 生命周期与同步成立 |
| TLA + Simpler | TLA 编译的任务函数进入 Resident Scheduler | 设备调用 ABI、链接、Core Context 与 Completion 实验通过 |
| TLA 自研设备 Runtime | 另行设计跨 Kernel 调度 | 现有执行基础设施无法满足实测需求；人工批准 |

不建立统一 DSL。共享数学契约、测试输入和状态语义，不统一 Tile Layout 或调度方式。PyPTO Program 放入 `ail/backends/pypto/programs/`。TLA 接入时再创建 `ail/backends/tla/`。不能直接把常规 `@tla.jit` 编译产物当作 Simpler Worker 的可调用函数。

混合执行需要验证：目标架构及二进制 ABI；设备函数入口与重定位；参数、Workspace 和 Core/Sub-block Context；片上资源；Flag/Buffer Token 生命周期；完成事件与内存可见性；Allocator 所有权、跨 Runtime Stream 同步与 Buffer 互操作。未证明零拷贝前，不宣称零拷贝。先测试独立 Kernel，再测试跨 Runtime 交换，最后研究设备侧调用。若 ABI 不兼容，保留独立后端路线，不以自研 Runtime 作为默认补救。

自动 Megakernel 规划的长期输入是计算依赖和读写区域，输出是带资源与状态约束的 Scheduled Task Graph。后端分别 Lowering 到 PyPTO 或 TLA 的计算程序，并选择已验证的执行机制。TLA Lowering 可能将多个 Task 合并为 Mixed Kernel。此为研究目标，不是已实现通用 IR；优先在现有 PyPTO/AscendNPU-IR 中扩展，不创建并行的全栈编译器。

| 阶段 | 内容 |
|---|---|
| T0（P0） | 只保留文档边界和工程约束 |
| T1–T2 | TLA Add / BF16 GEMM / Cube/Vector Pipeline |
| T3 | 同一 GDN Decode 语义和独立 Golden |
| T4–T5 | Buffer 互操作、独立 TLA Runner |
| T6 | TLA 到 Simpler 的设备函数 ABI 最小验证 |
| T7–T9 | 自动 Task Graph Lowering、混合任务图、多模型执行 |

T1 之后需要人工授权。P0 不安装 TLA、不实现 TLA Runner、不创建 TLA 目录或 ABI Adapter。

## 7. 协同推理架构

```text
Task Controller
  -> Generate / Sync / Verify / Route / Commit / Finish
  -> ModelSession A, ModelSession B
  -> AIL Scheduler per worker / unified admission
  -> PyPTO Programs -> Simpler -> Ascend
```

TaskState 保存共享逻辑文本、分支、工具结果和预算。ModelSession 保存本模型 Tokenizer、Token Cursor、CacheHandle 和状态版本。模型切换先对新文本 Tokenize，再补算未处理前缀；不同 Tokenizer 可能改变已有尾部 Token，须回滚或重算。双模型 Logits Fusion 只在词表和 Token ID 映射兼容且已验证时启用。初期两个模型各使用一张设备；单卡共存、跨模型设备图编排和 MTP 作为后续研究，不假定 Simpler 可跨 Worker 共享缓存。

在 P6 阶段，AIL 已落地合同层与算法实验框架：`ail/contracts/collaboration.py` 定义 `CollabBudget`、`ModelRoleSpec`、`TaskState`、`SyncResult`、`StepGenerationResult`、`CollabStepRecord`、`CollabTaskResult`、`ParetoPoint`、`ParetoReport`、`CollabSessionProtocol` 与 `CollabVerifierProtocol`；`ail/collaboration/` 实现 `EngineModelSession`（基于文本/Token 游标 `sync_prefix` 最长公共前缀回滚与 `ServingEngineProtocol` 增量同步）、`TaskController`（严格执行 `max_steps`/`max_total_tokens`/`max_sync_tokens`/`max_wall_seconds` 预算上限并对比 `single_a`、`single_b`、`multi_a`、`multi_b`、`independent_fusion` 与 `dynamic_collab` 六臂策略）、`ExactNumericVerifier`/`StructuredChoiceVerifier`/`CallableTaskVerifier` 与 `evaluate_pareto_frontier`（含 2000 次 bootstrap 95% 置信区间及精确打平/缺省基线自动延后 `defer_token_level_fusion` 门控）；`experiments/collaboration/` 提供 12 题基准集（`build_p6_benchmark_tasks`）与 `cpu-sim` / Card 2 单模型双 Profile 真机六臂对比套件。多卡物理异构第二模型及跨设备 `ModelSession` 编排仍严格归属 P7。

先在成熟 Ascend 推理框架或获准的 API 上验证独立融合、Step Routing、Early Exit。再接入 AIL。对照组包括 A、B、A+A、B+B、A+B 独立融合、A+B 动态协作。统计全部生成、Prefill、拒绝与同步 Token、设备秒数、完成时间、任务成功率。按成功任务计成本；固定预算并报告置信区间。若不能改善质量-成本 Pareto Frontier，则暂缓 Token-level Fusion。

PyPTO Lib 已公开 DeepSeek V4.1 Flash 与 GLM-5.3-Flash 开发目录，后者已有 A2/A3 多卡 Serving 记录；并不代表两者可直接在当前 950 PR/DT 上部署。第二模型仍以设备数量、精度、模型能力和成本实测选型。

## 8. 实施里程碑

| 阶段 | 任务 | 验收 |
|---|---|---|
| P0 | 检查服务器；锁定工具链；最小真机计算、常驻状态、GDN 探针、MK0–MK1 | 已完成 `ACCEPTED`：Card 2 PR 基础必需项全部通过；`P0-MK0/MK1` 与 `P0-GDN` 通过；`P0-DT` 保留 `NOT_RUN / BLOCKED` |
| P0.1 | 工程化迁移至外部 `AgentGates`（`ail-npu` Adapter、共享 `device_runtime`、`run-pool`）；退役 `runners/cli.py` 与重复 env 包装 | `ail-npu-{cpu,build,device,e2e,megakernel,gdn}` 与 `run-pool` 门禁验证；`ail/` 零 AgentGates 依赖；仅使用授权 Card 2 |
| P1 | 复用并适配 Qwen3.8 GDN、Attention、FFN | PR 真机通过真实权重组件 Golden；分别记录 Prefill/Decode 和 state |
| P2 | 组合 64 层、加载完整权重、采样 | 单请求完整生成；逐层、Logits、连续 Decode 对照；无完整框架旁路（见 `docs/P2_review.md`） |
| P2-PERF | 64 层 Layer-Composite 融合、Resident Tail Prefill、`percounter` 默认入口、5 臂配对基准与 `res1` BF16 数值修复 | 已完成 `ACCEPTED`（`2026-12-08`）：`ail-npu-model` smoke / `ail-npu-model-regression`（`78/78` 含 `test_qwen3_8_full_a5.py` `10/10`）/ `ail-npu-model-perf`（`paired`）/ 合入后 `run-pool`（`31f6c031`）全 `PASS`，配对未插桩 `75.73 ms` mean / `13.204 tok/s`，6/6 序列 `198/198` argmax 与 `192/192` generate 一致，`9` CIDs；3 条必测 `PERF_SEQ_*` 严格双参考仍如实记为 `PARTIAL`（见 `docs/P2_PERF_review.md`） |
| P3 | HTTP/SSE、请求生命周期、取消 | 已完成 `ACCEPTED`（`2026-12-08`）：纯标准库 OpenAI HTTP/SSE 服务、S0 单请求生命周期引擎与断连取消复位隔离；CPU `240/240`、`Ascend950PR npu:2` 真实 27B BF16 E2E `PASS`（`percounter+layer` `9` CIDs，HBM `58990->58957 MiB` 零泄漏，`VmHWM 3279.4 MiB`），两轮冷启动独立审阅 `APPROVE`（`OPENAI-PY-SDK` 与 `P0-DT` 如实记为 `NOT_RUN`；见 `docs/P3_review.md`） |
| P4 | Hybrid Cache、Continuous Batching、Chunked Prefill | 已完成 `ACCEPTED`（`2026-12-08`）：`HybridCacheManager`、`ContinuousBatchingEngine`、多槽位 `PyPTOQwen38BatchedServingAdapter` 与前缀快照缓存；CPU `249/249`、`Ascend950PR npu:2` `AgentGates ail-npu-serving` P3+P4 `2/2 PASS`（`runId=f728dd0e`，`prefix_hits=1`，HBM `-4.0 MiB`，`cids=9`），Round 2 冷启动审阅 `APPROVE`（`P0-DT`/`OPENAI-PY-SDK` `NOT_RUN`；见 `docs/P4_review.md`） |
| P5 | PyPTO Program 粒度、常驻 Buffer、设备 DAG 与 A5 Kernel 优化 | 已完成 `ACCEPTED`（`2026-12-10`；默认生产路径升格专项 `READY_FOR_REVIEW` `2026-12-11`）：完成 `4` 层 LLLA Decode + 融合 `final_norm+lm_head`（`67 -> 18` 次发射，`B=1` `14.62 tok/s` `1.298x`，`11` CIDs）及零拷贝 `ContiguousSlotStatePool` + 真批处理 LLLA Decode（`18` 次发射/批，`B=4` `58.52 tok/s` `3.675x`、`B=8` `105.55 tok/s` `6.628x`，异构 `rel_l2=0.0`，`13` CIDs）；默认生产路径升格专项在 `percounter` 上默认开启 LLLA 与批处理解码（CPU `264/264`、`AgentGates ail-npu-cpu` `264/264` 含 `tests/p5`+`tests/p6`、`ail-npu-serving` P3+P4 `2/2`、`ail-npu-model` smoke `18` launches / `11` CIDs / `32/32` 校验、冷启动独立审阅 `APPROVE`；见 `docs/P5_review.md` 与 `docs/P5_default_promotion_review.md`）；`Ascend950DT` 与同精度 `vLLM Ascend` 对照保留 **`NOT_RUN`** |
| P6 | 协同算法实验，可与 P1-P5 并行 | 已完成 `ACCEPTED`（`2026-12-11`）：交付 `ail/contracts/collaboration.py`、`ail/collaboration/`（`EngineModelSession`、`TaskController`、Verifier 与 Bootstrap `evaluate_pareto_frontier`）及 `experiments/collaboration/` 六臂基准；CPU `263/263`、`AgentGates ail-npu-cpu` `PASS`（`249/249`）、`cpu-sim` 互补（`dynamic_collab` `12/12` `4.686s` vs `single_b` `8.677s`，`-46.0%`）与对抗机制（默认触发 `defer_token_level_fusion`）、Card 2 真机 `Qwen/Qwen3.8-27B` 单模型双 Profile（`1/1`，`11/64` CIDs，`ail_owned_bytes_delta=0`，如实记录外部共享争用）与 R2 冷启动独立审阅 `APPROVE`；`Ascend950DT` 与物理第二模型/双卡调度（属 P7）保留 **`NOT_RUN`**（见 `docs/P6_review.md`） |
| P7 | 第二模型、ModelSession、双设备调度 | 两模型真实运行；增量同步与任务级成本记录 |
| P8 | MXFP8、Prefix、MTP、稀疏融合与论文移植 | 每个特性独立对照，不承诺全场景持平 |

P1 可以先用小规格模型或随机权重验证设备链路，但 P2 验收应使用完整真实 Qwen3.8 权重。若 A5 编译或真机缺口阻塞，先定位并修复上游最小复现，不用 torch_npu 完整 Forward 替代 PyPTO 主路径。

## 9. 评测与实验记录

| 输入/输出 Tokens | 并发 | 用途 |
|---|---:|---|
| 1024/256 | 1 | 低延迟 |
| 8064/128 | 1 | 长 Prefill |
| 1024/1024 | 1 | 长 Decode |
| 2048/256 | 8 | 中并发 |
| 2048/512 | 32 | 高并发，须确认缓存容量 |
| 32768/256 | 4 | 长上下文扩展 |

基线固定设备、模型 revision、精度、TP、缓存精度、请求数据、采样、Prefix、MTP 与 Warmup。实际请求长度含模板及生成上限。分别报告冷启动与 warm serving；吞吐与 TTFT、TPOT、P99、SLO Goodput。初始目标：吞吐和 Goodput 至少为 matched baseline 的 95%，P50/P99 延迟不超过 110%。每项至少三轮，记录原始结果、版本与失败；阈值是计划，不是测量结果。PyPTO Serving 若仅支持不同模型，则只能作为架构与公共组件的参考，不能直接作为 Qwen3.8 服务性能基线。

## 10. 环境、预算与安全

ModalTests 保持独立。GPU 用于官方论文最小复现、CPU/CUDA Golden、必要 SGLang 基准；计划内费用不超过每月 24 美元，保留 6 美元。实际费用包含 CPU、内存与 GPU；设置任务 timeout、并发上限和月度账单核对，预算检查失败时停止 GPU 任务。多卡论文实验可能超出额度。

警告：未经明确授权，不应向外部 Agent、GitHub 或 Modal 上传公司内网源码、非公开芯片资料、CANN 安装包、模型权重、日志或用户数据。先确认服务器与外部 Agent 接入方式获准。使用隔离目录和只读权重路径。不得擅自升级共享服务器 Driver 或系统 CANN，不得占用未授权设备。

## 11. P0 首轮 Agent 任务与人审阅

首轮范围以 `P0_TEAMWORK.md` 为准。首轮不下载完整 27B 权重，不启用 HTTP 服务，不实现 Continuous Batching、完整 Hybrid Cache 或自动 Megakernel Pass。若已有本地授权权重，可抽取 GDN 组件验证。没有权重时用固定种子的测试输入，并注明限制。完整模型基线推迟到 P1/P2。

Agent 自主完成范围内的实现和测试。独立 Agent 审查代码及证据。人类 Reviewer 在里程碑结束时检查设计、Diff、测试和未解决问题。Agent 可提交任务分支，但不得自行合并主分支、推送或修改规则。基础必需项通过后，状态为 READY_FOR_REVIEW；未通过时为 PARTIAL 或 BLOCKED。人工接受前不使用 ACCEPTED。规则见 `AGENTS.md` 与 `.agents/rules/`。规则不代替系统权限。每个任务在独立 Git Worktree 中执行，协调者先确定共享契约和独占文件，审阅者复核集成 Commit。结构重整与功能变更分开提交（仅在存在结构重整时）。四联回执见 `docs/review_receipt_template.md`：范围与 Diff、设计与不变量、复现实验与证据、结论与人工决策。规则仅通过常规测试、外部 `AgentGates`（`ail-npu` Adapter、共享 `device_runtime` 与 `run-pool`）和人审阅执行，不在 AIL 内建设 AgentGates、Policy Engine 或复杂状态机。

## 12. 参考与未确认条件

公开资料（沿用此前 2026-12-01 调研记录；本次未重新逐项联网验证）：

- PyPTO 生态：https://www.pypto.ai/
- PyPTO 编译器：https://github.com/hw-native-sys/pypto
- 编译及执行：https://www.pypto.ai/pypto/user/execution/
- 常驻 Buffer：https://www.pypto.ai/pypto/user/execution/01-run/
- Simpler：https://github.com/hw-native-sys/simpler
- Simpler 文档：https://www.pypto.ai/simpler/
- A5 Graph 设计：https://www.pypto.ai/simpler/zh-cn/design/a5-hbg-graph-task/
- PyPTO Lib: https://github.com/hw-native-sys/pypto-lib
- Qwen3.8 GDN: https://www.pypto.ai/pypto-lib/models/qwen3_8_27b/
- PyPTO 性能调试：https://www.pypto.ai/pypto-lib/debug-and-tune/performance-tuning/
- PyPTO Serving: https://github.com/hw-native-sys/pypto-serving
- Serving 模型集成：https://www.pypto.ai/pypto-serving/developer-guide/model-integration/
- DeepSeek V4.1 Flash: https://www.pypto.ai/pypto-lib/models/deepseek_v4_1_flash/
- GLM-5.3-Flash: https://www.pypto.ai/pypto-lib/models/glm5_3_flash/
- CANN 9.2 PyPTO: https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/pyptoopdevg/docs/en/guide/introduction.md

TLA 源码（此前读取 main）：
- https://github.com/triton-lang/triton-ascend/tree/main/third_party/ascend/language/tla
- https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/language/tla/jit.py
- https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/language/tla/scope.py
- https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/language/tla/sync.py

已固定环境与 Runtime 分工（P0/P0.1，`upstream.lock` 为唯一真源）：CANN `9.3.0`（`V100R001C13B066`）、`hw-native-sys/pypto@79e2fb55`、`simpler@dcb6a367`（含跟踪管理的 CANN 9.3.0 `hcomm::ccu` 兼容补丁）、`pto-isa@45435c06`、`PTOAS v0.79`、`pypto-lib@c8a48d12`；Ascend950 PR Cards `0, 1, 2` 为当前授权 PR 真机资源池（由 AgentGates `allowed_npu_devices = [0, 1, 2]` 统一管理，DT 为可选非阻塞扩展）；自 P2-PERF 起，**`percounter` + `PyPTOCompositeLayerExecutor`（`use_layer_composite=True`）为 64 层默认生产执行路径**，同时保留 `tensormap_and_ringbuffer`（`TMR`，P1 组件开发兼容路径）与 `host_build_graph`（`HBG`，动态 Resident Scheduler 研究路径）。待验证的技术条件：Ascend950 DT（可选）、A5 GDN 完整算子缺口、BF16 TP1 容量、量化 ABI、第二模型能力与成本、TLA 与 Simpler 设备 ABI 及 Buffer 互操作。本文接口属于 AIL 设计，不是对上游 API 的保证。所有目标阈值均为拟议工程指标。
