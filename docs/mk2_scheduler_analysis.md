# MK2-R0：Simpler 调度器源码深度分析与 10 个核心调度问题解答

> 本文档依据工作区当前绑定的外部依赖源码（`pypto@79e2fb55`、`simpler@dcb6a367`，路径位于 `/home/s00653124/workspace/.ail_deps/pypto/` 及其 `runtime/`）逐行查证编写，严格区分 `tensormap_and_ringbuffer`、`percounter`（在 PyPTO Python `passes.RuntimeKind` 中映射为 `HOST_BUILD_GRAPH`）和 `host_build_graph`（`HOST_BUILD_GRAPH_EXPERIMENTAL`，即 AICore Resident Graph Scheduler）三种调度路径，并回答 MK2-R0 的全部 10 个调度核心问题。

---

## 0. 三种运行时与 `RuntimeKind` 映射关系总览

在进入 10 个具体问题前，先明确 AIL / PyPTO 对三种 Ascend950 (A5) Simpler 运行时的名称与实际路径映射（已在 `experiments/megakernel/programs.py:43-47` 与 `ail/backends/pypto/backend.py` 中确认）：

| 实验命名 (`runtime_name`) | `pypto.passes.RuntimeKind` | Simpler 源码目录 | 核心执行范式 |
|---|---|---|---|
| `tensormap_and_ringbuffer` | `TENSORMAP_AND_RINGBUFFER` | `runtime/src/a5/runtime/tensormap_and_ringbuffer/` | AICPU 并发动态编排 + AICPU 多核调度分发 + `TaskAllocator`（`TaskRing` + `HeapRing`）/ `FaninPool` / `DepListPool` 动态分配（Host 侧通过 `api->acquire_pooled_gm_heap()` 获取 `DeviceArena` GM 堆） |
| `percounter` | `HOST_BUILD_GRAPH` | `runtime/src/a5/runtime/percounter/`（通过 `scheduler_extension_select` 接入 `host_build_graph` Host 流程） | Host 静态建图 + Host 静态日历（Calendar）生成 + 二进制镜像下发 + AICore 直接执行静态日历 & 核间 Peer DMB/CntNotify 直通同步 |
| `host_build_graph` | `HOST_BUILD_GRAPH_EXPERIMENTAL` | `runtime/src/a5/runtime/host_build_graph/` + `runtime/src/common/host_build_graph/` | Host 静态建图 + 静态拓扑/MIX/Supply 预规划 + 常驻 AICore Resident Scheduler 动态/分布式抢占派发 + AICPU 启动与监控 |

---

## Q1. 静态调度器的静态日程（Calendar）是在哪一阶段生成的？具体调用路径和涉及的关键文件/函数有哪些？

**结论**：静态日程（Calendar）既不是在 PyPTO 离线编译阶段生成的，也不是在 AICPU 或 AICore 上生成的，而是在 **Host 侧每一次可调用对象绑定/提交运行时镜像阶段（`bind_callable_to_runtime_impl` -> `resume_host_plan` -> `commit_host_plan` -> `create_scheduler_state`）** 由 `percounter` 扩展动态构建的；其中 **首次执行（Cache Miss）** 生成无耗时先验的冷日程（Cold Calendar），**首轮执行完成后通过异步回调（Cache Training）** 在 Host 上生成重调度后的缓存日程，后续同构调用直接 **命中 `CalendarCache`（Cache Hit）** 复用并只重新生成可执行日历镜像（Range Calendar）。

### `percounter` 精确调用路径与源码定位

1. **Host 绑定入口**：`runtime/src/a5/runtime/host_build_graph/host/runtime_maker.cpp:2794-3039`
   - `bind_callable_to_runtime_impl`（`runtime_maker.cpp:2794`）完成参数 H2D 拷贝与 `RetainedTempBump` 切片（`runtime_maker.cpp:2895`）后，调用 `run_host_orchestration`（`runtime_maker.cpp:3007`），在 Host 上运行编排函数 `entry_points->entry(orch_l2)`（`runtime_maker.cpp:2481`），利用 `TensorMap` 与基于 `HEAP_VIRTUAL_BASE` 虚拟地址窗口的 `TaskAllocator` 构建静态任务图镜像并记录边关系（`runtime_maker.cpp:2395`），随后在 `commit_host_plan` 中通过 `api->acquire_pooled_gm_heap()`（`DeviceArena`，`runtime_maker.cpp:2261`）与 `sm_layout::HeapRebase` / `sm_layout::rebased_heap_addr`（`runtime_maker.cpp:2287,2321`）重定位到真实 GM 堆。
   - 随后调用 `resume_host_plan`（`runtime_maker.cpp:3032`）-> `commit_host_plan`（`runtime_maker.cpp:2628`），在 `commit_host_plan` 内调用 `create_scheduler_state`（`runtime_maker.cpp:2325`）。
2. **扩展拦截与选择**：`runtime/src/a5/runtime/host_build_graph/host/runtime_maker.cpp:1653-1657` 与 `runtime/src/a5/runtime/percounter/host/extension.cpp:31-43`
   - `create_scheduler_state` 完成全图任务合法性校验与 `SchedulerTaskMetadata` 收集后，调用 `scheduler_extension_select(...)`（`runtime_maker.cpp:1653`）。
   - `percounter/host/extension.cpp:31-43` 中的 `scheduler_extension_select` 转发至 `simpler::percounter::select_percounter_state(...)`。
3. **Calendar 分段与生成**：`runtime/src/a5/runtime/percounter/host/state.h:215-450`、`calendar_phases.h:156-204`、`calendar_plan.h:473-672`、`calendar_image.h:580-750`
   - `select_percounter_state`（`state.h:215`）：
     - 调用 `gather_graph_inputs` 与 `percounter_fold_dependency_tasks` 折叠空控制/内联依赖任务。
     - 调用 `plan_calendar_phases`（`calendar_phases.h:156`）将任务流按同步屏障划分为一个或多个顺序执行阶段（`CalendarPhase`）。
     - 从 `CalendarCache` 查询 `CalendarKey`（包含外层结构哈希、`GRAPH_ARGS`、以及由标量/shape 桶化的 `GRAPH_BUCKET`；`state.h` & `calendar_cache.h`）。
     - **Cache Miss 路径**：调用 `build_static_calendar(phase.tasks, cluster_count, {}, initial.get())`（`calendar_plan.h:473`）在空耗时向量（`{}`）下构建静态日历 `CalendarPlan`（`percounter/host/calendar_plan.h:39`），并向 `runtime->on_pending_execution_complete` 注册 `CalendarTraining::finish` 回调（`state.h:340+` & `calendar_cache.h:254-372`）。
     - **生成设备可执行包**：对选定的 `CalendarPlan`，调用 `plan_calendar_waits`（`calendar_waits.h:233`）与 `build_range_calendar`（`calendar_image.h:580`），产出每个 Worker（AIC / AIV0 / AIV1）的执行序列 `CalendarExecutionRow` / `CalendarExecutionExtra`（含 `CALENDAR_EXEC_*` 标志位）与 `CalendarRange` / `RangeRecord` 偏移表（见 `percounter/runtime/scheduler/calendar_wire.h:85-137`、`percounter/host/calendar_image.h:153,240-256`），编码为连续设备镜像并通过 `runtime->add_pending_metadata` 注册上传。

### 对比：`host_build_graph` 与 `tensormap_and_ringbuffer`

- **`host_build_graph`**：当未链接 `percounter` 扩展、`scheduler_extension_select` 返回 `SchedulerExtensionResult::DECLINED` 时，`create_scheduler_state`（`runtime_maker.cpp:1658-2199`）继续在 Host 上执行静态规划（不生成固定每核静态执行序列 Calendar），依次调用 `scheduler_topological_task_order` -> `scheduler_prioritize_ordinary_segments` -> `scheduler_advance_fixed_mix` -> `scheduler_plan_static_supply` -> `scheduler_elide_proven_mix_floors`（`host_build_graph/host/task_catalog_plan.h:51-684`），生成静态拓扑属性、`SchedulerOrdinaryFaninPool` 反边池、`SchedulerTaskCatalogPlan` 与 `SchedulerTaskControl` / `SchedulerTaskMetadata` 表，交给 AICore `resident_scheduler_impl.h` 在设备上动态认领任务。
- **`tensormap_and_ringbuffer`**：无任何 Host Calendar 或静态全图。编排 SO 在运行期由 AICPU 线程 4 边执行边动态生成 DAG（`aicpu/aicpu_executor.cpp` + `runtime/orchestrator.cpp`），AICPU 调度线程 0..3 动态分发就绪任务。

---

## Q2. 是否依赖离线性能采样或历史执行时间（如 first-run profiling / `CalendarCache` / `CalendarTraining`）？冷启动与稳态有何不同？

**结论**：**是（仅 `percounter` 强依赖历史实测耗时进行在线训练）**。`percounter` 不需要运行前的独立离线 profiling 步骤，但**显式采用 First-Run Online Profiling（`CalendarTraining`）+ 多候选模拟选优 + `CalendarCache` 缓存复用的两阶段机制**。`host_build_graph` 与 `tensormap_and_ringbuffer` 不依赖 `CalendarTraining` 历史耗时优化日程。

### `percounter` 冷启动 vs 稳态机制细节

1. **冷启动（Cold Start / Cache Miss）**：
   - 位置：`percounter/host/state.h` 与 `percounter/host/calendar_plan.h:473-672`。
   - `CalendarCache::lookup(key)` 未命中时，`costs` 传入空 `{}`（`state.h:359,429`）；`percounter/host/calendar_plan.h:32-37,145-147` 中 `row_cost(costs, row)` 返回默认 `CalendarRowCost{occupancy_cycles=1, defer_tail_cycles=0}`，且 `build_static_calendar`（`calendar_plan.h:473-498`）在 `costs.empty()` 时跳过 bottom-level 优先级权重，按稳定 task-ID 顺序与最早空闲 worker 贪心排布生成初始静态 Calendar。
   - **额外开销**：本次设备执行会在每条 `CalendarExecutionRow` 执行期间（`percounter_calendar_execute_range`，`calendar_loop.h:972,1018,1087,1107`）采集 `CalendarTiming`（记录 `start`、`end`、`defer_register`、`defer_completion` 时间戳；见 `calendar_wire.h:59-64`、`calendar_image.h` 与 `calendar_loop.h`），并在任务全部完成后将时间表随 D2H 同步带回 Host。
2. **首轮完成后的重训练（`CalendarTraining::finish`）**：
   - 位置：`percounter/host/calendar_cache.h:254-372`。
   - 首轮运行结束后，`CalendarTraining::finish` 读取设备 `CalendarTiming` 记录并通过 `calendar_sample_cost` 汇总为 `CalendarRowCost` 向量 `costs`（`calendar_cache.h:207,281-291`），首先通过 `evaluate_calendar_events` 评估当前 baseline 日程的实测跨度（makespan），然后以真实耗时为输入构造最多 **3 种候选静态重调度策略**：
     1. `submission`：按原提交顺序 + 真实耗时重新模拟调度；
     2. `wait_aware`：考虑上游等待链的关键路径/wait-aware 优先级重排；
     3. `backfill`：允许短任务向同步空洞（gap）回填（backfill）以压缩气泡。
   - 对各候选执行事件级模拟器 `evaluate_calendar_events`，选出模拟 makespan 最短的优胜方案存入 `cache->plans`（标记为 trained）。
3. **稳态（Steady State / Cache Hit）**：
   - 同构请求（相同 `CalendarKey`）再次调用 `select_percounter_state` 时直接命中 `CalendarCache` 中的最优 `CalendarPlan`，跳过 `CalendarTraining` 重训练并免除首次采样开销（若与已加载/缓存的镜像匹配，Host 仅重打或复用指令镜像）。
   - **实验设计警示**：正因 `percounter` 的首轮冷启动不仅包含调度态初始化、还包含 `CalendarTiming` 采样与训练回调，而稳态走 `CalendarCache` 命中路径，因此在 MK2 基准测试中**必须严格区分冷启动（warmup 前几轮，特别是 Round 0 与 Round 1）与稳态（warmup=5 之后 rounds=20）的统计分布**。

---

## Q3. 静态调度如何把任务（特别是混合 AIC/AIV 任务）映射到物理 AIC 与 AIV 核上？物理核心资源如何组织？

**结论**：Ascend950 (A5) 将硬件按 Cluster（Core Group）组织，**每个 Cluster 包含 1 个 AIC 核与 2 个 AIV 核（`aiv0`, `aiv1`，即 `PLATFORM_CORES_PER_BLOCKDIM = 3`）**。任务通过 `LaneMask`（`active_mask`）与逻辑块数 `logical_block_num` 表达其对资源的物理需求；三种运行时对逻辑任务到物理 AIC/AIV 核的映射截然不同。

### 1. 任务角色与 Worker 编号模型

- 任务角色掩码（`role_mask` / `LaneMask`）：
  - `1U`（`AIC`）：仅占用某 Cluster 的 AIC（Worker index `cluster`）；
  - `2U`（`AIV0`）或 `4U`（`AIV1`）：仅占用 AIV 核之一；
  - `3U`（`AIC + AIV0`）、`5U`（`AIC + AIV1`）、`7U`（`AIC + AIV0 + AIV1`，即 MIX 1:2 形态，由 PyPTO `pl.split_aiv(2)` + `ExpandMixedKernel` 产生，见 `pypto/docs/en/dev/passes/26-expand_mixed_kernel.md`）。

### 2. 三种运行时的核映射机制

- **`percounter`（静态绑定 Cluster 与 Worker）**：
  - 位置：`percounter/host/calendar_plan.h:168-285`（`PlacementChoices`）与 `percounter/aicore/lane_loop.h:492-548`（`percounter_aicore_execute` / `run_percounter_lane`）。
  - 系统共有 `cluster_count * 3` 个线性 Worker 槽位，编号公式（`calendar_plan.h`）：
    - AIC（`lane == 0`）：`worker_index = cluster`；
    - AIV（`lane ∈ {1, 2}`）：`worker_index = cluster_count + 2 * cluster + (lane - 1)`。
  - **独立任务 vs MIX 任务映射**：
    - `PlacementChoices` 为独立 AIC（`1U`）分配任意可用 Cluster 的 `lane=0`；为独立 AIV（`2U`）可在 `2 * cluster_count` 个 AIV 槽位间自由负载均衡。
    - 对于 MIX 任务（如 `7U = AIC+AIV0+AIV1`），Host 调度器在 `build_static_calendar` 中必须同时锁定**同一个物理 Cluster** 下的 `(aic, aiv0, aiv1)` 三个同组 Worker，取三者 `max(free_at)` 作为联合开工基准，保证硬件内 C2V（Cube-to-Vector）物理直连通道处于同一 Core Group 内。
  - **SPMD（`logical_block_num > 1`）任务**：Host 将其展开为跨多个 Cluster 的同步执行项（`plan_spmd_notifications`，见 `percounter/host/calendar_image.h:342-406`），各 Cluster 仅执行属于自己 `subblock_id` 的那一份。

- **`host_build_graph`（物理核常驻分布式自调度）**：
  - 位置：`host_build_graph/host/runtime_maker.cpp:2135-2173` 与 `host_build_graph/aicore/resident_scheduler_impl.h:471-780`。
  - Host 初始化 `SchedulerWorkerContext` 数组（`runtime_maker.cpp:2143`，共 `worker_count` 个，`PLATFORM_CORES_PER_BLOCKDIM = 3`），通过 `type_rank` 与所属 Cluster 绑定。
  - 运行时每个 AIC/AIV 核运行 `run_ready_dispatch_loop`：普通任务可被空闲同类型核（或同 Cluster 的 MIX 协同，经 `scheduler_advance_fixed_mix` 预分配的 Cluster 配额与 `SSBUF` Rendezvous）主动抢占执行；SPMD 或 `requires_sync_start` 任务需满足多核并行槽位配额（`scheduler_resident_worker_demand_checked`，`runtime_maker.cpp:1623`）。

- **`tensormap_and_ringbuffer`（AICPU 中心化核队列派发）**：
  - 位置：`tensormap_and_ringbuffer/runtime/scheduler/scheduler_types.h:320-360,479-481`、`scheduler_dispatch.cpp:78,142-205,284-285` 与 `aicore/aicore_executor.cpp`。
  - AICPU 调度线程通过 `CoreTracker`（`core_trackers_[t]`）维护空闲/挂起位图（`core_states_` / `pending_occupied_`，由 `get_idle_core_offset_states` / `get_dispatchable_cores` / `classify_mix_cluster` 查询），并经 `prepare_subtask_to_core` 通过共享内存 `Handshake.task` + `DATA_MAIN_BASE`（DMB）信号将 `DispatchPayload` 逐一推送给物理 AIC 或 AIV 核执行。

---

## Q4. 任务之间的依赖关系（RAW / WAR / WAW / 控制依赖）是如何降低为硬件同步计数器、信号或通知原语的？

**结论**：三种运行时的“依赖判定”都发生在 `Orchestration` 构图阶段（基于 `TensorMap` 的区间读写追踪：TMR 在 `orchestrator.cpp:492,1179` 执行 `reduce_wait_edges` 传递约简；HBG/Percounter 在 `common/host_build_graph/host/dep_compute.h:98,160` 与 `orchestrator.cpp:641-680` / `graph_submit.cpp:383-399` 执行 `append_explicit_fanins_or_fail` + `compute_task_fanin` + `register_task_outputs`，Percounter 再于 `calendar_waits.h:45,233-256` 执行 `calendar_transitive_waits`），但**“依赖降维（Lowering）为同步原语”的机制完全不同**：`tensormap_and_ringbuffer` 使用 AICPU 维护的递增计数 `fanin_refcount -> fanin_count` 与早派发 `propagate_dispatch_fanin` + AICPU-AICore DMB/COND 寄存器握手；`host_build_graph` 使用驻留在 GM 的原子状态与计数（`SchedulerTaskControl::completion_state`、`completion_counters`、`supply_inputs`）由 AICore 互相等候唤醒；`percounter` 则在 Host 静态降维为 **无锁步外层同步 + 核间直写 `DATA_MAIN_BASE` Peer DMB 与全局 `CntNotify` 计数器指令**。

### 阶段一：共性依赖发现（Host / AICPU Orchestration）

- **`tensormap_and_ringbuffer`（`runtime/src/a5/runtime/tensormap_and_ringbuffer/runtime/orchestrator.cpp`）**：
  - 所有任务参数按 `ArgDirection`（`Input` / `Output` / `InOut` / `OutputExisting`）登记进 `TensorMap`（按 Buffer 地址 + 区域对齐哈希索引）。
  - 写后读（RAW）、读后写（WAR）、写后写（WAW）转化为前置生产者到后继消费者的 `fanin` / `fanout` 有向边，并在构图后执行 `reduce_wait_edges`（`orchestrator.cpp:492,1179`，基于 64-bit `WaitReachEntry` 窗口，见 `runtime_types.h:105`）消除冗余传递边。
- **`host_build_graph` / `percounter`（`runtime/src/common/host_build_graph/host/{dep_compute.h,orchestrator.cpp,graph_submit.cpp}`）**：
  - 在 `dep_compute.h:98,160`、`orchestrator.cpp:641-680` 与 `graph_submit.cpp:383-399` 通过 `append_explicit_fanins_or_fail` + `compute_task_fanin` + `register_task_outputs` 构建 `fanin` 列表（**不调用 `reduce_wait_edges`**），随后分别由 `a5/runtime/host_build_graph/host/dependency_plan.h:68`（`scheduler_plan_dependencies`）与 `percounter/host/calendar_waits.h:45,233-256`（`calendar_transitive_waits` + `plan_calendar_waits`）完成 HBG 依赖规划与 Percounter 传递消边。

### 阶段二：按运行时的底层同步降维（Lowering）

1. **`tensormap_and_ringbuffer`（AICPU 递增软件计数器 + 硬件邮箱寄存器）**：
   - `orchestrator.cpp:547-616` 调用 `wire_fanin_task` 设置 `slot_state.fanin_count = wfanin + 1`、`fanout_head` 与 `fanin_refcount.fetch_add(completed_fanin + 1)`（`runtime_types.h:528`：`fanin_refcount` 为递增计数器，统计已完成前驱数）。
   - 下发/完成路径（`scheduler_dispatch.cpp`、`scheduler_completion.cpp:78,181-183,405,680` 与 `scheduler.h:1064-1097,1211-1219,1292`）：前置任务在 AICore 完成后执行 `OUT_OF_ORDER_STORE_BARRIER()` 并通过 `write_reg(RegId::COND, MAKE_FIN_VALUE(task_id))` 上报 AICPU；AICPU 线程 `complete_slot_task` 调用 `sched_->on_task_complete(slot_state)` -> `release_fanin_and_check_ready` **原子递增**后继任务的 `fanin_refcount.fetch_add(1)`，达到 `new_refcount == slot_state.fanin_count` 时经 `route_ready_once` 入就绪队列（早派发路径同步调用 `sched_->propagate_dispatch_fanin`），再由 `Handshake.task` + `write_reg(DATA_MAIN_BASE)` 唤醒下游 AICore。
2. **`host_build_graph`（GM 常驻原子计数器 + 本地/全局状态位）**：
   - Host 侧 `create_scheduler_state` 将折叠后的 Fanin 边写入 `SchedulerOrdinaryFaninPool`（`dependency_plan.h:37`）、`SchedulerTaskCatalogPlan::supply_inputs`（`task_catalog_plan.h:33`）与 `SchedulerTaskControl`（`scheduler_types.h:443,449` 中的 `completion_state` 位域 `[total | remaining | debt]`，由 `scheduler_completion_remaining` 解码，`:388`）及 `SchedulerTaskCompletionCounter`（`completion_counters`，`scheduler_types.h:215`）。
   - 设备侧 `resident_scheduler_impl.h` 中，完成任务的 AICore 在 `scheduler_complete_lane_execution`（`scheduler_completion.h:159`）内执行内存屏障后原子更新 `completion_state` / `CntNotify` `completion_counters`（或触发内联/跨 Cluster 控制推进 `scheduler_progress_graph_controls`，`scheduler_graph_control.h:22`），下游在 `scheduler_check_predecessor_supply`（`scheduler_issue.h:226`）中检查前驱供应/完成状态即可认领执行，无需经过 AICPU。
3. **`percounter`（静态消除 + Peer DMB 直通 + CntNotify 计数器）**：
   - **同 Worker 序贯免同步**：同一 Worker 日历上前后相邻的任务由顺序控制流隐式保序，**不生成任何计数器或通知**。
   - **传递依赖前缀消除**：`percounter/host/calendar_waits.h:45,233-512` 中的 `calendar_transitive_waits` 与 `plan_calendar_waits` 基于 `CalendarWaitChains` 对同核传递链及已知前置证明（prefix proofs）进行静态消边，极大减少运行时同步点。
   - **跨 Worker 点对点 Peer DMB 通知**：`plan_peer_notifications`（`calendar_image.h:408-530`）与 `docs/zh-cn/design/percounter-peer-dmb.md` 展示，对满足直连条件的跨核依赖，不走全局 Fanin 计数器，而是由上游 AIV（或通过 AIC 任务附带通知槽）在执行完 `OUT_OF_ORDER_STORE_BARRIER()` 后，执行 `INC(1) -> dsb(DSB_DDR) -> copy_ubuf_to_gm_align_v2`（`calendar_loop.h:743,763`）直接向目标物理核心的 `DATA_MAIN_BASE` 寄存器映射地址写递增信号（上游 AICPU 在 `percounter_post_handshake_init` 调用 `percounter_bind_peer_endpoints` 完成物理 DMB 地址绑定，见 `percounter/aicpu/supervisor.h:79,121,163`）；下游核心通过 `percounter_wait_peer_inputs` / `percounter_wait_dmb_count` 轮询本地 `DATA_MAIN_BASE` 计数值即可通行。
   - **多对一 / MIX / SPMD 汇合（`CntNotify` & `SSBUF`）**：对于多扇入或不能用单 Peer DMB 覆盖的跨阶段/SPMD 依赖，降维为 `CALENDAR_EXEC_FANIN` / `CALENDAR_WAIT_FUSED_FANIN`（由 `plan_fused_fanin_credits` 合并扇入），底层依托全局 `CntNotify` 原子计数与同一 Cluster 内 AIC+AIV0+AIV1 的 `SSBUF`（Shared Status Buffer）本地快速握手（`CALENDAR_EXEC_INPUT_OWNER` / `CALENDAR_EXEC_INPUT_FOLLOWER`）。

---

## Q5. 任务执行完后是如何触发下一个任务的？详细说明 AICPU 与 AICore 之间的职责划分。

**结论**：三种运行时的“任务触发链”与 AICPU/AICore 分工呈现出从 **“AICPU 全权驱动（TMR）”** 到 **“AICore 全自治、AICPU 仅负责启动与监控（HBG / Percounter）”** 的根本架构演进。

| 维度 | `tensormap_and_ringbuffer` | `host_build_graph` | `percounter` |
|---|---|---|---|
| **AICPU 职责** | **核心大脑与调度器**：Thread 4 执行编排构图；Threads 0..3 轮询 AICore `COND` 寄存器、更新 TensorMap/Refcount、释放 Heap Ring 内存、写入 `Handshake.task` 派发每一条任务。 | **纯 Bootloader + 监护人（Supervisor）**：初始化共享内存、通知各 AICore 进入常驻循环后，仅循环监控全局结束标志、异常/超时和进度（不参与任何任务间触发与调度）。 | **纯 Bootloader + 端点绑定 + 监护人**：在 `percounter_post_handshake_init`（`supervisor.h:121,163`）调用 `percounter_bind_peer_endpoints`（`supervisor.h:79`）绑定各物理核心 `DATA_MAIN_BASE` 端点并清零 `CntNotify`；之后运行 `percounter_supervise`（`supervisor.h:244-377`）轮询 `sinks` 完成状态、`lane_error` 与进度指纹，完全不介入核间任务切换。 |
| **AICore 职责** | **无状态执行单元**：`aicore_executor.cpp` 循环等待 `DATA_MAIN_BASE` 新任务指针，执行完单个 `execute_task` 后向 `COND` 写回 `FIN` 信号，然后继续死等 AICPU 下次派发。 | **分布式自治调度器**：`resident_scheduler_impl.h:471` `run_ready_dispatch_loop` 常驻核上，完成 `execute_task` 后自己在设备上更新 `completion_state` / `completion_counters`，原地扫描本地/全局就绪队列认领下一任务。 | **硬编码日历状态机**：`percounter_calendar_loop`（`calendar_loop.h:972-1223`）按 Host 预先排好的 `CalendarExecutionRow`（`calendar_wire.h:114; calendar_loop.h:979,1018`）步进执行：等待前置通知 -> `percounter_run_task` -> `OUT_OF_ORDER_STORE_BARRIER()` -> `percounter_calendar_add` / `percounter_send_peer_notifications`（写下游 Peer `DATA_MAIN_BASE` 或全局 `CntNotify`）-> 立即顺滑进入下一条本地 `CalendarExecutionRow`。 |

---

## Q6. 静态调度如何处理实际运行时间偏离静态预估的情况（例如缓存未命中、核间竞争、动态分支导致的执行时间抖动）？

**结论**：`percounter` **不在设备运行时调整核心分配或动态窃取任务（No Work Stealing / No Dynamic Re-placement）**；它依靠 **显式跨核等待指令保持正确性**、依靠 **同核心零间隙推进吸收局部快慢抖动**、以及依靠 **`CalendarTraining` 事后重调度与 `wait_aware`/`backfill` 缓解系统性偏差**。对于无法预知的运行期分支，`percounter` 甚至会在 `scheduler_extension_select` 阶段将其退回 `host_build_graph`。

具体源码机制如下：
1. **正确性兜底（Wait-Before-Run，而非 Speculative）**：
   - `percounter/aicore/calendar_loop.h:972-1223` 中的 `percounter_calendar_execute_range` 在真正调用 `percounter_run_task` 之前，必须经过 `percounter_wait_peer_inputs` / `percounter_wait_dmb_count` / `percounter_calendar_wait_fanin` / `percounter_calendar_enter`。哪怕上游任务因缓存未命中耗时翻倍，下游也绝不会基于“静态预计时刻”盲目开跑，从而杜绝数据竞争。
2. **运行期谓词与不支持静态图模式的处理（Predicate Skip vs Bind Fail）**：
   - 参见 `percounter/host/extension.cpp:29-43`、`percounter/host/state.h:231-280` 与 `percounter/aicore/calendar_loop.h:1089-1098`：在 `percounter` 自身编译产物中，`scheduler_extension_select` 永不返回 `DECLINED`（仅返回 `TAKEN` 或 `FAILED`）；对于单个任务上的 `has_predicate()`，Host 会打标 `CALENDAR_EXEC_PREDICATE`（`calendar_image.h:206`），设备端 `percounter_calendar_execute_range` 在运行期调用 `scheduler_evaluate_task_predicate`，若为 `SchedulerPredicateResult::FAIL` 则置 `skip_kernel = true` 跳过 `percounter_run_task` 但仍发出完成通知以免死锁；而若遇到 `percounter` 不支持展开的 `Graph` 控制流或 `AIV1-only` 任务（`TemplateStatus::UNSUPPORTED` / `TaskPlacement::UNSUPPORTED`），`select_percounter_state` 返回 `StateSelection::FAILED` 导致绑定失败，此时必须显式切回 `host_build_graph`（`HOST_BUILD_GRAPH_EXPERIMENTAL`）由分布式常驻调度器（`resident_scheduler_impl.h`）处理。
3. **局部执行抖动的被动适应与副作用**：
   - 当某核心 A 上的任务比静态预估提前完成时，只要下一个已分配给核心 A 的任务的依赖计数已满足，核心 A 会立即连续执行下一任务（无需等到全局节拍点）；但若核心 A 阻塞在等核心 B 的依赖上，核心 A **无法动态去“窃取”分配给核心 B 或 C 的其他就绪任务**——这正是纯粹静态日历相比 `host_build_graph` 动态抢占在存在严重长尾抖动或跨核负载不均时的根本权衡。
   - **Defer / Async Seal 支持**：针对异步延迟完成的阶段，`calendar_loop.h` 与 `calendar_cache.h` 记录了 `defer_register` / `defer_completion` 两阶段时间点，以防异步尾部被误算为同步阻塞。
4. **系统性预估偏差的闭环修正**：
   - 通过 Q2 所述的首轮 `CalendarTiming` 实测回传 + `CalendarTraining::finish`（对比 `submission` / `wait_aware` / `backfill`），将真实硬件访存/计算延迟反映进后续稳态轮次的日程排布。

---

## Q7. 相比 `host_build_graph` 的核上动态调度，`percounter` 为什么能更低开销或更快？各自代价是什么？

**结论**：`percounter` 消灭了 `host_build_graph` 在设备端每任务派发路径上的 **共享调度数据结构原子争用、全局 Ready 扫描和 AICore 轮询寻址延迟**，将跨核同步压低为一次极轻量的 **AIV -> Peer `DATA_MAIN_BASE` 单向写脉冲**，并以 **同核顺序控制流取代跨任务重调度**；其付出的代价则是 **Host 绑定/编译/首次训练开销更高、设备丧失跨核动态 Work-Stealing 弹性、以及多核心/长图下的静态指令镜像体积膨胀与部分 DFX 特性受限（如目前 `percounter` 不产生通用调度器 `pmu.csv` 等）**。

| 维度 | `host_build_graph` (AICore Resident Scheduler) | `percounter` (Static Calendar + Peer DMB) |
|---|---|---|
| **设备派发热点开销** | 所有 AIC/AIV 核在 `run_ready_dispatch_loop`（`resident_scheduler_impl.h:471`）中并发访问 GM 共享 `task_controls`（`SchedulerTaskControl`）、`completion_counters`（`SchedulerTaskCompletionCounter`）与 `scheduler_find_local_execution`，高并发小任务时存在显著的 GM Cacheline 弹跳、原子操作争用与循环轮询开销。 | **零调度器检索开销**：每核只读取私有顺序数组 `CalendarExecutionRow`（`calendar_wire.h:114; calendar_loop.h:979`）；同核相邻任务 0 同步成本；跨核依赖优先用 `Peer DMB` 直写目标核心寄存器，绕过共享 GM 原子锁竞争。 |
| **MIX (1:2) 协同代价** | 需由核上动态状态机通过 `scheduler_advance_fixed_mix` 与 `SSBUF` 动态对齐空闲 AIC+2AIV 集群，在碎片化任务下可能反复自旋协调。 | Host `PlacementChoices` 在构建日历时已将同一 Cluster 的 `(AIC, AIV0, AIV1)` 静态绑定齐步，`SSBUF` Rendezvous 几乎无试错竞争。 |
| **Host 建图与镜像成本** | Host 只需拓扑排序、MIX 检查与静态内存/表打包（`create_scheduler_state` + `task_catalog_plan.h`），时间复杂度接近线性，无需运行期耗时回归或多方案模拟。 | Host 需执行 `build_static_calendar`、`plan_calendar_waits`、`plan_peer_notifications`、`build_range_calendar`，且首次 miss 时必须开启 `CalendarTiming` 并在完成后跑 3 轮仿真训练（`CalendarTraining::finish`）。 |
| **调度弹性与抗抖动能力** | **强**：任意空闲核可动态承接任意类型就绪任务，天然适应负载失衡或不确定性缓存抖动。 | **弱**：静态指定 Worker 归属，某核拖慢且下游不在本核时，其余核只能在 Wait 处干等，无法偷任务（Work Stealing）。 |
| **可观测性 / DFX 完备度** | 原生支持完整 `trace_cells_offset` / `SchedulerTaskTrace`、Swimlane 导出及 `pmu.csv`（见 `runtime_maker.cpp:554,2161-2162` 及 MK1 `run_mk1.py` 验证结果）。 | 当前 P0/MK1 已证实 `percounter` 路径下 `pmu.csv` 不适用/不可用（实验规范要求标记为 `NOT_RUN`），依赖专用 `CalendarTiming` 诊断模型。 |

---

## Q8. PyPTO 编译器与 Simpler 运行时之间是如何分工的？哪些行为由 PyPTO 决定，哪些由 Simpler 决定？

**结论**：两者之间存在清晰的分界线：**PyPTO 编译器（Python DSL + C++ Pass Pipeline）负责“语义边界划分、任务粒度切分、InCore AIC/AIV 拆分、自动/手动依赖声明、单任务内部片上缓存复用与算子代码生成”**；**Simpler 运行时（Host/AICPU/AICore 调度子系统）负责“GM 临时张量内存分配/复用、实际物理核心分配与负载均衡、运行期跨任务依赖检查与硬件同步原语下发、Host-Device 镜像传输与生命周期回收”**。

### 具体分界对照表（基于 PyPTO Pass 文档与 Simpler 源码）

| 机制/决策项 | PyPTO 编译器侧职责（精确 Pass 文档/API 依据） | Simpler 运行时侧职责（精确模块依据） |
|---|---|---|
| **1. 任务边界与粒度切分** | `10-outline_incore_scopes.md`（`OutlineIncoreScopes`）与 `@pl.jit` / `pl.at(level=...)`：将计算图划分为 Orchestration（外层构图函数）与一个个独立的 InCore / CoreGroup 子任务函数（`.so` / `.o` 核函数），决定了静态可调度的**任务数量与每个任务的算子粒度**（Coarse vs Tiled）。 | 不改变任务内部算子切分，只把每个 Outlined InCore/Group 调用视为一个不可再分的调度原子（或展开由 `WithNativeGraph` 支持的静态子图节点）。 |
| **2. AIC / AIV 混合核拆解** | `26-expand_mixed_kernel.md`（`ExpandMixedKernel`）& `54-materialize_runtime_scopes.md`：负责将 Group/InCore 内混合的 Cube 与 Vector 计算拆分为物理 `AIC`、`AIV0`、`AIV1` 子核函数，插入单任务内部片上 `tpush_to_aiv` / `tpop_from_aic` 管道指令，生成 `active_mask`（如 `7U`）与 `logical_block_num`。 | 验证 `active_mask` 与 `logical_block_num` 合法性（`runtime_maker.cpp:1538-1594`），并决定该 MIX 任务在哪个物理 Cluster（或哪组空闲核）上执行。 |
| **3. 任务间依赖语法与方向** | `46-derive_call_directions.md`（推导 `ArgDirection`: `Input`/`Output`/`InOut`/`OutputExisting`/`NoDep`）与 `47-auto_derive_task_dependencies.md`（为 `pl.manual_scope` / `pl.submit(..., deps=...)` 及自动编排插入或检查静态依赖声明）；并由 `01-lower_graph_for_runtime.md`（`LowerGraphForRuntime`）对接特定 `RuntimeKind` 的 Submit ABI。 | 依据 `ArgDirection` 与动态/静态执行的 `Orchestration` 调用流，在 `TensorMap` 中计算精确的字节/张量级 RAW/WAR/WAW 边：TMR 在 `orchestrator.cpp:492,1179` 执行 `reduce_wait_edges` 并降维为 `fanin_refcount -> fanin_count` 与 `propagate_dispatch_fanin`；HBG/Percounter 通过 `dep_compute.h:98,160`（`compute_task_fanin` / `register_task_outputs`）收集 `fanin`，分别降维为 HBG GM `completion_state` / `completion_counters` 与 Percounter `Peer DMB` + `CntNotify`（配合 `calendar_transitive_waits`）。 |
| **4. 内存规划与复用** | `40-memory_reuse.md`（`MemoryReusePass`）：仅负责**单个 InCore 任务内部**片上存储（UB / L1 / L0A / L0B / L0C）的 MemRef 生命周期复用。跨任务 GM 张量仅通过 `pl.tensor.create`（降维为运行时 Allocator API）表达生命周期起点。 | 完全负责**跨任务 GM 张量**的物理空间分配、地址重定位（Rebase）与内存池复用：TMR 在设备侧使用 `TaskAllocator`（`TaskRing` + `HeapRing`，`ring_buffer.h:121`）及 `FaninPool` / `DepListPool`，Host 侧经 `api->acquire_pooled_gm_heap()`（`DeviceArena`）分配；HBG/Percounter 在 Host 构图使用 `HEAP_VIRTUAL_BASE` 虚拟堆窗口（`runtime_maker.cpp:2395`）+ `sm_layout::HeapRebase` / `sm_layout::rebased_heap_addr`（`runtime_maker.cpp:2287,2321`）重定位至 `api->acquire_pooled_gm_heap()` 返回的 `DeviceArena` GM 堆（`runtime_maker.cpp:2261`），并由 `RetainedTempBump`（`runtime_maker.cpp:2895`）管理 Host 调用参数临时切片。 |
| **5. 物理核映射与跨核协调** | 仅暴露抽象网格坐标（如 `pl.at(block_dim=...)`、`pl.split_aiv(2)`、`pl.aiv_shard`、`pl.cross_core_slot`）。不感知物理集群调度竞态，也不能跨任务指定物理 Core ID。 | 决定物理核心分配：Percounter 的 `PlacementChoices` + `build_static_calendar`；HBG 的 `run_ready_dispatch_loop` 动态认领；TMR 的 AICPU `scheduler_dispatch.cpp` 空闲位图推流。 |

---

## Q9. Simpler 运行时是否支持跨任务（inter-task）的片上数据复用（on-chip reuse across tasks）？支持或不支特的机制是什么？

**结论**：**不支持（No inter-task on-chip reuse across scheduled Simpler tasks）**。在当前 Ascend950 (A5) 上的 `tensormap_and_ringbuffer`、`host_build_graph` 和 `percounter` 中，**一旦任务边界被切开为 Simpler 调度图中的两个独立 Task，它们之间的中间数据无法保留在 UB / L1 / L0C 上实现跨任务直传；所有跨任务的显式数据交换必须经过 GM（Global Memory）中转并配合核外存储屏障与同步原语**。

### 源码与硬件机制证据

1. **硬件与 ABI 隔离机制（`percounter/aicore/calendar_loop.h` & `host_build_graph/aicore/resident_scheduler_impl.h` & `tensormap_and_ringbuffer/aicore/aicore_executor.cpp`）**：
   - 每个任务被编译为独立的设备核函数入口（`kernel_entry` / `kernel_ids`），参数通过统一结构（GM 上的任务参数槽或 `ChipTaskArgs` 中的 **GM 设备地址指针**）传入，核心在执行完 `percounter_run_task` / `execute_task` 后**必须执行 `OUT_OF_ORDER_STORE_BARRIER()`**（等价于将所有片上 MTE3 写出刷入 GM 并完成写序保证），随后才能发布完成计数/Peer 通知。
   - **L2 / UB / L1 不存在跨 Task 寄存器/Buffer 契约**：由于：
     - (a) 在 `host_build_graph` 和 `tensormap_and_ringbuffer` 中，消费者任务极可能被调度到与生产者**完全不同的物理 Cluster / Core** 上执行（片上 UB/L1 是 Core/Cluster 私有的，无法跨 Cluster 物理寻址）；
     - (b) 即使在 `percounter` 上静态排布在同一物理 Worker 上相继执行，Simpler 调度器 ABI 也未向内核暴露“前序任务的 UB/L1 驻留块指针”或禁用片上生命周期销毁，且 `MemoryReusePass`（`pypto/docs/en/dev/passes/40-memory_reuse.md`）的作用域严格局限在单个 InCore 函数体之内；
     - (c) 任务间可能会插入核上调度逻辑自身所需的寄存器/UB 访存（如 `percounter_complete_spmd_and_notify` 借用 UB 发起 `copy_ubuf_to_gm_align_v2` 写 `DATA_MAIN_BASE`，必然改写或假定核退出后 UB 可自由复用）。
2. **唯一合法的“片上数据直传”边界**：
   - **单任务内部（Intra-Task / Fused MIX InCore）**：在未跨任务边界之前（即仍在同一个 `pl.jit` / `CORE_GROUP` 任务体内），PyPTO 的 `ExpandMixedKernel`（`26-expand_mixed_kernel.md`）可以通过 `pl.cross_core_slot` + `tpush_to_aiv` / `tpop_from_aic` 实现 **同一物理 Cluster 内 AIC -> AIV 的片上 L1/C2V FIFO 直传**，并通过 `MemoryReusePass` 实现 UB/L1 原地复用。
   - **跨任务（Inter-Task）**：一旦在 `Orchestration` 层发生多次 `pl.submit` 或拆分为多个 `OutlineIncoreScopes` 子任务，数据交换就绝对必须落地 GM（即经由 HBG/Percounter `tensor_pool` / `DeviceArena` GM 堆或 TMR `TaskAllocator` `HeapRing` 管理的设备指针）。

---

## Q10. 哪些操作会导致任务之间强制落盘（GM spill）？如何在 GDN Block 任务图设计中精确识别这些边界？

**结论**：基于 PyPTO 编译流与 Simpler 运行时源码，**共有 5 类明确操作会强制导致中间张量触发 GM Spill（经过 MTE3 写回 GM + 消费者 MTE2 重新读回 GM）**；在设计 Qwen3.8 GDN Block（`T=1` Decode）Task DAG 时，必须逐边标注内存空间转换（`UB/L0C -> GM` vs `L0C/UB -> C2V/UB`），不得混淆“单 Host Launch 下的多 Task GM 串联”与“真正无 GM Spill 的片上内核融合”。

### 1. 强制触发 GM Spill 的 5 类机制

1. **Orchestration 层的任务切分边界（`Call` / `pl.submit` / `OutlineIncoreScopes`）**：
   - 任何跨越两个独立调度任务传递的张量（通过 `pl.tensor.create` 分配在 `HEAP_VIRTUAL_BASE -> DeviceArena` GM 堆（HBG/Percounter）或 `TaskAllocator` `HeapRing`（TMR）上的中间张量，或任务签名中的 `Output` / `InOut` Tensor）都会在生产者末尾触发 GM `pl.store` + `OUT_OF_ORDER_STORE_BARRIER()`，在消费者开头触发 GM `pl.load`（见 Q9 源码证据）。
   - 这是 **Coarse（粗粒度）与 Tiled（细粒度）调度设计之间最关键的开销来源**：把一个大计算拆成越多独立调度的子任务，跨任务边产生的 GM 读写字节数与屏障次数就越多，除非子任务本身能够切分并发并隐藏 MTE 延迟。
2. **自动 C2V 降级与外部可见写（Direct C2V Promotion Store Retention）**：
   - 参照工作区 `docs/p1_a5_blocker_analysis.md` 与 `26-expand_mixed_kernel.md`：当在单个未拆分的混合 InCore 中先 `pl.matmul(...)` 再立即紧跟 Vector 计算且中间结果存在外部输出写或不支持直接 `tpush_to_aiv` 的形态时，编译器虽自动拆成 AIC+AIV，但仍可能保留一次向 GM 临时区的 `store`（而非纯片上 FIFO 直传），因此 A5 上推荐显式使用 `pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN)` + `pl.aiv_shard` + `pl.cross_core_slot(slot_num=1)` 来确认真正的片上 C2V 管道，并在生成的 `.cce` 代码中实证无多余 GM 往返。
3. **跨物理核类型且未构成 MIX 协同（Standalone AIC -> Standalone AIV Task）**：
   - 若将 Cube 算子（如 `in_proj_qkv`、`out_proj`）单独编译为 `AIC (1U)` 任务，而将后续激活/归一化（`short_conv`、`qk_norm_and_gates`、`gated_rmsnorm`）单独编译为 `AIV (2U/4U)` 任务，二者被 Simpler 独立调度（在 HBG/TMR 下甚至可能在不同 Cluster 上运行），**100% 强制发生 GM Spill**。
4. **跨 Cluster 的全局规约或跨 Head / 跨 Token 收集边界（SPMD / Multi-block Barrier）**：
   - 若前一阶段以 `block_dim = K1` 切分输出局部结果（例如部分头或局部矩阵分块），下一阶段需要汇聚多 Block 结果或按不同维度切分（例如 `in_proj_qkv` 按输出通道切分 10240，而 `qk_norm_and_gates` 按 `16` 个 key head / `48` 个 value head 与 `conv1d` `K=4` 状态布局重组），不同 `logical_block_num` 或不同切分轴之间的重排（Redistribution）要求前序全部 Block `sync`/完成写回 GM 后，后继 Block 才能从 GM 读取。
5. **模型持久状态（Persistent Request State）与最终输出契约写回**：
   - Decode GDN Block 语义要求对 `conv_state [3, 10240]`（FP32）和 `recurrent_state [48, 128, 128]`（FP32）进行**就地状态更新（In-place State Mutation / `InOut`）**，并在多轮 Decode 间保持设备常驻（Steady-State H2D=0 / D2H=0）。虽然它们应在设备 HBM/GM 上驻留（避免 Host 拷贝），但在单轮 Block 执行内，由于 `conv_state` 和 `recurrent_state` 是跨轮持久化契约且容量为 `48 * 128 * 128 * 4 B = 3.0 MiB`（`recurrent_state`）+ `120 KiB`（`conv_state`），超出单个核心 UB 容量，因此每轮的 `conv_state` 更新和 `recurrent_state` 更新**必然发生 GM 读写（Load State -> 片上计算 -> Store Updated State to GM）**，不可错误声称“零 GM 访存”。

### 2. 在 GDN Block Task DAG 中识别 GM Spill 边界的操作准则

在 `experiments/megakernel/mk2_gdn_dag.py` 的 DAG 建模中，每一条数据边（`DependencyEdge`）都必须显式标注：
- `producer_memory` vs `consumer_memory`（区分 `GM`、`C2V_PIPE`、`UB`）；
- `crosses_task_boundary: bool`（只要跨越不同 Simpler Task 节点，即标记 `causes_gm_spill=True` 并计入跨任务 GM Spill 字节数）；
- 与后续 `mk2_gdn_programs.py` 编译产物的静态检查（检查生成的 `.cce` / kernel 签名及 `deps.json`）相互印证：只有当两个阶段真正合入同一个 MIX/InCore 任务体且未借助 GM 临时变量时，才可将中间数据标为片上复用；否则一律如实标记为 GM Spill。
