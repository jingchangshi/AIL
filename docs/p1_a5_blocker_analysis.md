# P1 Qwen3.8 GDN Ascend950 (A5) 编译阻塞源码分析

> 本文基于固定上游版本 `pypto@79e2fb55`、`simpler@dcb6a367`、`pypto-lib@c8a48d12` 与真实编译器错误日志（`$AIL_EVIDENCE_DIR/gdn/a5_compile_gaps.json`）逐行核查编写，仅覆盖源码机制与 P1 工程化绕行/修复路径。**未运行实机验证的内核绝不宣称 A5 计算通过。**

---

## 1. 阻塞总览（来自 `P0-GDN` 实测与 `pypto-lib@c8a48d12`）

在 P0 阶段，`chunk_h`（`FP16_io_FP32_state`）与 `short_conv`（`BF16_io_FP32_weight`）已通过 Ascend950 PR 真机验证；但 `pypto-lib/models/qwen3_8_27b/` 中其余 4 类核心路径在 `-p a5` 下存在明确编译阻塞或源码缺失：

| 阻塞项 | 触发源码位置 | 编译器/框架报错位置 | 错误类型 |
|---|---|---|---|
| `gdn_layer(T=512)` | `pypto-lib/models/qwen3_8_27b/chunk_o_pipe.py:116-163`（`pl.store` 在 `:130`） | `pypto/src/ir/transforms/expand_mixed_kernel_pass.cpp:1746` | `ValueError`（Pass 约束失败） |
| `out_proj(BF16, T=512)` | `pypto-lib/models/qwen3_8_27b/out_proj.py:66-68` | `pypto/src/ir/transforms/utils/cross_core_pipe.cpp:480` | `ValueError`（A2/A3 专有参数） |
| `in_proj_qkv(W8A8, T=512)` | `pypto-lib/models/qwen3_8_27b/a8w8_linear.py:104` | `pypto/src/ir/transforms/utils/cross_core_pipe.cpp:480` | `ValueError`（A2/A3 专有参数） |
| `decode_gdn_kernels(T=1)` | `pypto-lib/models/qwen3_8_27b/`（无 `*decode*.py`） | — | `MissingKernelImplementation` |

---

## 2. 逐项根因分析与 P1 BF16 主线方案

### 2.1 `gdn_layer(T=512)`：`chunk_o_pipe.py` 混合核自动 C2V 提升与显式 FFTS 事件冲突

- **源码定位**：
  - `pypto-lib/models/qwen3_8_27b/chunk_o_pipe.py:116-153`：在单个 `for c0 in pl.spmd(nchunk)` 混合核内，作者同时使用了：
    1. Cube 侧 `pl.matmul(...)` -> `pl.store(qs, ...)` / `pl.store(qk, ...)` 写入 GM mailbox（`qs_mb`、`qk_mb`、`intra_mb`、`gated_mb`）；
    2. 显式跨核同步原语 `pl.system.set_ffts(ffts)`、`pl.system.sync_set(..., ffts_mode=2, core_type=pl.KernelType.AIC)` 与 `pl.system.sync_wait(..., core_type=pl.KernelType.AIV)`。
  - `pypto/src/ir/transforms/expand_mixed_kernel_pass.cpp:1746`：
    ```cpp
    CHECK_SPAN(!authored_sync, phase.stores.front().stmt->span_)
        << "Direct C2V promotion cannot mix an automatic write phase with authored cross-core events; "
           "use explicit tile moves or explicit AIC/AIV kernels";
    ```
    当 `ExpandMixedKernelPass` 尝试将 `pl.matmul` + `pl.store` 到中间 tensor 的写阶段自动提升为 Direct C2V（Cube-to-Vector）管道时，检测到同一作用域内存在作者手写的 `sync_set`/`sync_wait`（`authored_sync == true`），Pass 为防止自动 FIFO 与手工 FFTS 事件交织引发死锁而显式拒绝编译。
- **P1 解决路径**：
  1. **首选（推荐，零底层魔改）**：在 AIL P1 中将 `chunk_o` 拆分为显式 AIC/AIV 子任务或直接复用 `chunk_o` 无手工 FFTS 的标准 `pl.matmul` + `pl.cross_core_slot(slot_num=...)` / 显式 tile move 写法，由 `TMR` 任务调度器承担跨阶段同步（A5 原生支持）；
  2. **备选**：完全以显式 AIC/AIV 独立内核（`@pl.jit` / `@pl.kernel` 分离）替代 `chunk_o_pipe.py` 中的 `split_aiv` + 手工 `sync_set/sync_wait` 混合写法。

### 2.2 `out_proj(BF16, T=512)`（以及 W8A8 `in_proj_qkv`）：`local_slot_num` 仅支持 A2/A3

- **源码定位**：
  - `pypto-lib/models/qwen3_8_27b/out_proj.py:66-68`：
    ```python
    for blk in pl.spmd(mg * ng, name_hint=name,
                       optimizations=[pl.cross_core_slot(slot_num=ring_slots,
                                                         local_slot_num=1)]):
    ```
  - `pypto/src/ir/transforms/utils/cross_core_pipe.cpp:480-486`：
    ```cpp
    CHECK_SPAN(PassContext::Current()
                   ->GetBackend()
                   ->RequireExtension<backend::AscendCrossCoreSpec>()
                   .supports_local_pipe_depth,
               span)
        << "pl.cross_core_slot(local_slot_num=...) is only supported on A2/A3; "
           "omit local_slot_num on A5";
    ```
- **根因**：A2/A3 时代因 Vector 片上 buffer 无法容纳 2 个 FP32 累加器 slot（`pypto#2903`），脚本层通过 `local_slot_num=1` 把片上预留与 GM `slot_num=2` 解耦；A5 硬件规格（`AscendCrossCoreSpec.supports_local_pipe_depth == false`）不支持与传输深度不一致的 `local_slot_num`，且 `P0` 验证中 `R2`、`R3` 和 `P0-MK1` 均已验证 A5 上省略 `local_slot_num`（仅传 `pl.cross_core_slot(slot_num=1)` 或 `slot_num=ring_slots`）即可正常编过并上卡。
- **P1 解决路径（BF16 主线）**：
  - P1 以 **BF16 为唯一必需精度主线**（`W8A8` 的 `a8w8_linear.py` 不阻塞 P1），在 AIL 自有 P1 算子/包装层中对 A5 省略 `local_slot_num`（使用 `pl.cross_core_slot(slot_num=...)`，若片上需要降低双槽并发压力则在 kernel 内部调节 `m_tile`/`n_tile` 或单累加器循环），同时通过 `ail/models/qwen3_8_gdn/` 独立 PyTorch Golden 回归校验数值精度。

### 2.3 `decode_gdn_kernels(T=1)`：上游缺少 A5 单步 Decode 内核实现

- **源码定位**：`pypto-lib/models/qwen3_8_27b/` 目录下当前仅包含 Prefill / Chunked 内核（`chunk_cumsum.py`、`scaled_dot_kkt.py`、`solve_tril.py`、`wy_fast.py`、`chunk_h.py`、`chunk_o_pipe.py`、`short_conv.py`、`gdn_layer.py` 等）与 CPU 参考实现（`reference.py::recurrent_delta_rule`、`recurrent_short_conv`），尚未提供面向 A5 的 `T=1` 单步 Decode PyPTO 内核文件。
- **P1 解决路径**：
  - 在 P1 CPU 侧先行冻结 `ail/models/qwen3_8_gdn/` 的 `GdnRequestState` 单请求状态契约与 `gdn_block_decode_step`（已验证与 `gdn_block_prefill` 在 FP64 `< 1e-10`、BF16 容差内等价）；
  - 后续在得到 P1 实施授权并上卡时，基于 `tensormap_and_ringbuffer`（`TMR`）实现 A5 `T=1` `short_conv_decode`（复用已有 `short_conv_state` 状态布局 `[K-1, qkv_width]`）与 `gdn_decode_step`（读取/原地更新常驻 `BufferHandle` 状态 `[H, D, D]`），并与 `ail.models.qwen3_8_gdn.golden` 在真机上逐张量对拍。
