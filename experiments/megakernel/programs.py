"""PyPTO programs for P0-MK1 `GEMM -> SiLU -> Elementwise Mul` DAG variants.

All variants implement the exact same `[256, 256]` BF16/FP32 pipeline with
`[64, 64]` tile math:
- `standalone`: 3 separate programs (`gemm`, `silu`, `mul`), 3 host launches
- `normal_auto_coarse`: 1 program, AUTO scope, 3 coarse tasks looping over tiles
- `normal_auto_tiled`: 1 program, AUTO scope, 48 tiled tasks via `pl.parallel` + `pl.tensor.slice`
- `manual_coarse`: 1 program, `pl.manual_scope()` + `pl.submit(..., deps=...)`, 3 tasks
- `manual_fine`: 1 program, `pl.manual_scope()` + `pl.submit(..., deps=...)`, 48 tiled tasks
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any, Iterator

import pypto.language as pl
from pypto import ir
from pypto.backend import BackendType
from pypto.pypto_core import passes
from pypto.runtime import ExecutionMode

from experiments.megakernel.spec import K, K_TILE, M, N, TILE_M, TILE_N

VARIANT_NAMES: tuple[str, ...] = (
    "standalone",
    "normal_auto_coarse",
    "normal_auto_tiled",
    "manual_coarse",
    "manual_fine",
)

RUNTIME_NAMES: tuple[str, ...] = (
    "tensormap_and_ringbuffer",
    "percounter",
    "host_build_graph",
)

RUNTIME_KIND_BY_NAME: dict[str, passes.RuntimeKind] = {
    "tensormap_and_ringbuffer": passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER,
    "percounter": passes.RuntimeKind.HOST_BUILD_GRAPH,
    "host_build_graph": passes.RuntimeKind.HOST_BUILD_GRAPH_EXPERIMENTAL,
}


@pl.program
class StandaloneGemmProgram:
    """Standalone Stage 1: Z = A @ B (BF16 x BF16 -> FP32) over 16 [64, 64] tiles."""

    @pl.function(type=pl.FunctionType.InCore)
    def gemm_tile(
        self,
        a: pl.Tensor[[TILE_M, K], pl.BF16],
        b: pl.Tensor[[K, TILE_N], pl.BF16],
        z: pl.Out[pl.Tensor[[TILE_M, TILE_N], pl.FP32]],
    ) -> pl.Tensor[[TILE_M, TILE_N], pl.FP32]:
        acc: pl.Tile[[TILE_M, TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [TILE_M, TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, K, K_TILE):
            a_l1 = pl.load(a, [0, k0], [TILE_M, K_TILE], target_memory=pl.MemorySpace.Mat)
            b_l1 = pl.load(b, [k0, 0], [K_TILE, TILE_N], target_memory=pl.MemorySpace.Mat)
            a_l0 = pl.move(a_l1, target_memory=pl.MemorySpace.Left)
            b_l0 = pl.move(b_l1, target_memory=pl.MemorySpace.Right)
            acc = pl.matmul_acc(acc, a_l0, b_l0, init_cond=(k0 == 0))
        return pl.store(acc, [0, 0], z)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[M, K], pl.BF16],
        b: pl.Tensor[[K, N], pl.BF16],
        z: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        for ti in pl.parallel(M // TILE_M):
            r0: pl.Scalar[pl.INDEX] = ti * TILE_M
            a_row = pl.tensor.slice(a, [TILE_M, K], [r0, 0])
            for tj in pl.parallel(N // TILE_N):
                c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                b_col = pl.tensor.slice(b, [K, TILE_N], [0, c0])
                z_tile = pl.tensor.slice(z, [TILE_M, TILE_N], [r0, c0])
                self.gemm_tile(a_row, b_col, z_tile)
        return z


@pl.program
class StandaloneSiluProgram:
    """Standalone Stage 2: S = SiLU(Z) in FP32 over 16 [64, 64] tiles."""

    @pl.function(type=pl.FunctionType.InCore)
    def silu_tile(
        self,
        z: pl.Tensor[[TILE_M, TILE_N], pl.FP32],
        s: pl.Out[pl.Tensor[[TILE_M, TILE_N], pl.FP32]],
    ) -> pl.Tensor[[TILE_M, TILE_N], pl.FP32]:
        tz = pl.load(z, [0, 0], [TILE_M, TILE_N])
        sigmoid = pl.recip(pl.add(pl.exp(pl.neg(tz)), 1.0), high_precision=True)
        ts = pl.mul(tz, sigmoid)
        return pl.store(ts, [0, 0], s)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        z: pl.Tensor[[M, N], pl.FP32],
        s: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        for ti in pl.parallel(M // TILE_M):
            r0: pl.Scalar[pl.INDEX] = ti * TILE_M
            for tj in pl.parallel(N // TILE_N):
                c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                z_tile = pl.tensor.slice(z, [TILE_M, TILE_N], [r0, c0])
                s_tile = pl.tensor.slice(s, [TILE_M, TILE_N], [r0, c0])
                self.silu_tile(z_tile, s_tile)
        return s


@pl.program
class StandaloneMulProgram:
    """Standalone Stage 3: D = cast_bf16(S * cast_fp32(C)) over 16 [64, 64] tiles."""

    @pl.function(type=pl.FunctionType.InCore)
    def mul_tile(
        self,
        s: pl.Tensor[[TILE_M, TILE_N], pl.FP32],
        c: pl.Tensor[[TILE_M, TILE_N], pl.BF16],
        d: pl.Out[pl.Tensor[[TILE_M, TILE_N], pl.BF16]],
    ) -> pl.Tensor[[TILE_M, TILE_N], pl.BF16]:
        ts = pl.load(s, [0, 0], [TILE_M, TILE_N])
        tc = pl.cast(pl.load(c, [0, 0], [TILE_M, TILE_N]), pl.FP32)
        td_fp32 = pl.mul(ts, tc)
        td_bf16 = pl.cast(td_fp32, pl.BF16, mode="rint")
        return pl.store(td_bf16, [0, 0], d)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        s: pl.Tensor[[M, N], pl.FP32],
        c: pl.Tensor[[M, N], pl.BF16],
        d: pl.Out[pl.Tensor[[M, N], pl.BF16]],
    ) -> pl.Tensor[[M, N], pl.BF16]:
        for ti in pl.parallel(M // TILE_M):
            r0: pl.Scalar[pl.INDEX] = ti * TILE_M
            for tj in pl.parallel(N // TILE_N):
                c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                s_tile = pl.tensor.slice(s, [TILE_M, TILE_N], [r0, c0])
                c_tile = pl.tensor.slice(c, [TILE_M, TILE_N], [r0, c0])
                d_tile = pl.tensor.slice(d, [TILE_M, TILE_N], [r0, c0])
                self.mul_tile(s_tile, c_tile, d_tile)
        return d


@pl.program
class NormalAutoCoarseProgram:
    """AUTO scope, 3 coarse tasks looping internally over [64, 64] tiles."""

    @pl.function(type=pl.FunctionType.InCore)
    def gemm_coarse(
        self,
        a: pl.Tensor[[M, K], pl.BF16],
        b: pl.Tensor[[K, N], pl.BF16],
        z: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        for ti in pl.range(M // TILE_M):
            r0: pl.Scalar[pl.INDEX] = ti * TILE_M
            for tj in pl.range(N // TILE_N):
                c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                acc: pl.Tile[[TILE_M, TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
                    [TILE_M, TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
                )
                for k0 in pl.range(0, K, K_TILE):
                    a_l1 = pl.load(a, [r0, k0], [TILE_M, K_TILE], target_memory=pl.MemorySpace.Mat)
                    b_l1 = pl.load(b, [k0, c0], [K_TILE, TILE_N], target_memory=pl.MemorySpace.Mat)
                    a_l0 = pl.move(a_l1, target_memory=pl.MemorySpace.Left)
                    b_l0 = pl.move(b_l1, target_memory=pl.MemorySpace.Right)
                    acc = pl.matmul_acc(acc, a_l0, b_l0, init_cond=(k0 == 0))
                z = pl.store(acc, [r0, c0], z)
        return z

    @pl.function(type=pl.FunctionType.InCore)
    def silu_coarse(
        self,
        z: pl.Tensor[[M, N], pl.FP32],
        s: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        for ti in pl.range(M // TILE_M):
            r0: pl.Scalar[pl.INDEX] = ti * TILE_M
            for tj in pl.range(N // TILE_N):
                c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                tz = pl.load(z, [r0, c0], [TILE_M, TILE_N])
                sigmoid = pl.recip(pl.add(pl.exp(pl.neg(tz)), 1.0), high_precision=True)
                ts = pl.mul(tz, sigmoid)
                s = pl.store(ts, [r0, c0], s)
        return s

    @pl.function(type=pl.FunctionType.InCore)
    def mul_coarse(
        self,
        s: pl.Tensor[[M, N], pl.FP32],
        c: pl.Tensor[[M, N], pl.BF16],
        d: pl.Out[pl.Tensor[[M, N], pl.BF16]],
    ) -> pl.Tensor[[M, N], pl.BF16]:
        for ti in pl.range(M // TILE_M):
            r0: pl.Scalar[pl.INDEX] = ti * TILE_M
            for tj in pl.range(N // TILE_N):
                c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                ts = pl.load(s, [r0, c0], [TILE_M, TILE_N])
                tc = pl.cast(pl.load(c, [r0, c0], [TILE_M, TILE_N]), pl.FP32)
                td_fp32 = pl.mul(ts, tc)
                td_bf16 = pl.cast(td_fp32, pl.BF16, mode="rint")
                d = pl.store(td_bf16, [r0, c0], d)
        return d

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[M, K], pl.BF16],
        b: pl.Tensor[[K, N], pl.BF16],
        c: pl.Tensor[[M, N], pl.BF16],
        z: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        s: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        d: pl.Out[pl.Tensor[[M, N], pl.BF16]],
    ) -> pl.Tensor[[M, N], pl.BF16]:
        z_out = self.gemm_coarse(a, b, z)
        s_out = self.silu_coarse(z_out, s)
        d = self.mul_coarse(s_out, c, d)
        return d


@pl.program
class NormalAutoTiledProgram:
    """AUTO scope, 48 tiled tasks via `pl.parallel` + `pl.tensor.slice` L2 views."""

    @pl.function(type=pl.FunctionType.InCore)
    def gemm_tile(
        self,
        a: pl.Tensor[[TILE_M, K], pl.BF16],
        b: pl.Tensor[[K, TILE_N], pl.BF16],
        z: pl.Out[pl.Tensor[[TILE_M, TILE_N], pl.FP32]],
    ) -> pl.Tensor[[TILE_M, TILE_N], pl.FP32]:
        acc: pl.Tile[[TILE_M, TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [TILE_M, TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, K, K_TILE):
            a_l1 = pl.load(a, [0, k0], [TILE_M, K_TILE], target_memory=pl.MemorySpace.Mat)
            b_l1 = pl.load(b, [k0, 0], [K_TILE, TILE_N], target_memory=pl.MemorySpace.Mat)
            a_l0 = pl.move(a_l1, target_memory=pl.MemorySpace.Left)
            b_l0 = pl.move(b_l1, target_memory=pl.MemorySpace.Right)
            acc = pl.matmul_acc(acc, a_l0, b_l0, init_cond=(k0 == 0))
        return pl.store(acc, [0, 0], z)

    @pl.function(type=pl.FunctionType.InCore)
    def silu_tile(
        self,
        z: pl.Tensor[[TILE_M, TILE_N], pl.FP32],
        s: pl.Out[pl.Tensor[[TILE_M, TILE_N], pl.FP32]],
    ) -> pl.Tensor[[TILE_M, TILE_N], pl.FP32]:
        tz = pl.load(z, [0, 0], [TILE_M, TILE_N])
        sigmoid = pl.recip(pl.add(pl.exp(pl.neg(tz)), 1.0), high_precision=True)
        ts = pl.mul(tz, sigmoid)
        return pl.store(ts, [0, 0], s)

    @pl.function(type=pl.FunctionType.InCore)
    def mul_tile(
        self,
        s: pl.Tensor[[TILE_M, TILE_N], pl.FP32],
        c: pl.Tensor[[TILE_M, TILE_N], pl.BF16],
        d: pl.Out[pl.Tensor[[TILE_M, TILE_N], pl.BF16]],
    ) -> pl.Tensor[[TILE_M, TILE_N], pl.BF16]:
        ts = pl.load(s, [0, 0], [TILE_M, TILE_N])
        tc = pl.cast(pl.load(c, [0, 0], [TILE_M, TILE_N]), pl.FP32)
        td_fp32 = pl.mul(ts, tc)
        td_bf16 = pl.cast(td_fp32, pl.BF16, mode="rint")
        return pl.store(td_bf16, [0, 0], d)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[M, K], pl.BF16],
        b: pl.Tensor[[K, N], pl.BF16],
        c: pl.Tensor[[M, N], pl.BF16],
        z: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        s: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        d: pl.Out[pl.Tensor[[M, N], pl.BF16]],
    ) -> pl.Tensor[[M, N], pl.BF16]:
        for ti in pl.parallel(M // TILE_M):
            r0: pl.Scalar[pl.INDEX] = ti * TILE_M
            a_row = pl.tensor.slice(a, [TILE_M, K], [r0, 0])
            for tj in pl.parallel(N // TILE_N):
                c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                b_col = pl.tensor.slice(b, [K, TILE_N], [0, c0])
                c_tile = pl.tensor.slice(c, [TILE_M, TILE_N], [r0, c0])
                z_tile = pl.tensor.slice(z, [TILE_M, TILE_N], [r0, c0])
                s_tile = pl.tensor.slice(s, [TILE_M, TILE_N], [r0, c0])
                d_tile = pl.tensor.slice(d, [TILE_M, TILE_N], [r0, c0])
                z_out = self.gemm_tile(a_row, b_col, z_tile)
                s_out = self.silu_tile(z_out, s_tile)
                self.mul_tile(s_out, c_tile, d_tile)
        return d


@pl.program
class ManualCoarseProgram:
    """`pl.manual_scope()` + `pl.submit(..., deps=[...])`, 3 coarse tasks."""

    @pl.function(type=pl.FunctionType.InCore)
    def gemm_coarse(
        self,
        a: pl.Tensor[[M, K], pl.BF16],
        b: pl.Tensor[[K, N], pl.BF16],
        z: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        for ti in pl.range(M // TILE_M):
            r0: pl.Scalar[pl.INDEX] = ti * TILE_M
            for tj in pl.range(N // TILE_N):
                c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                acc: pl.Tile[[TILE_M, TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
                    [TILE_M, TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
                )
                for k0 in pl.range(0, K, K_TILE):
                    a_l1 = pl.load(a, [r0, k0], [TILE_M, K_TILE], target_memory=pl.MemorySpace.Mat)
                    b_l1 = pl.load(b, [k0, c0], [K_TILE, TILE_N], target_memory=pl.MemorySpace.Mat)
                    a_l0 = pl.move(a_l1, target_memory=pl.MemorySpace.Left)
                    b_l0 = pl.move(b_l1, target_memory=pl.MemorySpace.Right)
                    acc = pl.matmul_acc(acc, a_l0, b_l0, init_cond=(k0 == 0))
                z = pl.store(acc, [r0, c0], z)
        return z

    @pl.function(type=pl.FunctionType.InCore)
    def silu_coarse(
        self,
        z: pl.Tensor[[M, N], pl.FP32],
        s: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        for ti in pl.range(M // TILE_M):
            r0: pl.Scalar[pl.INDEX] = ti * TILE_M
            for tj in pl.range(N // TILE_N):
                c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                tz = pl.load(z, [r0, c0], [TILE_M, TILE_N])
                sigmoid = pl.recip(pl.add(pl.exp(pl.neg(tz)), 1.0), high_precision=True)
                ts = pl.mul(tz, sigmoid)
                s = pl.store(ts, [r0, c0], s)
        return s

    @pl.function(type=pl.FunctionType.InCore)
    def mul_coarse(
        self,
        s: pl.Tensor[[M, N], pl.FP32],
        c: pl.Tensor[[M, N], pl.BF16],
        d: pl.Out[pl.Tensor[[M, N], pl.BF16]],
    ) -> pl.Tensor[[M, N], pl.BF16]:
        for ti in pl.range(M // TILE_M):
            r0: pl.Scalar[pl.INDEX] = ti * TILE_M
            for tj in pl.range(N // TILE_N):
                c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                ts = pl.load(s, [r0, c0], [TILE_M, TILE_N])
                tc = pl.cast(pl.load(c, [r0, c0], [TILE_M, TILE_N]), pl.FP32)
                td_fp32 = pl.mul(ts, tc)
                td_bf16 = pl.cast(td_fp32, pl.BF16, mode="rint")
                d = pl.store(td_bf16, [r0, c0], d)
        return d

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[M, K], pl.BF16],
        b: pl.Tensor[[K, N], pl.BF16],
        c: pl.Tensor[[M, N], pl.BF16],
        z: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        s: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        d: pl.Out[pl.Tensor[[M, N], pl.BF16]],
    ) -> pl.Tensor[[M, N], pl.BF16]:
        with pl.manual_scope():
            z_out, g_tid = pl.submit(self.gemm_coarse, a, b, z)
            s_out, s_tid = pl.submit(self.silu_coarse, z_out, s, deps=[g_tid])
            d, _m_tid = pl.submit(self.mul_coarse, s_out, c, d, deps=[s_tid])
        return d


@pl.program
class ManualFineProgram:
    """`pl.manual_scope()` + `pl.submit(..., deps=[...])`, 48 tiled tasks."""

    @pl.function(type=pl.FunctionType.InCore)
    def gemm_tile(
        self,
        a: pl.Tensor[[TILE_M, K], pl.BF16],
        b: pl.Tensor[[K, TILE_N], pl.BF16],
        z: pl.Out[pl.Tensor[[TILE_M, TILE_N], pl.FP32]],
    ) -> pl.Tensor[[TILE_M, TILE_N], pl.FP32]:
        acc: pl.Tile[[TILE_M, TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [TILE_M, TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, K, K_TILE):
            a_l1 = pl.load(a, [0, k0], [TILE_M, K_TILE], target_memory=pl.MemorySpace.Mat)
            b_l1 = pl.load(b, [k0, 0], [K_TILE, TILE_N], target_memory=pl.MemorySpace.Mat)
            a_l0 = pl.move(a_l1, target_memory=pl.MemorySpace.Left)
            b_l0 = pl.move(b_l1, target_memory=pl.MemorySpace.Right)
            acc = pl.matmul_acc(acc, a_l0, b_l0, init_cond=(k0 == 0))
        return pl.store(acc, [0, 0], z)

    @pl.function(type=pl.FunctionType.InCore)
    def silu_tile(
        self,
        z: pl.Tensor[[TILE_M, TILE_N], pl.FP32],
        s: pl.Out[pl.Tensor[[TILE_M, TILE_N], pl.FP32]],
    ) -> pl.Tensor[[TILE_M, TILE_N], pl.FP32]:
        tz = pl.load(z, [0, 0], [TILE_M, TILE_N])
        sigmoid = pl.recip(pl.add(pl.exp(pl.neg(tz)), 1.0), high_precision=True)
        ts = pl.mul(tz, sigmoid)
        return pl.store(ts, [0, 0], s)

    @pl.function(type=pl.FunctionType.InCore)
    def mul_tile(
        self,
        s: pl.Tensor[[TILE_M, TILE_N], pl.FP32],
        c: pl.Tensor[[TILE_M, TILE_N], pl.BF16],
        d: pl.Out[pl.Tensor[[TILE_M, TILE_N], pl.BF16]],
    ) -> pl.Tensor[[TILE_M, TILE_N], pl.BF16]:
        ts = pl.load(s, [0, 0], [TILE_M, TILE_N])
        tc = pl.cast(pl.load(c, [0, 0], [TILE_M, TILE_N]), pl.FP32)
        td_fp32 = pl.mul(ts, tc)
        td_bf16 = pl.cast(td_fp32, pl.BF16, mode="rint")
        return pl.store(td_bf16, [0, 0], d)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[M, K], pl.BF16],
        b: pl.Tensor[[K, N], pl.BF16],
        c: pl.Tensor[[M, N], pl.BF16],
        z: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        s: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        d: pl.Out[pl.Tensor[[M, N], pl.BF16]],
    ) -> pl.Tensor[[M, N], pl.BF16]:
        with pl.manual_scope():
            for ti in pl.parallel(M // TILE_M):
                r0: pl.Scalar[pl.INDEX] = ti * TILE_M
                a_row = pl.tensor.slice(a, [TILE_M, K], [r0, 0])
                for tj in pl.parallel(N // TILE_N):
                    c0: pl.Scalar[pl.INDEX] = tj * TILE_N
                    b_col = pl.tensor.slice(b, [K, TILE_N], [0, c0])
                    c_tile = pl.tensor.slice(c, [TILE_M, TILE_N], [r0, c0])
                    z_tile = pl.tensor.slice(z, [TILE_M, TILE_N], [r0, c0])
                    s_tile = pl.tensor.slice(s, [TILE_M, TILE_N], [r0, c0])
                    d_tile = pl.tensor.slice(d, [TILE_M, TILE_N], [r0, c0])
                    z_out, g_tid = pl.submit(self.gemm_tile, a_row, b_col, z_tile)
                    s_out, s_tid = pl.submit(self.silu_tile, z_out, s_tile, deps=[g_tid])
                    _d_out, _m_tid = pl.submit(self.mul_tile, s_out, c_tile, d_tile, deps=[s_tid])
        return d


@dataclass(frozen=True)
class CompiledVariant:
    """Compiled PyPTO program bundle for one P0-MK1 variant and runtime."""

    variant: str
    runtime_name: str
    runtime_kind: passes.RuntimeKind
    programs: dict[str, Any]
    compile_dirs: dict[str, Path]
    compile_time_ms: float
    task_count: int
    launch_count: int
    skip_ptoas: bool


def resolve_runtime_kind(runtime_name: str) -> passes.RuntimeKind:
    """Resolve Simpler A5 runtime implementation name to PyPTO `RuntimeKind`."""
    if runtime_name not in RUNTIME_KIND_BY_NAME:
        raise ValueError(
            f"Unsupported runtime_name {runtime_name!r}; expected one of {RUNTIME_NAMES}"
        )
    return RUNTIME_KIND_BY_NAME[runtime_name]


@contextmanager
def _normalized_ptoas_env() -> Iterator[None]:
    """Normalize `PTOAS_ROOT` when caller points to venv root (`<venv>/bin/ptoas`)."""
    prev = os.environ.get("PTOAS_ROOT")
    changed = False
    if prev:
        prev_path = Path(prev)
        if not (prev_path / "ptoas").is_file() and (prev_path / "bin" / "ptoas").is_file():
            os.environ["PTOAS_ROOT"] = str(prev_path / "bin")
            changed = True
    try:
        yield
    finally:
        if changed and prev is not None:
            os.environ["PTOAS_ROOT"] = prev


def _variant_program_specs(variant: str) -> tuple[dict[str, Any], int, int]:
    num_tiles = (M // TILE_M) * (N // TILE_N)
    if variant == "standalone":
        return (
            {
                "gemm": StandaloneGemmProgram,
                "silu": StandaloneSiluProgram,
                "mul": StandaloneMulProgram,
            },
            num_tiles * 3,
            3,
        )
    if variant == "normal_auto_coarse":
        return ({"main": NormalAutoCoarseProgram}, 3, 1)
    if variant == "normal_auto_tiled":
        return ({"main": NormalAutoTiledProgram}, num_tiles * 3, 1)
    if variant == "manual_coarse":
        return ({"main": ManualCoarseProgram}, 3, 1)
    if variant == "manual_fine":
        return ({"main": ManualFineProgram}, num_tiles * 3, 1)
    raise ValueError(f"Unsupported variant {variant!r}; expected one of {VARIANT_NAMES}")


def compile_variant(
    variant: str,
    *,
    runtime_name: str = "tensormap_and_ringbuffer",
    output_dir: str | Path | None = None,
    skip_ptoas: bool = False,
    profiling: bool = False,
) -> CompiledVariant:
    """Compile a P0-MK1 variant cleanly for Ascend950 onboard target (pure CPU codegen)."""
    runtime_kind = resolve_runtime_kind(runtime_name)
    prog_map, task_count, launch_count = _variant_program_specs(variant)

    base_out = Path(output_dir) if output_dir is not None else None
    compiled_programs: dict[str, Any] = {}
    compile_dirs: dict[str, Path] = {}

    t0 = time.perf_counter()
    with _normalized_ptoas_env():
        for key, prog_cls in prog_map.items():
            sub_out = (base_out / f"{variant}_{runtime_name}_{key}") if base_out is not None else None
            compiled = ir.compile(
                prog_cls,
                output_dir=str(sub_out) if sub_out is not None else None,
                backend_type=BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                runtime=runtime_kind,
                skip_ptoas=skip_ptoas,
                profiling=profiling,
                dump_passes=False,
            )
            compiled_programs[key] = compiled
            compile_dirs[key] = Path(str(compiled))
    compile_time_ms = (time.perf_counter() - t0) * 1000.0

    return CompiledVariant(
        variant=variant,
        runtime_name=runtime_name,
        runtime_kind=runtime_kind,
        programs=compiled_programs,
        compile_dirs=compile_dirs,
        compile_time_ms=compile_time_ms,
        task_count=task_count,
        launch_count=launch_count,
        skip_ptoas=skip_ptoas,
    )


__all__ = [
    "CompiledVariant",
    "ManualCoarseProgram",
    "ManualFineProgram",
    "NormalAutoCoarseProgram",
    "NormalAutoTiledProgram",
    "RUNTIME_KIND_BY_NAME",
    "RUNTIME_NAMES",
    "StandaloneGemmProgram",
    "StandaloneMulProgram",
    "StandaloneSiluProgram",
    "VARIANT_NAMES",
    "compile_variant",
    "resolve_runtime_kind",
]
