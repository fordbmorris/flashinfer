"""Single-launch SM12x Q8_0 A16 Tensor-Core GEMV for up to 32 BF16 rows.

Reads packed ``BlockQuantLinearWeight`` ``q8_0`` storage in place without extra
weight copies: ``values`` with logical layout ``[N/B, K/32, B, 32]`` (signed
INT8 bytes, ``B = 128`` if ``N % 128 == 0`` else ``8``) and ``metadata`` with
layout ``[K/32, N, 2]`` (FP16 block scales).

Weight blocks stream through global memory with ``L1::no_allocate`` and an
L2 ``evict_first`` cache policy so streaming reads do not evict activations or
shared scale lines. Each signed INT8 byte converts losslessly to BF16 in
registers via exact BF16 bias subtraction, contracts against up to 4x8 = 32
BF16 activation rows via ``bf16_mma_m16n8k16_f32`` per 32-element block, and
applies the FP16 block scale in FP32 to the block accumulator.

When ``split_k > 1``, each CTA writes FP32 partials to caller workspace scratch
with write-back stores and the last arriving CTA per 16-row N-tile completes
the reduction and output write inside the same kernel launch.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.utils.device import (
    cuda_device_context,
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    zero_u32_async,
)
from b12x._lib.utils.pointers import make_ptr

from ._device_scope import (
    cuda_device_scope,
    validate_cuda_ordinal,
    validate_operand_devices,
)

Q8_0_TC_GEMV_MAX_ROWS = 32
_LANES = 32


def q8_0_tc_gemv_partials_bytes(
    num_tokens: int, out_features: int, split_k: int
) -> int:
    if int(split_k) <= 1:
        return 0
    n_blocks = (int(out_features) + 15) // 16
    m_tiles = (int(num_tokens) + 7) // 8
    return align_up(
        n_blocks * int(split_k) * m_tiles * 128 * 4,
        SCRATCH_ALIGN_BYTES,
    )


def q8_0_tc_gemv_flags_bytes(out_features: int, split_k: int) -> int:
    if int(split_k) <= 1:
        return 0
    return ((int(out_features) + 15) // 16) * 4


def q8_0_tc_gemv_workspace_bytes(
    num_tokens: int, out_features: int, split_k: int
) -> int:
    """Return total caller-owned scratch bytes (256B-aligned partials + flags)."""
    if int(split_k) <= 1:
        return 0
    return q8_0_tc_gemv_partials_bytes(num_tokens, out_features, split_k) + align_up(
        q8_0_tc_gemv_flags_bytes(out_features, split_k),
        SCRATCH_ALIGN_BYTES,
    )


def effective_q8_0_tc_gemv_warps(padded_k: int, split_k: int, mma_warps: int) -> int:
    chunks_per_split = (int(padded_k) // 32) // int(split_k)
    w = min(int(mma_warps), chunks_per_split)
    while w > 1 and chunks_per_split % w != 0:
        w -= 1
    return max(1, w)


@dsl_user_op
def _ld_global_nc_noalloc_ef_v2_u32(
    addr: Int64, cache_policy: Uint64, *, loc=None, ip=None
):
    """Load 64 bits via the read-only path with L1::no_allocate and L2 cache hint."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {$0, $1}, [$2], $3;",
        "=r,=r,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_l1_evict_last_v4_u32(addr: Int64, *, loc=None, ip=None):
    """Load 128 bits of activation data with L1::evict_last retention."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::evict_last.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_f16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Load one cached FP16 block scale and convert exactly to FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 h;
                ld.global.nc.u16 h, [$1];
                cvt.f32.f16 $0, h;
            }""",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _int8x4_to_bf16x2x2(packed4: Uint32, *, loc=None, ip=None):
    """Convert four signed INT8 lanes losslessly into two BF16x2 registers.

    For each two's-complement byte ``b`` representing signed integer ``q``:
      - ``0x4300 | (b & 0x7f)`` is exact BF16 ``128 + (b & 0x7f)``
      - ``0x4300 | (b & 0x80)`` is exact BF16 ``128`` (``q >= 0``) or ``256`` (``q < 0``)
    Subtracting the bias yields the exact BF16 value of every ``q in [-128, 127]``.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed4).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b32 p0, p1, v0, s0, v1, s1;
            prmt.b32 p0, $2, 0x00000043, 0x4140;
            prmt.b32 p1, $2, 0x00000043, 0x4342;
            and.b32 v0, p0, 0xff7fff7f;
            and.b32 s0, p0, 0xff80ff80;
            and.b32 v1, p1, 0xff7fff7f;
            and.b32 s1, p1, 0xff80ff80;
            sub.rn.bf16x2 $0, v0, s0;
            sub.rn.bf16x2 $1, v1, s1;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_wb_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.wb.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _atomic_add_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_release_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.release.gpu.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Q8_0MultiRowTCGemvKernel:
    """Single-launch SM12x Q8_0 A16 Tensor-Core GEMV for M <= 32."""

    def __init__(
        self,
        n: int,
        in_features: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 8,
    ):
        self.n = int(n)
        self.k = int(in_features)
        self.max_m_tiles = int(max_m_tiles)
        self.split_k = int(split_k)
        if self.n % 8 != 0 or self.n <= 0:
            raise ValueError(
                f"Q8_0 TC-GEMV requires positive N divisible by 8, got {self.n}"
            )
        if self.k % (32 * self.split_k) != 0 or self.k <= 0:
            raise ValueError(
                f"Q8_0 TC-GEMV requires K={self.k} divisible by 32*split_k"
            )
        self.tile_b = 128 if self.n % 128 == 0 else 8
        self.kb_total = self.k // 32
        self.chunks_per_split = self.kb_total // self.split_k
        self.warps = effective_q8_0_tc_gemv_warps(self.k, self.split_k, warps)
        self.chunks_per_warp = self.chunks_per_split // self.warps

        # Software-pipelined unroll schedule balancing DRAM latency hiding and occupancy.
        if (
            self.warps >= 8
            and self.max_m_tiles == 1
            and self.chunks_per_warp >= 4
            and self.chunks_per_warp % 2 == 0
        ):
            self.unroll = 2
            self.pipe = True
        else:
            if self.chunks_per_warp % 4 == 0:
                self.unroll = 4
            elif self.chunks_per_warp % 2 == 0:
                self.unroll = 2
            else:
                self.unroll = 1
            self.pipe = (
                self.max_m_tiles >= 2
                and self.warps <= 8
                and (self.chunks_per_warp // self.unroll) >= 2
            )
        self.steps_per_warp = self.chunks_per_warp // self.unroll
        self.tile_elems = self.max_m_tiles * 128
        # Odd stride avoids 32-bank shared-memory conflicts during parallel warp reduction.
        self.warp_stride = self.tile_elems + 1

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[Float32, self.warps * self.warp_stride],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
        ).launch(
            grid=((self.n + 15) // 16, self.split_k, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4
        first_n = Int32(n_tile) * Int32(16)
        row_a = cutlass.min(first_n + group, Int32(self.n - 1))
        row_b = cutlass.min(first_n + group + Int32(8), Int32(self.n - 1))
        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(x, Int64(0))
        x_row_stride_bytes = x_stride_elems * Int64(2)
        ef_policy = create_l2_evict_first_policy()

        kb_stride_w = Int64(self.tile_b * 32)
        kb_stride_s = Int64(self.n * 2)
        wa_base = w_base + Int64(
            ((row_a // Int32(self.tile_b)) * Int32(self.kb_total)) * Int32(self.tile_b)
            + (row_a % Int32(self.tile_b))
        ) * Int64(32)
        wb_base = w_base + Int64(
            ((row_b // Int32(self.tile_b)) * Int32(self.kb_total)) * Int32(self.tile_b)
            + (row_b % Int32(self.tile_b))
        ) * Int64(32)
        sa_base = s_base + Int64(row_a) * Int64(2)
        sb_base = s_base + Int64(row_b) * Int64(2)

        x_row_ptrs = []
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            token = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
            x_row_ptrs.append(x_base + Int64(token) * x_row_stride_bytes)

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        split_chunk_base = Int32(k_split) * Int32(self.chunks_per_split)

        def _issue_batch(step_idx: int):
            lw = []
            ls = []
            kbs = []
            for u in cutlass.range_constexpr(self.unroll):
                kb = (
                    split_chunk_base
                    + warp
                    + Int32((step_idx * self.unroll + u) * self.warps)
                )
                w_off = Int64(kb) * kb_stride_w + Int64(quad * 8)
                s_off = Int64(kb) * kb_stride_s
                pa0, pa1 = _ld_global_nc_noalloc_ef_v2_u32(wa_base + w_off, ef_policy)
                pb0, pb1 = _ld_global_nc_noalloc_ef_v2_u32(wb_base + w_off, ef_policy)
                da = _ld_global_nc_f16_to_f32(sa_base + s_off)
                db = _ld_global_nc_f16_to_f32(sb_base + s_off)
                lw.append((pa0, pa1, pb0, pb1))
                ls.append((da, db))
                kbs.append(kb)
            return lw, ls, kbs

        def _compute_batch(lw, ls, kbs):
            for u in cutlass.range_constexpr(self.unroll):
                # Issue activation loads before int8-to-bf16 conversion so L1/L2
                # latency overlaps with weight dequantization.
                x_off = Int64(kbs[u]) * Int64(64) + Int64(quad * 16)
                ux = []
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    ux.append(
                        _ld_global_nc_l1_evict_last_v4_u32(x_row_ptrs[mt] + x_off)
                    )
                pa0, pa1, pb0, pb1 = lw[u]
                da, db = ls[u]
                wa0, wa1 = _int8x4_to_bf16x2x2(pa0)
                wa2, wa3 = _int8x4_to_bf16x2x2(pa1)
                wb0, wb1 = _int8x4_to_bf16x2x2(pb0)
                wb2, wb3 = _int8x4_to_bf16x2x2(pb1)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    x0, x1, x2, x3 = ux[mt]
                    b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        wa0,
                        wb0,
                        wa1,
                        wb1,
                        x0,
                        x1,
                    )
                    b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                        b0,
                        b1,
                        b2,
                        b3,
                        wa2,
                        wb2,
                        wa3,
                        wb3,
                        x2,
                        x3,
                    )
                    acc[mt, 0] = acc[mt, 0] + da * b0
                    acc[mt, 1] = acc[mt, 1] + da * b1
                    acc[mt, 2] = acc[mt, 2] + db * b2
                    acc[mt, 3] = acc[mt, 3] + db * b3

        if cutlass.const_expr(self.pipe and self.steps_per_warp >= 2):
            cur_w, cur_s, cur_kbs = _issue_batch(0)
            for step in cutlass.range_constexpr(self.steps_per_warp):
                if cutlass.const_expr(step + 1 < self.steps_per_warp):
                    nxt_w, nxt_s, nxt_kbs = _issue_batch(step + 1)
                _compute_batch(cur_w, cur_s, cur_kbs)
                if cutlass.const_expr(step + 1 < self.steps_per_warp):
                    cur_w, cur_s, cur_kbs = nxt_w, nxt_s, nxt_kbs
        else:
            for step in cutlass.range_constexpr(self.steps_per_warp):
                cur_w, cur_s, cur_kbs = _issue_batch(step)
                _compute_batch(cur_w, cur_s, cur_kbs)

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * self.warp_stride,))
        )

        # Transpose warp fragments into row-major [M_tile*8, 16] shared memory for
        # parallel warp reduction and coalesced global output/scratch stores.
        w_smem_base = warp * Int32(self.warp_stride)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                local_row = Int32(mt * 8) + quad * Int32(2) + Int32(e % 2)
                local_col = group + Int32(8 if e >= 2 else 0)
                partials[w_smem_base + local_row * Int32(16) + local_col] = acc[mt, e]
        cute.arch.sync_threads()

        if cutlass.const_expr(self.split_k == 1):
            elem = Int32(tid)
            while elem < Int32(self.tile_elems):
                total = Float32(0.0)
                for w_i in cutlass.range_constexpr(self.warps):
                    total = total + partials[Int32(w_i * self.warp_stride) + elem]
                local_row = elem // Int32(16)
                local_col = elem % Int32(16)
                feature = first_n + local_col
                if feature < Int32(self.n) and local_row < rows:
                    out[Int64(local_row) * Int64(self.n) + Int64(feature)] = total.to(
                        BFloat16
                    )
                elem = elem + Int32(self.warps * _LANES)
        else:
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * Int64(self.split_k) + Int64(k_split)) * Int64(
                self.tile_elems
            )
            elem4 = Int32(tid) * Int32(4)
            while elem4 < Int32(self.tile_elems):
                t0 = Float32(0.0)
                t1 = Float32(0.0)
                t2 = Float32(0.0)
                t3 = Float32(0.0)
                for w_i in cutlass.range_constexpr(self.warps):
                    bi = Int32(w_i * self.warp_stride) + elem4
                    t0 = t0 + partials[bi]
                    t1 = t1 + partials[bi + Int32(1)]
                    t2 = t2 + partials[bi + Int32(2)]
                    t3 = t3 + partials[bi + Int32(3)]
                _st_global_wb_v4_f32(
                    scratch_base + (sbase + Int64(elem4)) * Int64(4),
                    t0,
                    t1,
                    t2,
                    t3,
                )
                elem4 = elem4 + Int32(self.warps * _LANES * 4)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                elem4 = Int32(tid) * Int32(4)
                tbase = Int64(n_tile) * Int64(self.split_k) * Int64(self.tile_elems)
                while elem4 < Int32(self.tile_elems):
                    t0 = Float32(0.0)
                    t1 = Float32(0.0)
                    t2 = Float32(0.0)
                    t3 = Float32(0.0)
                    for sp in cutlass.range_constexpr(self.split_k):
                        elem_idx = (
                            tbase + Int64(sp) * Int64(self.tile_elems) + Int64(elem4)
                        )
                        v0, v1, v2, v3 = _ld_global_cg_v4_f32(
                            scratch_base + elem_idx * Int64(4)
                        )
                        t0 = t0 + v0
                        t1 = t1 + v1
                        t2 = t2 + v2
                        t3 = t3 + v3
                    local_row = elem4 // Int32(16)
                    local_col = elem4 % Int32(16)
                    if local_row < rows:
                        row_off = Int64(local_row) * Int64(self.n)
                        if first_n + local_col < Int32(self.n):
                            out[row_off + Int64(first_n + local_col)] = t0.to(BFloat16)
                        if first_n + local_col + Int32(1) < Int32(self.n):
                            out[row_off + Int64(first_n + local_col + Int32(1))] = (
                                t1.to(BFloat16)
                            )
                        if first_n + local_col + Int32(2) < Int32(self.n):
                            out[row_off + Int64(first_n + local_col + Int32(2))] = (
                                t2.to(BFloat16)
                            )
                        if first_n + local_col + Int32(3) < Int32(self.n):
                            out[row_off + Int64(first_n + local_col + Int32(3))] = (
                                t3.to(BFloat16)
                            )
                    elem4 = elem4 + Int32(self.warps * _LANES * 4)
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))


@program_cache
def _compile_q8_0_tc_gemv_cached(
    ordinal: int,
    n: int,
    in_features: int,
    max_rows: int,
    split_k: int,
    warps: int,
):
    max_m_tiles = (int(max_rows) + 7) // 8
    eff_warps = effective_q8_0_tc_gemv_warps(in_features, split_k, warps)
    kernel = Q8_0MultiRowTCGemvKernel(
        n, in_features, max_m_tiles, split_k=split_k, warps=eff_warps
    )
    key = (int(n), int(in_features), max_m_tiles, int(split_k), eff_warps)
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with cuda_device_context(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.q8_0_tc_gemv", 1, key
            ),
        )

    target_device = torch.device("cuda", ordinal)
    partials_bytes = q8_0_tc_gemv_partials_bytes(max_m_tiles * 8, n, split_k)
    flags_bytes = q8_0_tc_gemv_flags_bytes(n, split_k)
    required_workspace = q8_0_tc_gemv_workspace_bytes(max_m_tiles * 8, n, split_k)

    def run(source, values, scale_bytes, output, scratch, flags, stream):
        validate_operand_devices(
            target_device,
            ("source", source),
            ("values", values),
            ("scale_bytes", scale_bytes),
            ("output", output),
            ("scratch", scratch),
            ("flags", flags),
            label="Q8_0 TC-GEMV",
        )
        with cuda_device_scope(
            target_device, source, values, scale_bytes, output, scratch, flags
        ):
            cu_stream = cuda_stream_from_int_or_current(stream)
            if split_k > 1:
                if scratch is None:
                    raise ValueError(
                        "split_k > 1 requires scratch and flags buffers "
                        "(or a combined workspace)"
                    )
                if flags is None:
                    scratch_u8 = scratch.view(-1).view(torch.uint8)
                    if scratch_u8.numel() < required_workspace:
                        raise ValueError(
                            "split_k > 1 requires scratch and flags buffers "
                            f"(or a combined workspace of {required_workspace} bytes, got {scratch_u8.numel()})"
                        )
                    flags = scratch_u8[
                        partials_bytes : partials_bytes + flags_bytes
                    ].view(torch.uint32)
                    zero_u32_async(flags, cu_stream)
            sc_ptr = (
                make_ptr(
                    Float32,
                    scratch.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                if scratch is not None
                else make_ptr(
                    Float32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            fl_ptr = (
                make_ptr(
                    Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
                if flags is not None
                else make_ptr(
                    Uint32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            run_compiled(
                raw,
                (
                    make_ptr(
                        BFloat16,
                        source.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        Uint8,
                        values.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        Uint8,
                        scale_bytes.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        output.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    sc_ptr,
                    fl_ptr,
                    Int32(source.shape[0]),
                    Int64(source.stride(0)),
                    cu_stream,
                ),
            )

    return attach_programs(run, raw)


def compile_q8_0_tc_gemv(
    ordinal: int,
    n: int,
    in_features: int,
    max_rows: int,
    split_k: int,
    warps: int,
):
    ordinal = validate_cuda_ordinal(ordinal, label="Q8_0 TC-GEMV")
    return _compile_q8_0_tc_gemv_cached(
        ordinal, n, in_features, max_rows, split_k, warps
    )


compile_q8_0_tc_gemv.cache_clear = _compile_q8_0_tc_gemv_cached.cache_clear
compile_q8_0_tc_gemv.cache_info = _compile_q8_0_tc_gemv_cached.cache_info
