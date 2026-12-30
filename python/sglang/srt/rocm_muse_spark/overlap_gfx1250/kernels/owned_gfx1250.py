# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/owned_gfx1250); edits are marked "sglang:".
"""Boundaries behind the two halves of a layer when row g belongs to rank g % 4: the owner adds
the row's parts, applies norm and residual and hands the row on."""

import ctypes
import functools
import struct
from collections.abc import Iterator
from typing import NamedTuple

import torch
import torch.distributed as dist

from . import dense_fp8_gfx1250 as dense
from .hip import _UNCACHED, DEADLINE, _check, _hip, _IpcHandle, compile_hip
from .rocm_code_fetch_gfx1250 import CODE_FETCH
from .runtime import Rows, tag_set

H, SIZE, WORLD, TOP_K = 8192, 4096, 4, 8
MAX_ROWS, OWN_ROWS = 512, 128
ROW = H + H // 32

STREAM_APART = 39

_HEAD = (
    f"#define CODE_WAVES 16\n#define STREAM_APART {STREAM_APART}\n"
    + CODE_FETCH
    + r"""
#include <hip/hip_runtime.h>
#ifndef HAND
#define HAND "SCOPE_DEV"
#endif
__device__ inline unsigned tag_load(const unsigned *p) {
  unsigned v;
  asm volatile("global_load_b32 %0, %1, off scope:" HAND "\n\ts_wait_loadcnt 0x0" : "=v"(v) : "v"(p) : "memory");
  return v;
}
__device__ inline void tag_store(unsigned *p, unsigned v) {
  asm volatile("global_store_b32 %0, %1, off scope:" HAND : : "v"(p), "v"(v) : "memory");
}
__device__ inline void tag_add(unsigned *p) {
  asm volatile("global_atomic_add_u32 %0, %1, off scope:" HAND : : "v"(p), "v"(1u) : "memory");
}
DEADLINE_STRUCT
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) i4 gi4;
typedef __attribute__((address_space(3))) i4 li4;
constexpr int H = 8192, W = 4, NT = 512, NW = 16, ROWB = 16384, MAXR = 512;
constexpr int ALL_FIT = 72;
constexpr int BESIDE = 32;
__device__ inline float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
typedef __bf16 b2 __attribute__((vector_size(4)));
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b}); }
__device__ inline float wave_sum(float v) {
  for (int n = 16; n; n >>= 1) v += __shfl_xor(v, n, 32);
  return v;
}
__device__ inline void meet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline float row_sum(float v, float *part) {
  v = wave_sum(v);
  int t = threadIdx.x;
  if ((t & 31) == 0) part[t >> 5] = v;
  meet();
  float s[NW];
#pragma unroll
  for (int i = 0; i < NW; i++) s[i] = part[i];
#pragma unroll
  for (int n = NW / 2; n; n >>= 1)
#pragma unroll
    for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
  return s[0];
}
__device__ inline void put(char *p, v4 v) {
  asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(p), "v"(v) : "memory");
}
#ifndef MB_LOAD
#define MB_LOAD "SCOPE_SYS"
#endif
#define ASK(K, OFF) "s_and_b32 exec_lo, %[all], %[m" #K "]\n\tglobal_load_b128 %[v" #K "], %[at], off offset:" #OFF " scope:" MB_LOAD "\n\t"
#define PACK(K) [v##K] "+&v"(o[K])
#define MASK(K) [m##K] "s"(open[K])
__device__ inline void ask(v4 *o, const char *at, const unsigned *open) {
  unsigned all;
  asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASK(0, 0) ASK(1, 8192) ASK(2, 16384) ASK(3, 24576) ASK(4, 32768) ASK(5, 40960) ASK(6, 49152) ASK(7, 57344)
               "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
               : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7)
               : [at] "v"(at), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4), MASK(5), MASK(6), MASK(7)
               : "memory", "scc");
}
__device__ inline void lds_to_stores(void *word) {
  asm volatile("s_wait_asynccnt 0x0\n\ts_wait_dscnt 0x0" : : : "memory");
  if ((threadIdx.x & 31) < 6) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tds_or_b32 %0, %1\n\ts_wait_alu depctr_vm_vsrc(0)" : : "v"((unsigned)(unsigned long)(li4 *)word), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
__device__ inline bool gap(v4 v) { return v.x == ~0u || v.y == ~0u || v.z == ~0u || v.w == ~0u; }
__device__ inline v4 sendable(v4 v) {
  return v4{v.x == ~0u ? ~1u : v.x, v.y == ~0u ? ~1u : v.y, v.z == ~0u ? ~1u : v.z, v.w == ~0u ? ~1u : v.w};
}

struct Norms {
  f4 a[4], b[4], c[4], next[4];
  float cc;
  __device__ inline void weights(const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw, int t) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int i = (t + (k >> 1) * NT) * 2 + (k & 1);
      a[k] = pw ? pw[i] : f4{1, 1, 1, 1}; b[k] = bc[i]; c[k] = rc[i]; next[k] = nw[i];
    }
  }
  __device__ inline void residual(const f4 (&res)[4]) {
    float q = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      b[k] *= a[k]; c[k] *= res[k]; a[k] *= a[k];
#pragma unroll
      for (int e = 0; e < 4; e++) q = fmaf(c[k][e], c[k][e], q);
    }
    cc = wave_sum(q);
#pragma unroll
    for (int k = 0; k < 4; k++) asm volatile("" : "+v"(a[k]), "+v"(b[k]), "+v"(c[k]), "+v"(next[k]));
    asm volatile("" : "+v"(cc));
  }
  __device__ inline void apply(float (&y)[16], v4 (&out)[2], float eps, float post_eps, f4 *part) const {
    typedef float f2 __attribute__((ext_vector_type(2)));
    f2 aa{0, 0}, bb{0, 0}, bc{0, 0};
#pragma unroll
    for (int k = 0; k < 16; k += 2) {
      const int i = k >> 2, e = k & 3;
      f2 v{y[k], y[k + 1]};
      aa = __builtin_elementwise_fma(v * v, f2{a[i][e], a[i][e + 1]}, aa);
      v *= f2{b[i][e], b[i][e + 1]};
      bb = __builtin_elementwise_fma(v, v, bb); bc = __builtin_elementwise_fma(v, f2{c[i][e], c[i][e + 1]}, bc);
      y[k] = v.x; y[k + 1] = v.y;
    }
    f4 s{aa.x + aa.y, bb.x + bb.y, bc.x + bc.y, 0};
#pragma unroll
    for (int n = 16; n; n >>= 1) { s.x += __shfl_xor(s.x, n, 32); s.y += __shfl_xor(s.y, n, 32); s.z += __shfl_xor(s.z, n, 32); }
    s.w = cc;
    if (!(threadIdx.x & 31)) part[threadIdx.x >> 5] = s;
    meet();
    s = part[threadIdx.x & (NW - 1)];
#pragma unroll
    for (int n = NW / 2; n; n >>= 1) s += f4{__shfl_xor(s.x, n, 32), __shfl_xor(s.y, n, 32), __shfl_xor(s.z, n, 32), __shfl_xor(s.w, n, 32)};
    const float u = __builtin_amdgcn_rsqf(s.x / H + post_eps), rr = s.w + u * (2 * s.z + u * s.y);
    const float v = __builtin_amdgcn_rsqf((rr < 0.f ? 0.f : rr) / H + eps);
#pragma unroll
    for (int k = 0; k < 16; k++) y[k] = fmaf(y[k], u, c[k >> 2][k & 3]);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      unsigned w[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int e = p * 8 + 2 * k;
        w[k] = pack(y[e] * next[e >> 2][e & 3] * v, y[e + 1] * next[(e + 1) >> 2][(e + 1) & 3] * v);
      }
      out[p] = v4{w[0], w[1], w[2], w[3]};
    }
  }
};

template <class T> __device__ inline T *use_of(T *uses, int i) { return uses + (size_t)i * 64; }
__device__ inline void leave(unsigned *uses, int g, unsigned use, int split) {
  if (threadIdx.x) return;
  unsigned *left = use_of(uses, MAXR + g);
  if (__hip_atomic_fetch_add(left, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != (unsigned)split) return;
  __hip_atomic_store(left, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(use_of(uses, g), use + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline void added(const v4 *in, float *out) {
  unsigned upper = 0xffff0000u;
  asm volatile("" : "+v"(upper));
  const auto high = [&](unsigned w) __attribute__((always_inline)) { return __builtin_bit_cast(float, w & upper); };
  float sum[8];
#pragma unroll
  for (int r = 0; r < W; r++) {
    const v4 v = in[r * 2];
    const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; k++) {
      sum[2 * k] = r ? sum[2 * k] + lo(w[k]) : lo(w[k]);
      sum[2 * k + 1] = r ? sum[2 * k + 1] + high(w[k]) : high(w[k]);
    }
  }
#pragma unroll
  for (int k = 0; k < 8; k++) out[k] = bf(sum[k]);
}

typedef int i2 __attribute__((vector_size(8)));
struct Coded { i2 codes; int scales; };
__device__ inline Coded coded(v4 v, int at) {
  typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
  typedef __bf16 b8 __attribute__((vector_size(16)));
  const auto pair = [](unsigned w) { return __builtin_bit_cast(u16x2, w & 0x7fff7fffu); };
  const auto larger = [](u16x2 a, u16x2 b) { return __builtin_elementwise_max(a, b); };
  const u16x2 p = larger(larger(pair(v.x), pair(v.y)), larger(pair(v.z), pair(v.w)));
  int top = max((int)p.x, (int)p.y);
  top = max(top, (int)__builtin_amdgcn_update_dpp(top, top, 0x160 + 1, 15, 15, true));
  top = max(top, (int)__builtin_amdgcn_update_dpp(top, top, 0x160 + 2, 15, 15, true));
  const unsigned bits = ((unsigned)top << 16) + 0x200000u;
  const int scale = bits >= 0x7f800000u ? 254 : max((int)(bits >> 23 & 0xff) - 8, 0);
  i2 c = (i2)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, v), __uint_as_float((unsigned)max(scale, 1) << 23));
#pragma unroll
  for (int i = 0; i < 2; i++) c[i] = c[i] == -1 ? 0x7f7f7f7f : c[i];
  int four = scale << 8 * (at >> 2 & 3);
  four |= __builtin_amdgcn_update_dpp(four, four, 0x160 + 4, 15, 15, true);
  four |= __builtin_amdgcn_update_dpp(four, four, 0x160 + 8, 15, 15, true);
  return {c, four};
}
__device__ inline void store_coded(const Coded &c, char *codes, int rows, int row, int at) {
  *(i2 *)(codes + (size_t)row * H + at * 8) = c.codes;
  *(int *)(codes + (size_t)rows * H + row * (H / 32) + at / 16 * 4) = c.scales;
}
__device__ inline void store_codes(v4 v, char *codes, int rows, int row, int at) {
  store_coded(coded(v, at), codes, rows, row, at);
}

"""
).replace("DEADLINE_STRUCT\n", DEADLINE)
_SOURCE = (
    _HEAD
    + r"""
#ifndef DELAY
#define DELAY
#endif
typedef int i2 __attribute__((vector_size(8)));
constexpr int D = 4096, OWNB = D * 2;
constexpr v4 ONES{~0u, ~0u, ~0u, ~0u};
__device__ inline int owned(int rows, int me) { return (rows - me + W - 1) / W; }
__device__ inline int not_mine(int a, int me) { return a / (W - 1) * W + a % (W - 1) + (a % (W - 1) >= me); }
__device__ inline v4 load4(const char *p) {
  v4 v;
  asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SE" : "=v"(v) : "v"(p) : "memory");
  return v;
}
__device__ inline int block_of(v4 v, i2 &c) {
  typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
  typedef __bf16 b8 __attribute__((vector_size(16)));
  const auto pair = [](unsigned w) { return __builtin_bit_cast(u16x2, w & 0x7fff7fffu); };
  const auto larger = [](u16x2 a, u16x2 b) { return __builtin_elementwise_max(a, b); };
  const u16x2 p = larger(larger(pair(v.x), pair(v.y)), larger(pair(v.z), pair(v.w)));
  int top = max((int)p.x, (int)p.y);
  top = max(top, (int)__builtin_amdgcn_update_dpp(top, top, 0x160 + 1, 15, 15, true));
  top = max(top, (int)__builtin_amdgcn_update_dpp(top, top, 0x160 + 2, 15, 15, true));
  const unsigned bits = ((unsigned)top << 16) + 0x200000u;
  const int scale = bits >= 0x7f800000u ? 254 : max((int)(bits >> 23 & 0xff) - 8, 0);
  c = (i2)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, v), __uint_as_float((unsigned)max(scale, 1) << 23));
  c[0] = c[0] == -1 ? 0x7f7f7f7f : c[0], c[1] = c[1] == -1 ? 0x7f7f7f7f : c[1];
  return scale;
}
__device__ inline int set_of(const unsigned *uses) { return *uses & 1; }
__device__ inline void done_with(unsigned *uses, int groups) {
  if (threadIdx.x || __hip_atomic_fetch_add(uses + 32, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != (unsigned)groups - 1) return;
  __hip_atomic_store(uses + 32, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_fetch_add(uses, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
struct Weights { const f4 *pw, *bc, *rc, *nw; };
extern "C" __global__ __launch_bounds__(NT) void own_sum(
    const v4 *x, char *const *box, const f4 *stream, f4 *stream_out, Weights weights, v4 *next, char *codes, unsigned *tags, const unsigned *there, int me, int rows, int number, int since, int each, float eps, float post_eps, int apart) {
  PREFETCH_CODE(sum_send);
  constexpr int MOST = 8, L = H / 8;
  __shared__ f4 part[NW];
  __shared__ v4 lds[MOST * L];
  const int t = threadIdx.x, group = blockIdx.x, mine = owned(rows, me), away = rows - mine, senders = x ? (away + each - 1) / each : 0;
  char *buf[W];
#pragma unroll
  for (int r = 0; r < W; r++) buf[r] = box[r];
  if (group < senders) {
#pragma clang loop unroll(disable)
    for (int i = 0; i < each; i++) {
      const int a = group * each + i;
      if (a < away)
#pragma unroll
        for (int p = 0; p < 2; p++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&x[(size_t)not_mine(a, me) * L + t + p * NT], (li4 *)&lds[i * L + t + p * NT], 0, 0);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    lds_to_stores(&lds[t & ~31]);
    DELAY
#pragma clang loop unroll(disable)
    for (int i = 0; i < each; i++) {
      const int a = group * each + i;
      if (a >= away) continue;
      const int g = not_mine(a, me);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const v4 v = lds[i * L + t + p * NT];
        char *at = buf[g % W] + ((size_t)(g / W) * W + me) * ROWB + (t + p * NT) * 16;
        if (__builtin_expect(gap(v), 0)) put(at, sendable(v));
        else __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)at, (li4 *)&lds[i * L + t + p * NT], 0, 24);
      }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    return;
  }
  const int b = group - senders;
  const size_t row = (size_t)b * L;
  Norms lane;
  lane.weights(weights.pw, weights.bc, weights.rc, weights.nw, t);
  Deadline wait;
  if (there && t % 32 == 0)
    while (tag_load(there + b * apart * 32) != (unsigned)since) wait.check();
  {
    v4 v[4];
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] = load4((const char *)&(stream + row * 2 * apart)[(t + (k >> 1) * NT) * 2 + (k & 1)]);
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
    f4 r[4];
#pragma unroll
    for (int k = 0; k < 4; k++) { asm volatile("" : "+v"(v[k])); r[k] = __builtin_bit_cast(f4, v[k]); }
    lane.residual(r);
  }
  char *const slot = buf[me] + (size_t)b * W * ROWB + t * 16;
  v4 in[8];
#pragma unroll
  for (int k = 0; k < 8; k++) in[k] = x && k / 2 == me ? sendable(x[((size_t)b * W + me) * L + t + k % 2 * NT]) : ONES;
  for (;;) {
    unsigned open[8], top[8], most = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) asm volatile("" : "+v"(in[k]));
#pragma unroll
    for (int k = 0; k < 8; k++) top[k] = max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)), most = max(most, top[k]);
    if (!__builtin_amdgcn_ballot_w32(most == ~0u)) break;
#pragma unroll
    for (int k = 0; k < 8; k++) open[k] = __builtin_amdgcn_ballot_w32(top[k] == ~0u);
    wait.check();
    ask(in, slot, open);
  }
  float f[16];
  v4 v[2];
#pragma unroll
  for (int p = 0; p < 2; p++) added(in + p, f + p * 8);
  lane.apply(f, v, eps, post_eps, part);
  i2 c[2];
  int scale[2];
#pragma unroll
  for (int p = 0; p < 2; p++) scale[p] = block_of(v[p], c[p]);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    *(i2 *)(codes + (size_t)b * H + (t + p * NT) * 8) = c[p];
    codes[(size_t)mine * H + b * (H / 32) + (t + p * NT) / 4] = scale[p];
    asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v[p]) : "memory");
  }
  DELAY
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (!t) tag_store(tags + b * 32, number);
#pragma unroll
  for (int k = 0; k < 4; k++) stream_out[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{f[4 * k], f[4 * k + 1], f[4 * k + 2], f[4 * k + 3]};
#pragma unroll
  for (int k = 0; k < 8; k++) if (!x || k / 2 != me) put(slot + k / 2 * ROWB + k % 2 * NT * 16, ONES);
}
struct Sum {
  const char *y;
  const int *row_of;
  const float *coef;
  const float *factor;
  char *const *box;
  unsigned *uses;
  float eps;
  int rows, me;
  char *codes, *scales, *hist;
  const int *routes;
};
__device__ __forceinline__ void lay_marks(const Sum &p, int w) {
  constexpr unsigned NO_CODES = 0x88888888u;
  const int l = threadIdx.x % 32, codes = *p.routes * 4, lines = (*p.routes + 7) / 8;
#pragma clang loop unroll(disable)
  for (int i = blockIdx.x * 8 + w; i <= codes + 2 * lines; i += p.rows * 8) {
    const int k = i - codes;
    char *const at = k < 0 ? p.codes + i * 512l : k < 2 * lines ? p.scales + (k % 2 * p.rows + k / 2) * 512l : p.hist;
    const unsigned v = k < 0 ? NO_CODES : ~0u;
    ((v4 *)at)[l] = v4{v, v, v, v};
  }
}
extern "C" __global__ __launch_bounds__(256) void sum_send(const char *y, const int *row_of, const float *coef, const float *factor, char *const *box, unsigned *uses, float eps, int rows, int me, char *codes, char *scales, char *hist, const int *routes) {
  constexpr int TOPK = 8, WAVES = 8;
  __shared__ float part[TOPK][WAVES];
  const int g = blockIdx.x, t = threadIdx.x, l = t % 32, w = __builtin_amdgcn_readfirstlane(t / 32), first = w * 64 + l;
  f4 f[4];
  const int at_ = row_of[g * TOPK + l % 8];
  const float c_ = coef[g * TOPK + l % 8];
  const unsigned use = __hip_atomic_load(uses, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  char *const both[2] = {box[g % W], box[W + g % W]};
#pragma unroll
  for (int i = 0; i < 4; i++) f[i] = ((const f4 *)factor)[(first + i / 2 * 32) * 2 + i % 2];
  PREFETCH_CODE(own_codes);
  unsigned mask = __builtin_amdgcn_ballot_w32(l < TOPK && at_ >= 0);
  const int m = __builtin_popcount(mask);
  int at[TOPK];
  float c[TOPK], z[TOPK][16];
  v4 v[TOPK][2];
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    const int j = __builtin_ctz(mask | 1u << 31);
    mask &= mask - 1;
    at[k] = __builtin_amdgcn_readlane(at_, j);
    c[k] = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(c_), j));
  }
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    if (k >= m) break;
#pragma unroll
    for (int i = 0; i < 2; i++) v[k][i] = *(const v4 *)(y + (size_t)at[k] * OWNB + (first + i * 32) * 16);
  }
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    if (k >= m) break;
    float s = 0;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const unsigned u[4] = {v[k][i].x, v[k][i].y, v[k][i].z, v[k][i].w};
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const float q = (e & 1 ? hi(u[e / 2]) : lo(u[e / 2])) * f[i * 2 + e / 4][e % 4];
        z[k][i * 8 + e] = q;
        s = fmaf(q, q, s);
      }
    }
    s = wave_sum(s);
    if (l == 0) part[k][w] = s;
  }
  meet();
  float sum[16] = {};
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    if (k >= m) break;
    float s = 0;
#pragma unroll
    for (int i = 0; i < WAVES; i++) s += part[k][i];
    s = c[k] * __builtin_amdgcn_rsqf(s * (1.f / D) + eps);
#pragma unroll
    for (int e = 0; e < 16; e++) sum[e] = fmaf(z[k][e], s, sum[e]);
  }
  DELAY
  char *const to = both[use & 1] + ((size_t)(g / W) * W + me) * OWNB + first * 16;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const float *q = sum + i * 8;
    put(to + i * 512, sendable(v4{pack(q[0], q[1]), pack(q[2], q[3]), pack(q[4], q[5]), pack(q[6], q[7])}));
  }
  asm volatile("" : : "v"(use));
  meet();
  done_with(uses, rows + owned(rows, me));
  if (codes) lay_marks({y, row_of, coef, factor, box, uses, eps, rows, me, codes, scales, hist, routes}, w);
}
extern "C" __global__ __launch_bounds__(256) void own_codes(char *const *box, unsigned *uses, char *codes, unsigned *tags, int me, int rows, int number) {
  PREFETCH_CODE(norm_share);
  const int b = blockIdx.x, t = threadIdx.x, first = t / 32 * 64 + t % 32, mine = owned(rows, me);
  char *const slot = box[set_of(uses) * W + me] + (size_t)b * W * OWNB + first * 16;
  v4 in[8] = {ONES, ONES, ONES, ONES, ONES, ONES, ONES, ONES};
  Deadline wait;
  for (;;) {
    unsigned open[8], top[8], most = 0, all;
#pragma unroll
    for (int k = 0; k < 8; k++) asm volatile("" : "+v"(in[k]));
#pragma unroll
    for (int k = 0; k < 8; k++) top[k] = max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)), most = max(most, top[k]);
    if (!__builtin_amdgcn_ballot_w32(most == ~0u)) break;
#pragma unroll
    for (int k = 0; k < 8; k++) open[k] = __builtin_amdgcn_ballot_w32(top[k] == ~0u);
    wait.check();
    v4 *const o = in;
    const char *const at = slot;
    asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASK(0, 0) ASK(1, 512) ASK(2, 8192) ASK(3, 8704) ASK(4, 16384) ASK(5, 16896) ASK(6, 24576) ASK(7, 25088)
                 "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
                 : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7)
                 : [at] "v"(at), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4), MASK(5), MASK(6), MASK(7)
                 : "memory", "scc");
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    float f[8];
    added(in + i, f);
    i2 c;
    const int scale = block_of(v4{pack(f[0], f[1]), pack(f[2], f[3]), pack(f[4], f[5]), pack(f[6], f[7])}, c), at = first + i * 32;
    *(i2 *)(codes + (size_t)b * D + at * 8) = c;
    codes[(size_t)mine * D + b * (D / 32) + at / 4] = scale;
  }
  DELAY
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (!t) tag_store(tags + b * 32, number);
#pragma unroll
  for (int k = 0; k < 8; k++) put(slot + k / 2 * OWNB + k % 2 * 512, ONES);
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  done_with(uses, rows + mine);
}
struct Share {
  char *x, *const *next, *const *tap;
  const f4 *stream; f4 *stream_out;
  Weights weights;
  unsigned *tags;
  int me, rows, number;
  float eps, post_eps;
};
template <bool TAP> __device__ __forceinline__ void share(const Share &p_) {
  const int b = blockIdx.x;
  asm volatile("" : : "s"(b));
  const auto [x, next, tap, stream, stream_out, weights, tags, me, rows, number, eps, post_eps] = p_;
  constexpr int PACKS = (H + H / 32) / 16;
  __shared__ f4 part[NW];
  __shared__ v4 lds[PACKS], whole[TAP ? H / 4 : 1];
  const int t = threadIdx.x, g = b * W + me;
  const size_t row = (size_t)b * (H / 4);
  char *const from = x + (size_t)b * ROWB + t * 16;
  v4 in[2];
  Norms lane;
  lane.weights(weights.pw, weights.bc, weights.rc, weights.nw, t);
  {
    v4 v[4];
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] = load4((const char *)&(stream + row)[(t + (k >> 1) * NT) * 2 + (k & 1)]);
#pragma unroll
    for (int p = 0; p < 2; p++) in[p] = load4(from + p * NT * 16);
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
    f4 r[4];
#pragma unroll
    for (int k = 0; k < 4; k++) { asm volatile("" : "+v"(v[k])); r[k] = __builtin_bit_cast(f4, v[k]); }
    lane.residual(r);
  }
  char *to[W];
#pragma unroll
  for (int d = 0; d < W; d++) to[d] = next[(me + 1 + d) % W];
  char *tapped[W] = {};
  if (TAP)
#pragma unroll
    for (int d = 0; d < W; d++) tapped[d] = tap[(me + 1 + d) % W] + (size_t)g * H * 4;
  Deadline wait;
  for (;;) {
    asm volatile("" : "+v"(in[0]), "+v"(in[1]));
    if (!__builtin_amdgcn_ballot_w32(gap(in[0]) || gap(in[1]))) break;
    wait.check();
#pragma unroll
    for (int p = 0; p < 2; p++) in[p] = load4(from + p * NT * 16);
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
  }
  float f[16];
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const unsigned w[4] = {in[p].x, in[p].y, in[p].z, in[p].w};
#pragma unroll
    for (int k = 0; k < 4; k++) f[p * 8 + 2 * k] = lo(w[k]), f[p * 8 + 2 * k + 1] = hi(w[k]);
  }
  v4 v[2];
  lane.apply(f, v, eps, post_eps, part);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    i2 c;
    const int scale = block_of(v[p], c), at = t + p * NT;
    ((i2 *)lds)[at] = c;
    ((unsigned char *)&lds[H / 16])[at / 4] = scale;
  }
  if (TAP)
#pragma unroll
    for (int k = 0; k < 4; k++) ((f4 *)whole)[(t + (k >> 1) * NT) * 2 + (k & 1)] = f4{f[4 * k], f[4 * k + 1], f[4 * k + 2], f[4 * k + 3]};
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  meet();
  lds_to_stores(&lds[t & ~31]);
  if (TAP) {
#pragma unroll
    for (int d = 0; d < W; d++) {
#pragma unroll
      for (int k = 0; k < 4; k++) __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(tapped[d] + (t + k * NT) * 16), (li4 *)&whole[t + k * NT], 0, 24);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
  }
  DELAY
#pragma unroll
  for (int d = 0; d < W; d++) {
    __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(to[d] + (size_t)g * H + t * 16), (li4 *)&lds[t], 0, 24);
    if (t < H / 512) __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(to[d] + (size_t)rows * H + g * (H / 32) + t * 16), (li4 *)&lds[H / 16 + t], 0, 24);
  }
#pragma unroll
  for (int k = 0; k < 4; k++) stream_out[row + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{f[4 * k], f[4 * k + 1], f[4 * k + 2], f[4 * k + 3]};
#pragma unroll
  for (int p = 0; p < 2; p++) *(v4 *)(from + p * NT * 16) = ONES;
  __builtin_amdgcn_s_wait_asynccnt(0);
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (!t) tag_store(tags + b * 32, number);
}
extern "C" __global__ __launch_bounds__(NT) void norm_share(Share p) {
  PREFETCH_CODE(share_tap);
  share<false>(p);
}
extern "C" __global__ __launch_bounds__(NT) void share_tap(Share p) {
  PREFETCH_CODE(lay);
  share<true>(p);
}
extern "C" __global__ __launch_bounds__(256) void lay(char *both, long bytes, unsigned value) {
  PREFETCH_CODE(watch);
  const long waves = gridDim.x * 8;
#pragma clang loop unroll(disable)
  for (long i = blockIdx.x * 8 + threadIdx.x / 32; i * 512 < bytes; i += waves) ((v4 *)(both + i * 512))[threadIdx.x % 32] = v4{value, value, value, value};
}
extern "C" __global__ __launch_bounds__(256) void watch(const char *next, char *last, unsigned *tags, int rows, int number) {
  PREFETCH_CODE(code_end);
  constexpr int BYTES = H + H / 32;
  const int l = threadIdx.x % 32, waves = gridDim.x * 8, w = blockIdx.x * 8 + __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
#ifndef NO_ONES
#pragma clang loop unroll(disable)
  for (int i = w; i * 512l < (long)rows * BYTES; i += waves) ((v4 *)(last + (size_t)i * 512))[l] = ONES;
#endif
  if (!tags) return;
  Deadline wait;
#pragma clang loop unroll(disable)
  for (int row = w; row < rows; row += waves) {
    const char *const at = next + (size_t)row * H + l * 16, *const scales = next + (size_t)rows * H + row * (H / 32) + l % 16 * 16;
#pragma clang loop unroll(disable)
    for (;;) {
      v4 v[17];
#pragma unroll
      for (int i = 0; i < 16; i++) v[i] = load4(at + i * 512);
      v[16] = load4(scales);
      asm volatile("s_wait_loadcnt 0x0" : : : "memory");
      unsigned top = 0;
#pragma unroll
      for (int i = 0; i < 17; i++) {
        asm volatile("" : "+v"(v[i]));
        top = max(max(top, max(v[i].x, v[i].y)), max(v[i].z, v[i].w));
      }
      if (!__builtin_amdgcn_ballot_w32(top == ~0u)) break;
      wait.check();
    }
    if (!l) tag_store(tags + row * 32, number);
  }
}
CODE_END
"""
)
SENDERS = 48
KERNELS = {
    "own_sum": 512,
    "sum_send": 256,
    "own_codes": 256,
    "norm_share": 512,
    "share_tap": 512,
    "lay": 256,
    "watch": 256,
}
TAPS = 6


@functools.cache
def _function(name: str, device: int, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(
        hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE, 0, defines)),
        "module load",
    )
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class Behind(NamedTuple):
    stream: torch.Tensor
    x: Rows
    tapped: torch.Tensor | None
    held: list[torch.Tensor]


def _view(at: int, size: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    storage = torch._C._construct_storage_from_data_pointer(at, device, size)
    return torch.empty(0, dtype=dtype, device=device).set_(storage)


def _unpooler_sets(own: int) -> int:
    return 2 if 24 < own <= 32 or own > 80 else 1


class OwnedRows:
    """Memory and launches of one rank."""

    def __init__(
        self, rank: int, group, device: torch.device, defines: tuple[str, ...] = ()
    ) -> None:
        self.rank, self.device, self.defines = rank, device, defines
        parts = OWN_ROWS * WORLD * H * 2
        sums, nexts = parts // 2, MAX_ROWS * ROW
        self._parts, _ = self._sets(parts, _UNCACHED, group)
        self._sums, _ = self._sets(sums, _UNCACHED, group)
        self._nexts, own = self._sets(nexts, 0, group)
        self._next_at = own, own + nexts
        self._next_codes = [
            _view(at, nexts, torch.uint8, device) for at in self._next_at
        ]
        row = H * 4
        taps = self._memory(TAPS * MAX_ROWS * row, 0, group)
        self._taps = (taps + torch.arange(TAPS)[:, None] * MAX_ROWS * row).to(device)
        self._tapped = _view(
            int(taps[rank]), TAPS * MAX_ROWS * row, torch.float32, device
        ).view(TAPS, MAX_ROWS, H)
        self._uses = torch.zeros(64, dtype=torch.int32, device=device)
        self.tags = [
            tag_set(device, 2, 32 * n) for n in (OWN_ROWS, OWN_ROWS, MAX_ROWS, OWN_ROWS)
        ]
        self._stream: tuple[torch.Tensor, int] | None = None
        self.number = 0
        self.sets: int | None = None
        self._turn = [0, 0]
        self._rows = torch.full(
            (OWN_ROWS, H // 2), -1, dtype=torch.int32, device=device
        )
        for name in KERNELS:
            _function(name, device.index, defines)
        for tiles in (1, 2, 8):
            dense._function(f"dense_unpool_5_{tiles}", device.index)
        torch.cuda.synchronize(device)
        if group is not None:
            dist.barrier(group=group)

    def _sets(self, size: int, flags: int, group) -> tuple[torch.Tensor, int]:
        at = self._memory(2 * size, flags, group)
        return torch.stack([at, at + size]).to(self.device), int(at[self.rank])

    def begin(self) -> None:
        self._turn, self._stream = [0, 0], None
        self._launch(
            "lay",
            "<QqI4x",
            (self._next_at[0], 2 * MAX_ROWS * ROW, 0xFFFFFFFF),
            256,
            False,
        )

    def _memory(self, size: int, flags: int, group) -> torch.Tensor:
        hip, ptr = _hip(), ctypes.c_void_p()
        _check(
            hip.hipExtMallocWithFlags(ctypes.byref(ptr), size, flags), "memory for rows"
        )
        _check(hip.hipMemsetD32(ptr, -1, size // 4), "marks")
        torch.cuda.synchronize(self.device)
        handle = _IpcHandle()
        _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "IPC handle")
        handles: list = [None] * WORLD
        raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
        dist.all_gather_object(handles, raw, group=group)
        found = []
        for r, theirs in enumerate(handles):
            p = ctypes.c_void_p(ptr.value)
            if r != self.rank:
                peer = _IpcHandle.from_buffer_copy(theirs)
                _check(hip.hipIpcOpenMemHandle(ctypes.byref(p), peer, 1), "IPC open")
            found.append(p.value)
        return torch.tensor(found, dtype=torch.int64)

    def owned(self, rows: int) -> int:
        return len(range(self.rank, rows, WORLD))

    def _tag(self, kind: int, turn: int) -> tuple[torch.Tensor, int]:
        self.number = self.number % 0x7FFFFFFF + 1
        return self.tags[kind][turn], self.number

    def _launch(
        self, name: str, layout: str, args, groups: int, any_order: bool
    ) -> None:
        data = struct.pack(
            layout,
            *(
                dense._address(a) if isinstance(a, torch.Tensor) else a or 0
                for a in args
            ),
        )
        buf, size = (
            ctypes.create_string_buffer(data, len(data)),
            ctypes.c_size_t(len(data)),
        )
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        fn, threads = _function(name, self.device.index, self.defines), KERNELS[name]
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = _hip().hipExtModuleLaunchKernel(
            fn,
            groups * threads,
            1,
            1,
            threads,
            1,
            1,
            0,
            stream,
            None,
            ctypes.addressof(extra),
            None,
            None,
            int(any_order),
        )
        _check(rc, name)

    def outbox(self) -> int:
        return self._parts[self._turn[0]].data_ptr()

    def own_sum(
        self,
        x,
        stream,
        weights,
        eps: float,
        post_eps: float,
        rows=0,
        there=None,
        beside=False,
    ) -> tuple[torch.Tensor, Rows]:
        rows, turn = rows or x.shape[0], self._turn[0]
        mine = self.owned(rows)
        assert WORLD <= rows <= MAX_ROWS and stream.shape in ((mine, H), (rows, H))
        assert (
            x is None
            or x.shape == (rows, H)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )
        apart, held = (
            (1, stream) if stream.shape[0] == mine else (WORLD, stream[self.rank :])
        )
        self._turn[0] = 1 - turn
        since, each, senders = (None, 0), 0, 0
        if x is not None:
            each = min(8, max(3, -(-(rows - mine) // SENDERS)))
            senders = -(-(rows - mine) // each)
        else:
            since = (
                self._stream
                if there is None
                else (there.tags[32 * self.rank :], there.number)
            )
        out = torch.empty(mine, H, dtype=torch.float32, device=self.device)
        following = torch.empty(mine, H, dtype=torch.bfloat16, device=self.device)
        codes = torch.empty(mine * ROW, dtype=torch.uint8, device=self.device)
        tags, number = self._tag(0, turn)
        pointers = (
            x,
            self._parts[turn],
            held,
            out,
            *weights,
            following,
            codes,
            tags,
            since[0],
        )
        args = *pointers, self.rank, rows, number, since[1], each, eps, post_eps, apart
        self._launch("own_sum", "<12Q5i2fi", args, senders + mine, beside or x is None)
        return out, Rows(following, tags, number, codes=codes)

    def behind_experts(
        self, *args, tap: int | None = None, marks=None, tagged: bool = True
    ) -> "Behind":
        *_, result = self._behind_experts(*args, tap=tap, marks=marks, tagged=tagged)
        return result

    def _behind_experts(
        self,
        y,
        row_of,
        coef,
        factor,
        expert_eps: float,
        unpool,
        stream,
        weights,
        eps: float,
        post_eps: float,
        tap=None,
        marks=None,
        tagged=True,
    ) -> Iterator:
        rows, turn = row_of.shape[0], self._turn[1]
        mine = self.owned(rows)
        assert WORLD <= rows <= MAX_ROWS and stream.shape == (mine, H)
        self._turn[1] = 1 - turn
        args = (
            y,
            row_of,
            coef,
            factor,
            self._sums,
            self._uses,
            expert_eps,
            rows,
            self.rank,
        )
        self._launch(
            "sum_send", "<6Qf2i4x4Q", (*args, *(marks or (None,) * 4)), rows, False
        )
        yield None
        pooled = torch.empty(
            mine * (SIZE + SIZE // 32), dtype=torch.uint8, device=self.device
        )
        tags, number = self._tag(1, turn)
        args = self._sums, self._uses, pooled, tags, self.rank, rows, number
        self._launch("own_codes", "<4Q3i4x", args, mine, True)
        x = Rows(pooled, tags, number, codes=pooled)
        dense.unpool(*unpool, x, self._rows[:mine], self.sets or _unpooler_sets(mine))
        out = torch.empty_like(stream)
        taps = None if tap is None else self._taps[tap]
        self._stream = tags, number = self._tag(3, turn)
        args = (
            self._rows,
            self._nexts[turn],
            taps,
            stream,
            out,
            *weights,
            tags,
            self.rank,
            rows,
            number,
            eps,
            post_eps,
        )
        self._launch(
            "norm_share" if tap is None else "share_tap", "<10Q3i2f4x", args, mine, True
        )
        yield None
        tags, number = self._tag(2, turn) if tagged else (None, 0)
        args = self._next_at[turn], self._next_at[1 - turn], tags, rows, number
        self._launch("watch", "<3Q2i", args, min(64, -(-rows // 8)), True)
        shape = torch.empty(rows, H, dtype=torch.bfloat16, device="meta")
        x = Rows(
            shape,
            tags,
            number,
            codes=self._next_codes[turn][: rows * ROW],
            own_words=True,
        )
        yield Behind(
            out, x, None if tap is None else self._tapped[tap, :rows], [pooled, stream]
        )
