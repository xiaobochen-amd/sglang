# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
# Taken from vLLM (AMD's Muse Spark kernels: vllm/models/ergo/amd/ops/boundary_gfx1250 and
# vllm/models/muse_spark/amd/ops/draft_{exchange,attention_chain,tile}_gfx1250), cut down to what is used here.
"""The kernels between the draft's attention and matrices, for four ranks and BF16 rows [rows, 8192] of requests of 8 rows:

* ``Boundary``: the exchange of a half layer's partial rows, its output convolution, residual and the next norm;
* ``Enter``: the convolutions' coefficients from the next input and the input convolution, beside the exchange;
* ``FeedForward``: SiLU(gate) x value and down for 129 to 256 rows.
"""

import ctypes
import functools
import itertools
import struct

import torch
import torch.distributed as dist

from .hip import _check, _hip, _IpcHandle, compile_hip
from .rocm_code_fetch_gfx1250 import CODE_FETCH
from .window_attention_gfx1250 import COMMON, _launcher

H = 8192
WORLD = 4
BLOCK = 8
MAX_ROWS = 512
_GROUPS = H // 16
_ROW_B = 2 * H
_DATA_B = 2 * MAX_ROWS * WORLD * 2 * _ROW_B
_UNCACHED = 0x3
_NUM_CUS = 256
_BESIDE_ROWS, _BESIDE_SPLIT, _MAX_SPLIT = 32, 4, 16

_BOUNDARY = (
    CODE_FETCH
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
#ifndef PATIENCE
#define PATIENCE 6000000000ull
#endif
struct Deadline {
  int looks = 0;
  unsigned long long first = 0;
  __device__ __forceinline__ void check() {
    if (++looks & 255) return;
    const unsigned long long now = wall_clock64();
    if (!first) first = now;
    if (now - first > PATIENCE) asm volatile("s_trap 2");
  }
};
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
__device__ inline void lds_to_stores(v4 *mine) {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  if ((threadIdx.x & 31) < 6) asm volatile("ds_or_b32 %0, %1" : : "v"((unsigned)(unsigned long)(li4 *)(mine - (threadIdx.x & 31))), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
#ifndef MB_LOAD
#define MB_LOAD "SCOPE_SYS"
#endif
#define ASK(K, OFF) "s_and_b32 exec_lo, %[all], %[m" #K "]\n\tglobal_load_b128 %[v" #K "], %[at], off offset:" #OFF " scope:" MB_LOAD "\n\t"
#define ASK8(A, B, C, D, E, F, G, H) ASK(A, 0) ASK(B, 8192) ASK(C, 32768) ASK(D, 40960) ASK(E, 65536) ASK(F, 73728) ASK(G, 98304) ASK(H, 106496)
#define ASK8B(A, B, C, D, E, F, G, H) ASK(A, 16384) ASK(B, 24576) ASK(C, 49152) ASK(D, 57344) ASK(E, 81920) ASK(F, 90112) ASK(G, 114688) ASK(H, 122880)
#define PACK(K) [v##K] "+&v"(o[K])
#define MASK(K) [m##K] "s"(open[K])
__device__ inline void ask(v4 *o, const char *at, const unsigned *open, bool two) {
  unsigned all;
  if (two)
    asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASK8(0, 1, 2, 3, 4, 5, 6, 7) ASK8B(8, 9, 10, 11, 12, 13, 14, 15)
                 "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
                 : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7), PACK(8),
                   PACK(9), PACK(10), PACK(11), PACK(12), PACK(13), PACK(14), PACK(15)
                 : [at] "v"(at), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4), MASK(5), MASK(6), MASK(7), MASK(8), MASK(9),
                   MASK(10), MASK(11), MASK(12), MASK(13), MASK(14), MASK(15)
                 : "memory", "scc");
  else
    asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASK8(0, 1, 2, 3, 4, 5, 6, 7) "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
                 : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7)
                 : [at] "v"(at), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4), MASK(5), MASK(6), MASK(7)
                 : "memory", "scc");
}
__device__ inline bool gap(v4 v) { return v.x == ~0u || v.y == ~0u || v.z == ~0u || v.w == ~0u; }
__device__ inline v4 sendable(v4 v) {
  return v4{v.x == ~0u ? ~1u : v.x, v.y == ~0u ? ~1u : v.y, v.z == ~0u ? ~1u : v.z, v.w == ~0u ? ~1u : v.w};
}

template <class T> __device__ inline T *use_of(T *uses, int i) { return uses + (size_t)i * 64; }
__device__ inline void leave(unsigned *uses, int g, unsigned use, int split) {
  if (threadIdx.x) return;
  unsigned *left = use_of(uses, MAXR + g);
  if (__hip_atomic_fetch_add(left, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != (unsigned)split) return;
  __hip_atomic_store(left, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(use_of(uses, g), use + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

struct Routes {
  const v4 *rows;
  const f4 *scale;
  const float *weight;
  const int *row, *slot;
  float eps;
  const f4 *squares;
  int parts;
  int marked;
};

#define AT(K) [a##K] "v"(at[K])
#define ASKR(K) "s_and_b32 exec_lo, %[all], %[m" #K "]\n\tglobal_load_b128 %[v" #K "], %[a" #K "], off scope:" HAND "\n\t"
__device__ inline void ask_rows(v4 *o, const v4 *const *at, const unsigned *open) {
  unsigned all;
  asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASKR(0) ASKR(1) ASKR(2) ASKR(3) ASKR(4) ASKR(5) ASKR(6) ASKR(7) ASKR(8) ASKR(9) ASKR(10) ASKR(11)
               "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
               : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7), PACK(8), PACK(9), PACK(10), PACK(11)
               : AT(0), AT(1), AT(2), AT(3), AT(4), AT(5), AT(6), AT(7), AT(8), AT(9), AT(10), AT(11), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4),
                 MASK(5), MASK(6), MASK(7), MASK(8), MASK(9), MASK(10), MASK(11)
               : "memory", "scc");
}
__device__ inline void unwrite(const v4 *p) {
  asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p), "v"(v4{~0u, ~0u, ~0u, ~0u}) : "memory");
}
template <bool ONE = false, class F>
__device__ inline void route_row(const Routes &r, int g, int q, int parts, char *const *buf, long set, int me, v4 *lds, float (*part)[NW], int to, F under_way) {
  const int t = threadIdx.x;
  constexpr int K = 8, B = 4;
  const int n = H / 8 / parts, first = q * n;
  const int mine = g * K + (t & 7);
  int row, slot, weight;
  asm volatile("global_load_b32 %0, %3, off\n\tglobal_load_b32 %1, %4, off\n\tglobal_load_b32 %2, %5, off\n\ts_wait_loadcnt 0x0"
               : "=&v"(row), "=&v"(slot), "=&v"(weight) : "v"(r.row + mine), "v"(r.slot + mine), "v"(r.weight + mine) : "memory");
  int live = __builtin_amdgcn_ballot_w32(row >= 0) & 255;
  under_way();
  float acc[16] = {};
#pragma clang loop unroll(disable)
  while (live) {
    v4 got[3 * B];
    const v4 *at[3 * B];
    bool wanted[3 * B] = {};
    f4 c[B][4];
    float w[B];
    const int count = __builtin_popcount(live);
#pragma unroll
    for (int i = 0; i < 3 * B; i++) { got[i] = v4{0, 0, 0, 0}; at[i] = r.rows; }
#pragma unroll
    for (int i = 0; i < B; i++) {
      if (i >= count) continue;
      const int k = __builtin_ctz(live);
      live &= live - 1;
      const size_t from = __builtin_amdgcn_readlane(row, k);
      const f4 *scale = r.scale + (size_t)__builtin_amdgcn_readlane(slot, k) * (H / 4) + first * 2;
      w[i] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(weight, k));
      if (r.squares && (t & ~31) < n) { at[2 * B + i] = (const v4 *)r.squares + from * 32 + (t & 31); wanted[2 * B + i] = true; }
#pragma unroll
      for (int p = 0; p < 2; p++)
        if (t + p * NT < n) {
          at[2 * i + p] = r.rows + from * (H / 8) + first + t + p * NT;
          wanted[2 * i + p] = true;
          c[i][2 * p] = scale[(t + p * NT) * 2];
          c[i][2 * p + 1] = scale[(t + p * NT) * 2 + 1];
        }
    }
    Deadline wait;
    unsigned open[3 * B];
#pragma unroll
    for (int i = 0; i < 3 * B; i++) open[i] = __builtin_amdgcn_ballot_w32(wanted[i]);
#pragma clang loop unroll(disable)
    for (;;) {
      ask_rows(got, at, open);
      if (!r.marked) break;
      unsigned any = 0;
#pragma unroll
      for (int i = 0; i < 3 * B; i++) {
        open[i] = __builtin_amdgcn_ballot_w32(wanted[i] && gap(got[i]));
        any |= open[i];
      }
      if (!any) break;
      wait.check();
    }
    if (r.marked)
#pragma unroll
      for (int i = 0; i < 2 * B; i++)
        if (wanted[i]) unwrite(at[i]);
    v4 x[B][2];
    f4 sums[B];
#pragma unroll
    for (int i = 0; i < B; i++) {
      x[i][0] = got[2 * i]; x[i][1] = got[2 * i + 1];
      sums[i] = __builtin_bit_cast(f4, got[2 * B + i]);
    }
    float norm[B];
    if (r.squares) {
#pragma unroll
      for (int i = 0; i < B; i++) norm[i] = i < count ? sums[i].x + sums[i].y + sums[i].z + sums[i].w : 0;
#pragma unroll
      for (int i = 0; i < B; i++) norm[i] = __builtin_amdgcn_rsqf(wave_sum(norm[i]) / H + r.eps);
    }
#pragma unroll
    for (int i = 0; i < B; i++) {
      if (i >= count) continue;
      float v[16], sq = 0;
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const unsigned d[4] = {x[i][p].x, x[i][p].y, x[i][p].z, x[i][p].w};
#pragma unroll
        for (int j = 0; j < 4; j++) { v[p * 8 + 2 * j] = lo(d[j]); v[p * 8 + 2 * j + 1] = hi(d[j]); }
      }
      if (!r.squares) {
#pragma unroll
        for (int j = 0; j < 16; j++) sq += v[j] * v[j];
        norm[i] = __builtin_amdgcn_rsqf(row_sum(sq, part[i & 1]) / H + r.eps);
      }
#pragma unroll
      for (int j = 0; j < 16; j++) acc[j] += bf(v[j] * norm[i] * c[i][j >> 2][j & 3]) * w[i];
    }
  }
#pragma unroll
  for (int p = 0; p < 2; p++) {
    unsigned d[4];
#pragma unroll
    for (int j = 0; j < 4; j++) d[j] = pack(acc[p * 8 + 2 * j], acc[p * 8 + 2 * j + 1]);
    if (t + p * NT < n) lds[t + p * NT] = sendable(v4{d[0], d[1], d[2], d[3]});
  }
  lds_to_stores(&lds[t]);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    if (t + p * NT >= n) continue;
#pragma unroll
    for (int d = 0; d < (ONE ? 1 : W); d++)
      __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(buf[ONE ? to : d] + (set + me) * 2 * ROWB + (first + t + p * NT) * 16),
                                                        (li4 *)&lds[t + p * NT], 0, 24);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
}


__device__ __forceinline__ v4 convolved(const v4 *x, const v4 *s, const f4 *ss, size_t g, int o) {
#pragma clang fp contract(off)
  constexpr int L = H / 8, CO = L / 2;
  const unsigned short *co = (const unsigned short *)s + g * 4 * CO + o / 2;
  const bool first = g % 8 == 0;
  const v4 a = x[g * L + o], b = x[(first ? g : g - 1) * L + o];
  const unsigned short c0 = co[0], c1 = co[CO];
  const f4 t0 = ss[o * 2], t1 = ss[o * 2 + 1], u0 = ss[H / 4 + o * 2], u1 = ss[H / 4 + o * 2 + 1];
  const float d0 = lo(c0), d1 = lo(c1);
  const unsigned aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
  const float t[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w}, u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
  unsigned r[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float v = first ? 0.f : (u[2 * k] + d1) * lo(bw[k]), w = first ? 0.f : (u[2 * k + 1] + d1) * hi(bw[k]);
    r[k] = pack(__builtin_fmaf(t[2 * k] + d0, lo(aw[k]), v), __builtin_fmaf(t[2 * k + 1] + d0, hi(aw[k]), w));
  }
  return v4{r[0], r[1], r[2], r[3]};
}
template <int IN, bool RT = false, bool PLAIN = false, bool INBOX = false>
__device__ inline void boundary(const v4 *x, const v4 *s, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout,
                                const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw, const f4 *ss, v4 *next, int me,
                                float eps, int rows, int split,
                                unsigned *gate, int number, const unsigned *before, int before_number,
                                const Routes *routes = nullptr) {
  __shared__ float part[3][NW];
#ifndef REG_SEND
  __shared__ v4 lds[IN * (H / 8)];
#endif
  const int t = threadIdx.x;
  int group = blockIdx.x;
  if (rows > ALL_FIT || (RT && routes->marked)) {
    const int routed = RT ? rows * routes->parts : 0, sent = routed + rows * split;
    group += group < routed ? rows * (1 + split) : group < sent ? rows - routed : -sent;
  }
  const int others = split + (RT ? routes->parts : 0);
  if constexpr (RT) {
    if (group >= rows * (1 + split)) {
      const int j = group - rows * (1 + split), g = j / routes->parts, q = j % routes->parts;
      const unsigned use = *use_of(uses, g);
      char *buf[W];
#pragma unroll
      for (int r = 0; r < W; r++) buf[r] = bufs[r];
      route_row(*routes, g, q, routes->parts, buf, (long)((use & 1) * MAXR + g) * W, me, lds, part, 0, [] __device__() {});
      asm volatile("s_wait_storecnt 0x0" : : : "memory");
      __syncthreads();
      leave(uses, g, use, others);
      return;
    }
  }
  if (group >= rows) {
    const int j = group - rows, g = j / split, q = j % split;
    constexpr int SENT = RT ? 1 : IN;
    const int n = SENT * (H / 8) / split;
    const unsigned use = *use_of(uses, g);
    const long set = (long)((use & 1) * MAXR + g) * W;
    char *buf[W];
#pragma unroll
    for (int r = 0; r < W; r++) buf[r] = bufs[r];
#ifdef REG_SEND
    for (int k = t; k < n; k += NT) {
      const int c = q * n + k, i = RT ? 1 : c / (H / 8), o = c % (H / 8);
      const v4 v = sendable((i ? s : x)[(size_t)g * (H / 8) + o]);
#pragma unroll
      for (int d = 1; d < W; d++) put(buf[(me + d) % W] + ((set + me) * 2 + i) * ROWB + o * 16, v);
    }
#else
    for (int k = t; k < n; k += NT) lds[k] = sendable(convolved(x, s, ss, g, q * n + k));
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if ((t & 31) < 6) asm volatile("ds_or_b32 %0, %1" : : "v"((unsigned)(unsigned long)(li4 *)&lds[t - (t & 31)]), "v"(0) : "memory");
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    lds_to_stores(&lds[t]);
    for (int k = t; k < n; k += NT) {
      const int c = q * n + k, i = RT ? 1 : c / (H / 8), o = c % (H / 8);
      const v4 v = lds[k];
      const bool marker = gap(v);
#pragma unroll
      for (int d = 1; d < W; d++) {
        char *to = buf[(me + d) % W] + ((set + me) * 2 + i) * ROWB + o * 16;
        if (__builtin_expect(marker, 0)) put(to, sendable(v));
        else __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)to, (li4 *)&lds[k], 0, 24);
      }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
#endif
    __syncthreads();
    leave(uses, g, use, others);
    return;
  }
  const int g = group;
  const unsigned use = INBOX ? 0 : *use_of(uses, g);
  const long set = (long)((use & 1) * MAXR + g) * W;
  char *buf[W];
#pragma unroll
  for (int r = 0; r < W; r++) buf[r] = bufs[r];
  const size_t row = (size_t)g * (H / 8);
  v4 own[IN][2];
#pragma unroll
  for (int p = 0; p < 2; p++)
    if constexpr (!RT && !INBOX) own[0][p] = convolved(x, s, ss, g, t + p * NT); else own[0][p] = v4{0, 0, 0, 0};
  if constexpr (IN == 2)
#pragma unroll
    for (int p = 0; p < 2; p++) own[1][p] = s[row + t + p * NT];
#pragma unroll
  for (int i = 0; i < IN; i++)
#pragma unroll
    for (int p = 0; p < 2; p++) own[i][p] = sendable(own[i][p]);
  __shared__ __align__(16) v4 weight[INBOX ? 4 * NT : 1];
  f4 vpw[4], vbc[4], vrc[4], vnw[4], vss[4], vres[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int c = (t + (k >> 1) * NT) * 2 + (k & 1);
    vpw[k] = pw[c]; vbc[k] = bc[c]; vrc[k] = rc[c]; if constexpr (!INBOX) vnw[k] = nw[c];
    else __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&nw[c], (li4 *)&weight[k * NT + t], 0, 0);
    if constexpr (IN == 2) vss[k] = ss[c];
    if constexpr (!INBOX) vres[k] = res[row * 2 + c];
  }
  auto residual = [&](Deadline &wait) __attribute__((always_inline)) {
    if (before && (t & 31) == 0)
      while (tag_load(before + g * 32) != (unsigned)before_number) wait.check();
#pragma unroll
    for (int k = 0; k < 4; k++)
      vres[k] = __builtin_bit_cast(f4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)&res[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)], __ATOMIC_RELAXED, "agent"));
  };
  char *const mine = buf[me] + set * 2 * ROWB + t * 16;
  float a[IN][16];
  v4 in[IN * 8];
#pragma unroll
  for (int k = 0; k < IN * 8; k++) {
    const int i = k / 8, r = k / 2 % 4;
    in[k] = r == me && !(RT && i == 0) && !INBOX ? own[i][k % 2] : v4{~0u, ~0u, ~0u, ~0u};
  }
  Deadline wait;
  bool asked = !INBOX;
  if (INBOX && before) {
    residual(wait);
    asked = true;
  }
  for (;;) {
    unsigned open[IN * 8], any = 0, mine_open = 0;
#pragma unroll
    for (int k = 0; k < IN * 8; k++) {
      open[k] = __builtin_amdgcn_ballot_w32(max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)) == ~0u);
      any |= open[k];
      if (INBOX && k / 2 % 4 == me) mine_open |= open[k];
    }
    if (!asked && !mine_open) {
      residual(wait);
      asked = true;
    }
    if (!any) break;
    wait.check();
    ask(in, mine, open, IN == 2);
  }
  auto empty = [&]() {
    if constexpr (INBOX && IN == 1) {
      const v4 none{~0u, ~0u, ~0u, ~0u};
      asm volatile("global_store_b128 %0, %1, off offset:0 scope:SCOPE_SYS" : : "v"(mine), "v"(none) : "memory");
      asm volatile("global_store_b128 %0, %1, off offset:8192 scope:SCOPE_SYS" : : "v"(mine), "v"(none) : "memory");
      asm volatile("global_store_b128 %0, %1, off offset:32768 scope:SCOPE_SYS" : : "v"(mine), "v"(none) : "memory");
      asm volatile("global_store_b128 %0, %1, off offset:40960 scope:SCOPE_SYS" : : "v"(mine), "v"(none) : "memory");
      asm volatile("global_store_b128 %0, %1, off offset:65536 scope:SCOPE_SYS" : : "v"(mine), "v"(none) : "memory");
      asm volatile("global_store_b128 %0, %1, off offset:73728 scope:SCOPE_SYS" : : "v"(mine), "v"(none) : "memory");
      asm volatile("global_store_b128 %0, %1, off offset:98304 scope:SCOPE_SYS" : : "v"(mine), "v"(none) : "memory");
      asm volatile("global_store_b128 %0, %1, off offset:106496 scope:SCOPE_SYS" : : "v"(mine), "v"(none) : "memory");
      return;
    }
#pragma unroll
    for (int k = 0; k < IN * 8; k++) {
      const int i = k / 8, r = k / 2 % 4;
      if (r != me || (RT && i == 0) || INBOX) put(mine + (r * 2 + i) * ROWB + k % 2 * NT * 16, v4{~0u, ~0u, ~0u, ~0u});
    }
  };
  const bool late = rows <= BESIDE;
  if (!late) empty();
#pragma unroll
  for (int i = 0; i < IN; i++)
#pragma unroll
    for (int p = 0; p < 2; p++) {
      float sum[8];
#pragma unroll
      for (int r = 0; r < W; r++) {
        const v4 v = in[i * 8 + r * 2 + p];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
          sum[2 * k] = r ? sum[2 * k] + lo(w[k]) : lo(w[k]);
          sum[2 * k + 1] = r ? sum[2 * k + 1] + hi(w[k]) : hi(w[k]);
        }
      }
#pragma unroll
      for (int k = 0; k < 8; k++) a[i][p * 8 + k] = bf(sum[k]);
    }
  float *b = a[0];
  if constexpr (IN == 2) {
    float q = 0;
#pragma unroll
    for (int k = 0; k < 16; k++) q += a[1][k] * a[1][k];
    const float rms = __builtin_amdgcn_rsqf(row_sum(q, part[0]) / H + eps);
#pragma unroll
    for (int k = 0; k < 16; k++) b[k] = bf(b[k] + bf(a[1][k] * rms * vss[k >> 2][k & 3]));
  }
  float q = 0;
  if constexpr (PLAIN) {
#pragma unroll
    for (int k = 0; k < 16; k++) {
      b[k] += vres[k >> 2][k & 3];
      q += b[k] * b[k];
    }
  } else {
#pragma unroll
    for (int k = 0; k < 16; k++) q += b[k] * b[k];
    const float rb = __builtin_amdgcn_rsqf(row_sum(q, part[1]) / H + eps);
    q = 0;
#pragma unroll
    for (int k = 0; k < 16; k++) {
      const int f = k >> 2, e = k & 3;
      b[k] = vbc[f][e] * (b[k] * rb * vpw[f][e]) + vrc[f][e] * vres[f][e];
      q += b[k] * b[k];
    }
  }
  float keep[16];
#pragma unroll
  for (int k = 0; k < 16; k++) keep[k] = PLAIN ? bf(b[k]) : b[k];
#pragma unroll
  for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{keep[4 * k], keep[4 * k + 1], keep[4 * k + 2], keep[4 * k + 3]};
  const float rn = __builtin_amdgcn_rsqf(row_sum(q, part[2]) / H + eps);
  if constexpr (INBOX) {
    __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) vnw[k] = __builtin_bit_cast(f4, weight[k * NT + t]);
  }
#pragma unroll
  for (int p = 0; p < 2; p++) {
    unsigned w[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int e = p * 8 + 2 * k;
      w[k] = pack(b[e] * rn * vnw[e >> 2][e & 3], b[e + 1] * rn * vnw[(e + 1) >> 2][(e + 1) & 3]);
    }
    const v4 v{w[0], w[1], w[2], w[3]};
    if (gate)
      asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v) : "memory");
    else
      next[row + t + p * NT] = v;
  }
  if (gate) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (t == 0) tag_store(gate + g * 32, (unsigned)number);
  }
  if (late) empty();
  if constexpr (RT)
    if (routes->marked && t < 256) {
      const int row = routes->row[g * 8 + t / 32];
      if (row >= 0) unwrite((const v4 *)routes->squares + (size_t)row * 32 + t % 32);
    }
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  if (INBOX) {
    meet();
    if (t == 0) tag_store(gate + g * 32 + 1, (unsigned)number);
  } else {
    leave(uses, g, use, others);
  }
}
#define ARGS const v4 *x, const v4 *s, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout, const f4 *pw, \
             const f4 *bc, const f4 *rc, const f4 *nw, const f4 *ss, v4 *next, int me, float eps, int rows, int split, \
             unsigned *gate, int number, int before_number, const unsigned *before
extern "C" __global__ __launch_bounds__(NT) void boundary_plain(ARGS) {
  boundary<1, false, true>(x, s, bufs, uses, res, rout, pw, bc, rc, nw, ss, next, me, eps, rows, split, gate, number, before, before_number);
}
CODE_END
"""
)

_ENTER = (
    COMMON
    + r"""
#ifndef BULK
#define BULK 8
#endif
constexpr int NT = 256, NW = NT / 32, KS = 2048, KC = KS / NW, ST = KC / 32;
constexpr int ROWS = PART_ROWS;
constexpr int BATCH = 36;
constexpr int PITCH = KC * 2 / 16 + 1;
constexpr int SLOTS = 4, ROOM = SLOTS * 16 * PITCH;
__device__ inline void lds_meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
#define APART() __builtin_amdgcn_sched_barrier(0)
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0)
constexpr int TILE = 16 * PITCH, HALF = ST / 2;
__device__ __forceinline__ void take(b16 (&x)[HALF], const i4 *tile, int half) {
  const int l = threadIdx.x % 32;
  const i4 *at = &tile[l % 16 * PITCH + half * HALF * 4 + l / 16 * 2];
#pragma unroll
  for (int s = 0; s < HALF; s++) x[s] = __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[s * 4]), __builtin_bit_cast(b8, at[s * 4 + 1])});
}
template <int CT> __device__ __forceinline__ void add(f8 (&acc)[CT], const b16 (&w)[CT][ST], const b16 (&x)[HALF], int half) {
  APART();
#pragma unroll
  for (int s = 0; s < HALF; s++)
#pragma unroll
    for (int c = 0; c < CT; c++) acc[c] = MMA(w[c][half * HALF + s], x[s], acc[c]);
#pragma unroll
  for (int c = 0; c < CT; c++) asm volatile("" : "+v"(acc[c]));
  APART();
}
template <int CT> __device__ __forceinline__ void put(i4 *to, const f8 (&acc)[CT]) {
  const int l = threadIdx.x % 32;
  f4 *at = (f4 *)&to[l % 16 * (CT * 4 + 1) + l / 16 * 2];
#pragma unroll
  for (int c = 0; c < CT; c++) at[c * 4] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]}, at[c * 4 + 1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
}
__device__ __forceinline__ f4 pairs(f4 (&s)[NW]) {
#pragma unroll
  for (int n = NW / 2; n; n >>= 1)
#pragma unroll
    for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
  return s[0];
}

constexpr int AHEAD = 3, ROWS_ROOM = NW * AHEAD * TILE;
template <int CT> constexpr int SUMS_ROOM = NW * 16 * (CT * 4 + 1);
template <int CT, bool MARKED, class F> __device__ __forceinline__ void row_tiles(i4 *room, const b16 (&w)[CT][ST], const char *slice, long row_bytes, int rows, F finish) {
  const int l = threadIdx.x % 32, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), n = (rows + 15) / 16;
  i4 *const mine = room + wv * AHEAD * TILE;
  auto sums = [&](int i) { return room + ROWS_ROOM + (i & 1) * SUMS_ROOM<CT>; };
  auto tile = [&](int i) { return (const i4 *)mine + i % AHEAD * TILE; };
  auto load = [&](int i) {
    const char *row = slice + (size_t)i * 16 * row_bytes;
    const int left = rows - i * 16;
#pragma unroll
    for (int half = 0; half < 16; half += 8) {
      li4 *to[8];
#pragma unroll
      for (int r = 0; r < 8; r++) to[r] = (li4 *)&mine[i % AHEAD * TILE + (half + r) * PITCH + l];
      asm volatile("" : "+v"(to[0]), "+v"(to[1]), "+v"(to[2]), "+v"(to[3]), "+v"(to[4]), "+v"(to[5]), "+v"(to[6]), "+v"(to[7]));
#pragma unroll
      for (int r = 0; r < 8; r++) {
        asm volatile("" : "+s"(row));
        __builtin_amdgcn_global_load_async_to_lds_b128(&((gi4 *)row)[(unsigned)l], to[r], 0, BULK);
        if (half + r + 1 < left) row += row_bytes;
      }
    }
  };
  auto arrived = [&](int i) {
    const int behind = n - 1 - i;
    if (behind >= 2) __builtin_amdgcn_s_wait_asynccnt(32);
    else if (behind == 1) __builtin_amdgcn_s_wait_asynccnt(16);
    else __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
  };
  Deadline wait;
  auto operands = [&](b16 (&x)[HALF], int i, int half) __attribute__((always_inline)) {
    take(x, tile(i), half);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if constexpr (MARKED)
#pragma clang loop unroll(disable)
      for (;;) {
        unsigned top = 0;
#pragma unroll
        for (int s = 0; s < HALF; s++) {
          const U4 v = __builtin_bit_cast(U4, x[s]);
#pragma unroll
          for (int e = 0; e < 4; e++) top = max(top, max(v.a[e], v.b[e]));
        }
        if (!__ballot(top == MARK)) break;
        wait.check();
        load(i);
        __builtin_amdgcn_s_wait_asynccnt(0);
        asm volatile("" : : : "memory");
        take(x, tile(i), half);
        asm volatile("s_wait_dscnt 0x0" : : : "memory");
      }
  };
#pragma clang loop unroll(disable)
  for (int i = 0; i < AHEAD && i < n; i++) load(i);
  b16 x[2][HALF];
  arrived(0);
  operands(x[0], 0, 0), operands(x[1], 0, 1);
  if (AHEAD < n) load(AHEAD);
#pragma clang loop unroll(disable)
  for (int i = 0; i < n; i++) {
    f8 acc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) acc[c] = f8{};
    const bool more = i + 1 < n;
    add<CT>(acc, w, x[0], 0);
    if (more) arrived(i + 1), operands(x[0], i + 1, 0);
    add<CT>(acc, w, x[1], 1);
    if (more) operands(x[1], i + 1, 1);
    if (i) __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" : : : "memory");
    put<CT>(sums(i) + wv * (16 * (CT * 4 + 1)), acc);
    if (i) finish(i - 1, (const i4 *)sums(i - 1));
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (i + 1 + AHEAD < n) load(i + 1 + AHEAD);
    __builtin_amdgcn_s_barrier_signal(-1);
  }
  __builtin_amdgcn_s_barrier_wait(-1);
  asm volatile("" : : : "memory");
  finish(n - 1, (const i4 *)sums(n - 1));
}
template <int CT> __device__ __forceinline__ void waves_of(f4 (&s)[NW], const i4 *sums, int row, int piece) {
#pragma unroll
  for (int v = 0; v < NW; v++) s[v] = __builtin_bit_cast(f4, sums[(v * 16 + row) * (CT * 4 + 1) + piece]);
}

template <int CT, class C> __device__ inline void load_columns(C column, long row, i4 *mine, b16 (&b)[CT][ST]) {
  static_assert(CT <= 4);
  const int l = threadIdx.x % 32;
#pragma unroll
  for (int c = 0; c < CT; c++) {
    const char *from = column(c);
#pragma unroll
    for (int i = 0; i < 16; i++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(from + i * row + l * 16), (li4 *)&mine[(c * 16 + i) * PITCH + l], 0, 0);
  }
#pragma unroll
  for (int c = 0; c < CT; c++) {
    if (CT - c == 4) __builtin_amdgcn_s_wait_asynccnt(48);
    else if (CT - c == 3) __builtin_amdgcn_s_wait_asynccnt(32);
    else if (CT - c == 2) __builtin_amdgcn_s_wait_asynccnt(16);
    else __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
    b16 half[HALF];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      take(half, mine + c * TILE, k);
#pragma unroll
      for (int s = 0; s < HALF; s++) b[c][k * HALF + s] = half[s];
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
  }
}
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline u4 get16(const char *p) { return __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)p, __ATOMIC_RELAXED, "agent")); }

struct EnterManyArgs { const char *x, *w; const f4 *table; char *y, *coefs, *parts; unsigned *mail, *tags; const unsigned *gate; int number, rows, need, of_block, of_row, of_tap; };
KERNEL void enter_many(EnterManyArgs p) {
  PREFETCH_CODE(code_end);
  constexpr int CT = 4, K = 8192, MOST = 128, LDS = ROWS_ROOM + 2 * SUMS_ROOM<CT>;
  static_assert(LDS >= NW * CT * TILE);
  __shared__ i4 room[LDS];
  __shared__ f4 coef[MOST / 4][16];
  const int t = threadIdx.x, l = t % 32, q = l % 16, wv = __builtin_amdgcn_readfirstlane(t / 32);
  const int id = by_chiplet(blockIdx.x), part = id % 4, block = id / 4, rows = p.rows, each = (rows + 3) / 4;
  const size_t k0 = part * KS + wv * KC;
  b16 w[CT][ST];
  load_columns<CT>([&](int c) { return p.w + ((size_t)(c * 512 + block * 16) * K + k0) * 2; }, K * 2, &room[wv * CT * TILE], w);
  lds_meet();
  if (p.gate) {
    if (t < rows) {
      Deadline wait;
#pragma clang loop unroll(disable)
      while (tag_load(p.gate + t * 32) != (unsigned)p.need) wait.check();
    }
    lds_meet();
  }
  auto sums_of = [&](int k, int row, int piece) { return p.parts + ((size_t)(block * 4 + k) * MOST + row) * 256 + piece * 16; };
  const int two = wv * 2 + l / 16;
  row_tiles<CT, false>(room, w, p.x + k0 * 2, K * 2, rows, [&](int i, const i4 *sums) __attribute__((always_inline)) {
    f4 s[NW];
    waves_of<CT>(s, sums, two, q);
    const f4 sum = pairs(s);
    if (i * 16 + two < rows) asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(sums_of(part, i * 16 + two, q)), "v"(sum) : "memory");
  });
  const int u = t % 32, mine = part * each;
  const char *const own = p.x + (size_t)block * 512 + u * 16;
  constexpr int LAPS = MOST / 4 * 32 / NT;
  u4 a[LAPS], b[LAPS];
#pragma unroll
  for (int i = 0; i < LAPS; i++) {
    const int row = min(mine + i * 8 + t / 32, rows - 1);
    a[i] = get16(own + (size_t)row * (K * 2)), b[i] = get16(own + (size_t)(row % 8 ? row - 1 : row) * (K * 2));
  }
  const f4 *const at = p.table + block * 64 + u * 2;
  const f4 t0 = at[0], t1 = at[1], u0 = at[K / 4], u1 = at[K / 4 + 1];
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  lds_meet();
  if (t == 0) tag_store(p.mail + id * 32, p.number);
  if (t < 4) {
    Deadline wait;
#pragma clang loop unroll(disable)
    while (tag_load(p.mail + (block * 4 + t) * 32) != (unsigned)p.number) wait.check();
  }
  lds_meet();
  f4 v[2][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int k = 0; k < 4; k++) v[i][k] = __builtin_bit_cast(f4, get16(sums_of(k, min(mine + i * 16 + t / 16, rows - 1), t % 16)));
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const f4 s = (v[i][0] + v[i][1]) + (v[i][2] + v[i][3]);
    coef[i * 16 + t / 16][t % 16] = f4{bf(s.x), bf(s.y), bf(s.z), bf(s.w)};
  }
  lds_meet();
  float c0[LAPS], c1[LAPS];
#pragma unroll
  for (int i = 0; i < LAPS; i++) {
    const float *c = (const float *)coef[i * 8 + t / 32] + u / 2;
    c0[i] = c[0], c1[i] = c[16];
  }
  const float base[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w}, prev[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int i = 0; i < LAPS; i++) {
    const int row = mine + i * 8 + t / 32;
    const float back = row % 8 ? 1.f : 0.f;
    u4 out;
#pragma unroll
    for (int e = 0; e < 4; e++)
      out[e] = pack((base[2 * e] + c0[i]) * lo(a[i][e]) + back * (prev[2 * e] + c1[i]) * lo(b[i][e]), (base[2 * e + 1] + c0[i]) * hi(a[i][e]) + back * (prev[2 * e + 1] + c1[i]) * hi(b[i][e]));
    if (row < min(mine + each, rows)) asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p.y + (size_t)row * (K * 2) + block * 512 + u * 16), "v"(out) : "memory");
  }
  if (const int row = mine + t / 4; t < each * 4 && row < rows) {
    const float *c = (const float *)coef[t / 4] + 32 + t % 4 * 8;
    const u4 out{pack(c[0], c[1]), pack(c[2], c[3]), pack(c[4], c[5]), pack(c[6], c[7])};
    asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p.coefs + (size_t)block * p.of_block + (size_t)row * p.of_row + t % 4 / 2 * p.of_tap + t % 2 * 16), "v"(out) : "memory");
  }
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  lds_meet();
  if (t == 0) tag_store(p.tags + id * 32, p.number);
}
CODE_END
"""
)

_FORMS = {"gated": (7, 8192, True), "down": (4, 7168, False)}
_TILES = (5, 6, 7, 8)
_PARTS, _TILE_GROUPS, _TILE_THREADS = 4, 256, 128
_FEED_FORWARD = (
    COMMON
    + r"""
__device__ inline void lds_to_stores(void *word) {
  asm volatile("s_wait_asynccnt 0x0\n\ts_wait_tensorcnt 0x0\n\ts_wait_dscnt 0x0" : : : "memory");
  if (threadIdx.x % 32 < 6) asm volatile("ds_or_b32 %0, %1" : : "v"(__builtin_amdgcn_readfirstlane((unsigned)(unsigned long)(__attribute__((address_space(3))) int *)word)), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
constexpr int NT = 256, NW = 8, H = 8192, INNER = 7168, MAXR = 64, STRIPS = 128, BLOCK = 8;
constexpr int KS = 128, ST = KS / 32, PITCH = KS * 2 / 16 + 1;
__device__ inline int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ inline void meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline float bf(float f) { return (float)(__bf16)f; }
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0)
__device__ __forceinline__ b16 operand(const i4 *tile, int s) {
  const int l = threadIdx.x % 32;
  const i4 *at = &tile[l % 16 * PITCH + s * 4 + l / 16 * 2];
  return __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[0]), __builtin_bit_cast(b8, at[1])});
}
typedef int v4s __attribute__((vector_size(16)));
typedef int v8s __attribute__((vector_size(32)));
template <bool ONCE = true> __device__ __forceinline__ void move_rows(const char *from, const i4 *to, int rows, int pitch) {
  static_assert(PITCH == 17);
  const unsigned long long at = (unsigned long long)from;
  const v4s where = {1, uni((int)(unsigned long)(const li4 *)to), uni((int)at), uni((int)((unsigned)(at >> 32) | 1u << 31))};
  const v8s shape = {3 << 25 | 5 << 22 | 1 << 20, 256 << 16, rows << 16, 256 << 16, rows, pitch, 0, 0};
  if constexpr (ONCE) asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 th:TH_LOAD_NT\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
  else asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
#define MOVES_LEFT(N) do { constexpr int n_ = N; asm volatile("s_wait_tensorcnt %0" : : "n"(n_) : "memory"); } while (0)
#define APART() __builtin_amdgcn_sched_barrier(0)
template <int N> struct Int { static constexpr int value = N; };
constexpr int WV = 4, TT = 128;
struct TileArgs { const char *x, *w; char *y, *parts; unsigned *mail; int rows, columns, number; };
template <bool STORE> __device__ __forceinline__ void move_lines(const char *at, const i4 *here, int bytes, int room, int rows) {
  const unsigned long long a = (unsigned long long)at;
  const v4s where = {1, uni((int)(unsigned long)(const li4 *)here), uni((int)a), uni((int)((unsigned)(a >> 32) | 2u << 30))};
  const v8s shape = {0, uni(bytes << 16), (int)0xffff0000, uni((int)(0x7fffu | (unsigned)room << 16)), uni(rows), uni(bytes), 0, 0};
  if constexpr (STORE) asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_store_from_lds %0, %1 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
  else asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
template <int CT, int RT, int K, int PARTS, bool SILU> __device__ inline void tile(const TileArgs &p) {
  constexpr int KG = K / PARTS, STEPS = KG / KS, R = 2 * RT * 16, C = 2 * CT * 16, XU = RT * 16 * PITCH, WU_ = CT * 16 * PITCH, STEP = 2 * (XU + WU_);
  constexpr int SP = C / 4 + 1, SHARE = R / PARTS, OUT = SILU ? C / 2 : C, SUMS = PARTS * SHARE * SP;
  static_assert(KG % KS == 0 && K % PARTS == 0 && SHARE % BLOCK == 0);
  constexpr int ROOM = 2 * STEP > SUMS ? 2 * STEP : SUMS;
  static_assert(ROOM * 16 <= 320 * 1024);
  __shared__ __align__(16) i4 room[ROOM];
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, wv = uni(t / 32), rh = wv & 1, ch = wv >> 1;
  const int id = uni(eights_by_half(blockIdx.x)), part = id % PARTS, block = id / PARTS, rows = p.rows;
  const long k0 = (long)part * KG * 2;
  const int turn = uni(block) % STEPS;
  const bool of_rows = wv == 0 || wv == 3;
  const int half = wv >> 1;
  const int first = SILU ? block * OUT : block * C + half * CT * 16;
  const char *const from = of_rows ? p.x + (size_t)half * RT * 16 * (K * 2) : p.w + (size_t)(SILU ? half * p.columns + block * OUT : first) * (K * 2);
  const int lines = uni(of_rows ? max(min(rows - half * RT * 16, RT * 16), 1) : CT * 16);
  i4 *const to = room + (of_rows ? half * XU : 2 * XU + half * WU_);
  auto load = [&](int j) __attribute__((always_inline)) {
    const int k = j + turn;
    const char *at = from + k0 + (k >= STEPS ? k - STEPS : k) * (KS * 2);
    if (of_rows) move_rows<false>(at, to + (j & 1) * STEP, lines, K * 2); else move_rows<true>(at, to + (j & 1) * STEP, lines, K * 2);
  };
  const i4 *const my_rows = room + rh * XU, *const my_columns = room + 2 * XU + ch * WU_;
  load(0), load(1);
  f8 acc[RT][CT];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int c = 0; c < CT; c++) acc[r][c] = f8{};
  b16 a[4][CT], b[4][RT];
  auto take = [&](auto which, int j) __attribute__((always_inline)) {
    constexpr int S = decltype(which)::value;
    const i4 *const x = my_rows + (j & 1) * STEP, *const w = my_columns + (j & 1) * STEP;
    APART();
#pragma unroll
    for (int r = 0; r < RT; r++) b[S][r] = operand(x + r * 16 * PITCH, S);
#pragma unroll
    for (int c = 0; c < CT; c++) a[S][c] = operand(w + c * 16 * PITCH, S);
    APART();
  };
  auto products = [&](auto which) __attribute__((always_inline)) {
    constexpr int S = decltype(which)::value;
    APART();
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int c = 0; c < CT; c++) acc[r][c] = MMA(a[S][c], b[S][r], acc[r][c]);
    APART();
  };
  MOVES_LEFT(1);
  __builtin_amdgcn_s_barrier_signal(-1);
  __builtin_amdgcn_s_barrier_wait(-1);
  asm volatile("" : : : "memory");
  take(Int<0>{}, 0), take(Int<1>{}, 0);
#pragma clang loop unroll(disable)
  for (int j = 0; j < STEPS; j++) {
    take(Int<2>{}, j), products(Int<0>{});
    take(Int<3>{}, j), products(Int<1>{});
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    MOVES_LEFT(0);
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" : : : "memory");
    if (j + 2 < STEPS) load(j + 2);
    if (j + 1 < STEPS) take(Int<0>{}, j + 1);
    products(Int<2>{});
    if (j + 1 < STEPS) take(Int<1>{}, j + 1);
    products(Int<3>{});
  }
  auto place = [&](int r) __attribute__((always_inline)) { const int req = r / 8; return (req % PARTS * SHARE + req / PARTS * 8 + r % 8) * SP; };
#pragma unroll
  for (int r = 0; r < RT; r++) {
    f4 *const at = (f4 *)room + place(rh * RT * 16 + r * 16 + q) + ch * CT * 4 + h * 2;
#pragma unroll
    for (int c = 0; c < CT; c++) at[c * 4] = f4{acc[r][c][0], acc[r][c][1], acc[r][c][2], acc[r][c][3]}, at[c * 4 + 1] = f4{acc[r][c][4], acc[r][c][5], acc[r][c][6], acc[r][c][7]};
  }
  meet();
  constexpr int MINE = SHARE / WV;
  static_assert(MINE * WV == SHARE);
  constexpr size_t REGION = (size_t)SHARE * C * 4;
  auto region = [&](int a_, int b_) __attribute__((always_inline)) { return p.parts + ((size_t)(block * PARTS + a_) * PARTS + b_) * REGION; };
  auto exchange = [&](auto store) __attribute__((always_inline)) {
#pragma unroll
    for (int o = 1; o < PARTS; o++) {
      const int other = (part + o) % PARTS;
      char *const at = decltype(store)::value ? region(part, other) : region(other, part);
      move_lines<decltype(store)::value>(at + wv * MINE * C * 4, room + (other * SHARE + wv * MINE) * SP, C * 4, SP * 16, MINE);
    }
    MOVES_LEFT(0);
  };
  lds_to_stores(room + wv);
  exchange(Int<1>{});
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (t < PARTS && t != part) tag_store(p.mail + (block * PARTS + t) * 32 + part, p.number);
  if (t < PARTS && t != part) {
    Deadline wait;
#pragma clang loop unroll(disable)
    while (tag_load(p.mail + (block * PARTS + part) * 32 + t) != (unsigned)p.number) wait.check();
  }
  meet();
  exchange(Int<0>{});
  asm volatile("" : : : "memory");
  meet();
  auto whole = [&](int row, int piece) __attribute__((always_inline)) {
    f4 s[PARTS];
#pragma unroll
    for (int o = 0; o < PARTS; o++) s[o] = ((const f4 *)room)[(o * SHARE + row) * SP + piece];
#pragma unroll
    for (int m = PARTS / 2; m; m >>= 1)
#pragma unroll
      for (int i = 0; i < m; i++) s[i] = s[2 * i] + s[2 * i + 1];
    return s[0];
  };
  constexpr int SHOWN = OUT / 4, TURNS = (SHARE * SHOWN + TT - 1) / TT;
#pragma clang loop unroll(disable)
  for (int i = 0; i < TURNS; i++) {
    const int n = i * TT + t, at = n / SHOWN, piece = n % SHOWN, row = (at / 8 * PARTS + part) * 8 + at % 8;
    if (at >= SHARE || row >= rows) continue;
    const f4 v = whole(at, piece);
    float f[4];
    if constexpr (SILU) {
      const f4 u = whole(at, SHOWN + piece);
#pragma unroll
      for (int e = 0; e < 4; e++) { const float s = bf(v[e]); f[e] = bf(s / (1.f + __builtin_amdgcn_exp2f(-s * 1.44269504088896341f))) * bf(u[e]); }
    } else
#pragma unroll
      for (int e = 0; e < 4; e++) f[e] = v[e];
    *(u2 *)(p.y + (size_t)row * (p.columns * 2) + (block * OUT + piece * 4) * 2) = u2{pack(f[0], f[1]), pack(f[2], f[3])};
  }
}
"""
    + "".join(
        'extern "C" __global__ __launch_bounds__(TT) __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1)))\n'
        "void %s_%d(const char *x, const char *w, char *y, char *parts, unsigned *mail, int rows, int columns, int number) "
        "{ tile<%d, %d, %d, %d, %s>(TileArgs{x, w, y, parts, mail, rows, columns, number}); }\n"
        % (name, r, c, r, k, _PARTS, str(silu).lower())
        for name, (c, k, silu) in _FORMS.items()
        for r in _TILES
    )
    + "CODE_END\n"
)


@functools.cache
def _function(source: str, name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(source)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def _launch(
    source: str,
    name: str,
    args: bytes,
    groups: int,
    threads: int,
    device: torch.device,
    beside: bool = False,
) -> None:
    """``beside``: no barrier in front of the launch."""
    assert len(args) % 8 == 0
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (groups * threads, 1, 1, threads, 1, 1)
    fn, params = _function(source, name, device.index), ctypes.addressof(extra)
    _check(
        _launcher()(fn, *grid, 0, stream, None, params, None, None, int(beside)), name
    )


def _mailboxes(size: int, rank: int, cpu_group, device) -> torch.Tensor:
    """Every rank's address of a block of ``size`` bytes, uncached and all ones (collective)."""
    hip, ptr = _hip(), ctypes.c_void_p()
    _check(
        hip.hipExtMallocWithFlags(ctypes.byref(ptr), size, _UNCACHED),
        "mailbox allocation",
    )
    _check(hip.hipMemsetD32(ptr, -1, size // 4), "mailbox reset")
    torch.cuda.synchronize(device)
    handle, handles = _IpcHandle(), [None] * WORLD
    _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "IPC handle")
    raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
    dist.all_gather_object(handles, raw, group=cpu_group)
    found = []
    for r, theirs in enumerate(handles):
        p = ctypes.c_void_p(ptr.value)
        if r != rank:
            peer = _IpcHandle.from_buffer_copy(theirs)
            _check(hip.hipIpcOpenMemHandle(ctypes.byref(p), peer, 1), "IPC open")
        found.append(p.value)
    return torch.tensor(found, dtype=torch.int64, device=device)


class Boundary:
    """The mailboxes of one rank, created collectively. ``gates``: [2, 32 * MAX_ROWS] int32, zero at the start of a step."""

    def __init__(
        self, rank: int, cpu_group, device: torch.device, gates: torch.Tensor
    ) -> None:
        assert dist.get_world_size(cpu_group) == WORLD
        self.rank, self.device, self.gates = rank, device, gates
        self.bufs = _mailboxes(_DATA_B, rank, cpu_group, device)
        self.uses = torch.zeros(2 * MAX_ROWS * 64, dtype=torch.int32, device=device)
        self._number = 0
        self._gated: tuple | None = None
        self._held: tuple = ()
        _function(_BOUNDARY, "boundary_plain", device.index)
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def new_step(self) -> None:
        self._gated = None

    def gate(self, x: torch.Tensor) -> tuple[int, int]:
        """The tags (address, number) by which a kernel beside this one knows the rows of ``x``, or zeros."""
        if self._gated is None or x.data_ptr() != self._gated[0]:
            return 0, 0
        return self._gated[1:]

    def __call__(
        self,
        branch: torch.Tensor,
        coefs: torch.Tensor,
        table: torch.Tensor,
        residual: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        edge: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``branch``: this rank's partial rows; ``coefs`` [rows, 2 * 2 * 512]: the coefficients, of which the second half is
        for the output convolution; ``table`` [2, H] its base kernel. (residual, normed next input)."""
        m = branch.shape[0]
        assert 0 < m <= MAX_ROWS and m % BLOCK == 0
        assert branch.shape == residual.shape == (m, H)
        assert coefs.shape == (m, 4 * _GROUPS) and table.shape == (2, H)
        assert branch.dtype == coefs.dtype == torch.bfloat16
        assert residual.dtype == table.dtype == next_weight.dtype == torch.float32
        assert all(t.is_contiguous() for t in (branch, coefs, table, residual))
        residual_out, next_input = torch.empty_like(residual), torch.empty_like(branch)
        self._held = (branch, coefs, residual, residual_out)
        self._number = self._number % 0x7FFFFFFF + 1
        self._gated = (
            next_input.data_ptr(),
            self.gates[edge].data_ptr(),
            self._number,
        )
        split = min(
            _BESIDE_SPLIT if m <= _BESIDE_ROWS else _MAX_SPLIT,
            1 << max(0, max(0, _NUM_CUS // m - 1).bit_length() - 1),
        )
        w = next_weight
        tensors = (branch, coefs, self.bufs, self.uses, residual, residual_out)
        tensors += (w, w, w, w, table, next_input)
        pointers = [t.data_ptr() for t in tensors]
        pointers[1] += 2 * _GROUPS * 2
        numbers = (self.rank, eps, m, split, *self._gated[1:], 0, 0)
        args = struct.pack("<12QifiiQ2iQ", *pointers, *numbers)
        _launch(_BOUNDARY, "boundary_plain", args, m * (1 + split), 512, self.device)
        return residual_out, next_input


class Enter:
    """``(x convolved, coefficients [rows, 2048])``. ``tags``: [2, 32 * GROUPS] int32, zero at the start of a step."""

    GROUPS, EACH = 128, 128
    MAX_ROWS = 3 * EACH

    def __init__(
        self, boundary: Boundary, device: torch.device, tags: torch.Tensor
    ) -> None:
        self.boundary, self.device = boundary, device
        self.mail, self.tags = tags
        new = functools.partial(torch.zeros, device=device)
        self.x = new(self.MAX_ROWS, H, dtype=torch.bfloat16)
        self.coefs = new(2, self.MAX_ROWS, 4 * _GROUPS, dtype=torch.bfloat16)
        shape = self.MAX_ROWS // self.EACH, self.GROUPS, self.EACH, 64
        self.parts = new(*shape, dtype=torch.float32)
        self.numbers, self.turn, self._held = itertools.count(1), 0, ()
        _function(_ENTER, "enter_many", device.index)

    def __call__(
        self, x: torch.Tensor, project: torch.Tensor, table: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``project`` [2048, H]: the coefficients' matrix, ``table`` [2, H] the input convolution's base kernel."""
        rows = x.shape[0]
        assert 0 < rows <= self.MAX_ROWS and rows % BLOCK == 0
        assert x.is_contiguous() and x.dtype == project.dtype == torch.bfloat16
        assert project.shape == (4 * _GROUPS, H) and project.is_contiguous()
        assert table.shape == (2, H) and table.dtype == torch.float32
        gate, need = self.boundary.gate(x)
        self._held, self.turn = (x,), 1 - self.turn
        coefs = self.coefs[self.turn][:rows]
        each = -(-rows // (BLOCK * -(-rows // self.EACH))) * BLOCK
        for i, first in enumerate(range(0, rows, each)):
            n = min(each, rows - first)
            pointers = (
                x.data_ptr() + first * _ROW_B,
                project.data_ptr(),
                table.data_ptr(),
                self.x.data_ptr() + first * _ROW_B,
                coefs.data_ptr() + first * 8 * _GROUPS + 4 * _GROUPS,
                self.parts[i].data_ptr(),
                self.mail.data_ptr() + i * 4,
                self.tags.data_ptr() + i * 4,
                gate + first * 128 if gate else 0,
            )
            steps = 32, 8 * _GROUPS, 2 * _GROUPS
            args = struct.pack("<9Q6i", *pointers, next(self.numbers), n, need, *steps)
            _launch(
                *(_ENTER, "enter_many", args, self.GROUPS, 256, self.device),
                beside=bool(gate) or i > 0,
            )
        return self.x[:rows], coefs


class FeedForward:
    """Both launches and the memory that they share. ``mail``: [32 * 256] int32, zero at the start of a step."""

    FIRST_ROWS, MAX_ROWS = 129, 256

    def __init__(self, device: torch.device, mail: torch.Tensor) -> None:
        self.device, self.mail, self.number = device, mail, 0
        columns = 32 * max(tiles for tiles, _, _ in _FORMS.values())
        size = _TILE_GROUPS * _PARTS * (self.MAX_ROWS // _PARTS) * columns
        self.parts = torch.empty(size, dtype=torch.float32, device=device)
        self._held: tuple = ()
        for name in _FORMS:
            for r in _TILES:
                _function(_FEED_FORWARD, f"{name}_{r}", device.index)

    @staticmethod
    def takes(gate_up: torch.Tensor, down: torch.Tensor) -> bool:
        return all(
            w.dtype == torch.bfloat16
            and w.is_contiguous()
            and tuple(w.shape) == (_TILE_GROUPS // _PARTS * tiles * 32, inputs)
            for w, (tiles, inputs, _) in zip((gate_up, down), _FORMS.values())
        )

    def serves(self, rows: int) -> bool:
        return self.FIRST_ROWS <= rows <= self.MAX_ROWS and rows % BLOCK == 0

    def __call__(self, form: str, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """``"gated"``: SiLU(x @ w[:7168].T) * (x @ w[7168:].T); ``"down"``: x @ w.T; BF16 [rows, N]."""
        _, inputs, silu = _FORMS[form]
        rows, columns = x.shape[0], w.shape[0] // (2 if silu else 1)
        assert self.serves(rows) and x.shape[1] == w.shape[1] == inputs
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        y = torch.empty(rows, columns, dtype=torch.bfloat16, device=x.device)
        self.number += 1
        pointers = (t.data_ptr() for t in (x, w, y, self.parts, self.mail))
        args = struct.pack("<5Q3i4x", *pointers, rows, columns, self.number)
        tile = next(r for r in _TILES if rows <= r * 32)
        _launch(
            *(_FEED_FORWARD, f"{form}_{tile}", args),
            *(_TILE_GROUPS, _TILE_THREADS, self.device),
        )
        self._held = (x, y)
        return y
