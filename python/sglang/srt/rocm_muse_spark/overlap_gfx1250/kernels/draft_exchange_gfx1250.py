# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/draft_exchange_gfx1250 and
# vllm/models/ergo/amd/ops/boundary_gfx1250); edits are marked "sglang:".
"""Exchange behind each half of a DFlash2 block and the block's convolutions over the rows of a
request."""

import ctypes
import functools
import struct

import torch
import torch.distributed as dist

from .draft_runtime import clear_tags, tag_set
from .hip import _check, _hip, compile_hip
from .peers import map_peers
from .rocm_code_fetch_gfx1250 import CODE_FETCH
from .shared_text_gfx1250 import TAGS, WORDS

H = 8192
WORLD = 4
BLOCK = 8
TAPS = 2
CHANNELS = 16
MAX_ROWS = 512
INBOX_ROWS = 128
NUM_CUS, MAX_SPLIT = 256, 16
BESIDE_ROWS, BESIDE_SPLIT = 32, 4
_GROUPS = H // CHANNELS
_ROW_B = H * 2
_DATA_B = 2 * MAX_ROWS * WORLD * 2 * _ROW_B


_SOURCE = (
    CODE_FETCH
    + r"""
#include <hip/hip_runtime.h>
"""
    + TAGS
    + r"""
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
"""
    + WORDS
    + r"""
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
extern "C" __global__ __launch_bounds__(NT) void convolve(const v4 *x, const v4 *s, const f4 *ss, v4 *y) {
  const int t = threadIdx.x;
  const size_t g = blockIdx.x;
#pragma unroll
  for (int p = 0; p < 2; p++) y[g * (H / 8) + t + p * NT] = convolved(x, s, ss, g, t + p * NT);
}
// PLAIN: a pre-norm block's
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
  if (!INBOX) {  // the groups that send start first: those that wait for the other GPUs' rows must never keep them out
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
      vres[k] = LOAD_FOUR(f4, &res[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)], "agent");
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
extern "C" __global__ __launch_bounds__(NT) void boundary_plain_in(ARGS) {
  boundary<1, false, true, true>(x, s, bufs, uses, res, rout, pw, bc, rc, nw, ss, next, me, eps, rows, split, gate, number, before, before_number);
}
CODE_END
"""
)

_EMBED = r"""
#include <hip/hip_runtime.h>
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef __bf16 b2 __attribute__((vector_size(4)));
constexpr int H = 8192, NT = 512, NW = 16;
__device__ inline float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
__device__ inline unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b}); }
struct Fill { char *to; long bytes; };
struct Args { const int *ids; const v4 *const *shards; const f4 *weight; f4 *residual; v4 *out; const v4 *kept; int kept_id, rows, ranks; float eps; int count, fills; Fill fill[4]; unsigned *tags; long number; };
constexpr long PIECE = 256 * 1024;
__device__ inline void clear_piece(long g) {
  const auto *const a = (const __attribute__((address_space(4))) Args *)__builtin_amdgcn_kernarg_segment_ptr();
  int i = 0;
#pragma clang loop unroll(disable)
  for (; i < a->fills; i++) {
    const long n = (a->fill[i].bytes + PIECE - 1) / PIECE;
    if (g < n) break;
    g -= n;
  }
  if (i >= a->fills) return;
  char *const to = a->fill[i].to + g * PIECE;
  const long end = min(a->fill[i].bytes - g * PIECE, PIECE);
#pragma clang loop unroll_count(4)
  for (long at = threadIdx.x * 16; at < end; at += NT * 16) *(v4 *)(to + at) = v4{0, 0, 0, 0};
}
extern "C" __global__ __launch_bounds__(NT) void embed(Args a) {
  __shared__ float part[NW];
  if ((int)blockIdx.x >= a.count) return clear_piece((int)blockIdx.x - a.count);
  const int t = threadIdx.x;
  const size_t g = blockIdx.x;
  int each = 0;
  asm volatile("" : "+v"(each));
  const v4 *const shard = a.shards[min(t % 32, a.ranks - 1)];
  const f4 w[4] = {a.weight[t * 2], a.weight[t * 2 + 1], a.weight[(NT + t) * 2], a.weight[(NT + t) * 2 + 1]};
  const int id = __builtin_amdgcn_readfirstlane(a.ids[g + each]);
  const bool known = id >= 0 && id < a.rows * a.ranks;
  const v4 *row = a.kept;
  if (known && id != a.kept_id) {
    const unsigned long to = (unsigned long)shard;
    const int rank = id / a.rows;
    row = (const v4 *)((unsigned long)(unsigned)__builtin_amdgcn_readlane((int)(to >> 32), rank) << 32 | (unsigned)__builtin_amdgcn_readlane((int)to, rank)) + (size_t)(id % a.rows) * (H / 8);
  }
  const v4 p0 = row[t], p1 = row[NT + t];
  const unsigned d[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float x[16], s = 0;
#pragma unroll
  for (int k = 0; k < 8; k++) x[2 * k] = known ? lo(d[k]) : 0.f, x[2 * k + 1] = known ? hi(d[k]) : 0.f;
#pragma unroll
  for (int k = 0; k < 16; k++) s += x[k] * x[k];
#pragma unroll
  for (int k = 16; k; k >>= 1) s += OTHER_LANE(s, k);
  if (t % 32 == 0) part[t / 32] = s;
  __syncthreads();
  s = 0;
#pragma unroll
  for (int i = 0; i < NW; i++) s += part[i];
  const float r = __builtin_amdgcn_rsqf(s / H + a.eps);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const size_t at = g * (H / 8) + p * NT + t;
    const f4 u = w[p * 2], v = w[p * 2 + 1];
    const float *y = x + p * 8;
    a.residual[at * 2] = f4{y[0], y[1], y[2], y[3]}, a.residual[at * 2 + 1] = f4{y[4], y[5], y[6], y[7]};
    a.out[at] = v4{pack(y[0] * r * u.x, y[1] * r * u.y), pack(y[2] * r * u.z, y[3] * r * u.w), pack(y[4] * r * v.x, y[5] * r * v.y), pack(y[6] * r * v.z, y[7] * r * v.w)};
  }
  if (!a.tags) return;
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  if (t) return;
  asm volatile("global_store_b64 %0, %1, off scope:SCOPE_DEV" : : "v"(a.tags + g * 32), "v"((unsigned long long)(unsigned)a.number << 32 | (unsigned)a.number) : "memory");
}
"""


SEND_ROWS = r"""
__device__ inline void lds_to_stores(void *word) {
  asm volatile("s_wait_asynccnt 0x0\n\ts_wait_tensorcnt 0x0\n\ts_wait_dscnt 0x0" : : : "memory");
  if (threadIdx.x % 32 < 6) asm volatile("ds_or_b32 %0, %1" : : "v"(__builtin_amdgcn_readfirstlane((unsigned)(unsigned long)(__attribute__((address_space(3))) int *)word)), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
__device__ __forceinline__ void send16(char *const *box, int me, int row, int at, const void *from) {
  const long to = ((long)row * 4 + me) * 2 * 16384 + at;
#pragma unroll
  for (int d = 1; d <= 4; d++) __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(box[(me + d) % 4] + to), (li4 *)from, 0, 24);
}
__device__ inline void sent_all() { __builtin_amdgcn_s_wait_asynccnt(0); }
"""


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class DraftExchange:
    """The mailboxes of one rank, created collectively."""

    def __init__(self, rank: int, cpu_group, device: torch.device) -> None:
        assert dist.get_world_size(cpu_group) == WORLD
        self.rank, self.device = rank, device
        self.bufs = self._mailboxes(_DATA_B, cpu_group)
        self.uses = torch.zeros(2 * MAX_ROWS * 64, dtype=torch.int32, device=device)
        self.gates = [tag_set(device, 32 * MAX_ROWS) for _ in range(2)]
        self._gate = self._number = 0
        self._gated: int | None = None
        self._held: tuple = ()
        size = INBOX_ROWS * WORLD * 2 * _ROW_B
        self.inbox = self._mailboxes(2 * size, cpu_group)
        self._inboxes = (self.inbox, self.inbox + size)
        context = self._mailboxes(2 * size, cpu_group)
        self._contexts = (context, context + size)
        self._kept: list[tuple] = []
        self._begun: bool | None = None
        for name in ("boundary_plain", "boundary_plain_in", "convolve"):
            _function(name, device.index)
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def _mailboxes(self, size: int, cpu_group) -> torch.Tensor:
        """Every rank's block of this size, all ones: "nothing here"."""
        return map_peers(size, cpu_group, self.device, -1)

    def _next_tags(self, edge: int, x: torch.Tensor) -> tuple[int, int]:
        self._number = self._number % 0x7FFFFFFF + 1
        self._gate, self._gated = edge, x.data_ptr()
        return self.gates[edge].data_ptr(), self._number

    def new_step(self) -> None:
        self._gated = None
        self._kept.clear()
        self._begun = None

    def begin(self) -> None:
        self.new_step()
        clear_tags()
        self._begun = torch.cuda.is_current_stream_capturing()

    def begun(self) -> bool:
        begun, self._begun = self._begun, None
        if begun != torch.cuda.is_current_stream_capturing():
            return False
        self._gated = None
        return True

    def gate(self, x: torch.Tensor) -> tuple[int, int]:
        if x.data_ptr() != self._gated:
            return 0, 0
        return self.gates[self._gate].data_ptr(), self._number

    def gate_tags(self) -> torch.Tensor:
        return self.gates[self._gate]

    def outbox(self, half: int) -> int:
        return self._inboxes[half].data_ptr()

    def context_box(self, recorded: bool | None = None) -> int:
        if recorded is None:
            recorded = torch.cuda.is_current_stream_capturing()
        return self._contexts[recorded].data_ptr()

    def emptied(self) -> tuple[int, int]:
        return self.gates[self._gate].data_ptr() + 4, self._number

    def keep(self, *tensors: torch.Tensor) -> None:
        self._kept.append(tensors)

    def receive(
        self,
        residual: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        edge: int,
        box: int | None = None,
        into: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = residual.shape[0]
        assert m <= INBOX_ROWS and residual.dtype == torch.float32
        if into is None:
            residual_out = torch.empty_like(residual)
            next_input = torch.empty(m, H, dtype=torch.bfloat16, device=self.device)
        else:
            residual_out, next_input = into
            assert residual_out.shape == next_input.shape == residual.shape
        before, number = 0, 0
        if self._gated is not None:
            before, number = self.gates[self._gate].data_ptr(), self._number
        self.keep(residual, residual_out, next_input)
        tags = self._next_tags(edge, next_input)
        w = next_weight.data_ptr()
        box = self.outbox(edge) if box is None else box
        pointers = (0, 0, box, 0, residual.data_ptr())
        pointers += (residual_out.data_ptr(), w, w, w, w, 0, next_input.data_ptr())
        numbers = (self.rank, eps, m, 0, *tags, number, before)
        args = struct.pack("<12QifiiQ2iQ", *pointers, *numbers)
        self._run("boundary_plain_in", args, m, beside=True)
        return residual_out, next_input

    def _run(self, name: str, args: bytes, groups: int, beside: bool = False) -> None:
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        grid = (groups * 512, 1, 1, 512, 1, 1)
        fn, params = _function(name, self.device.index), ctypes.addressof(extra)
        launch_ = _hip().hipExtModuleLaunchKernel
        rc = launch_(fn, *grid, 0, stream, None, params, None, None, int(beside))
        _check(rc, name)

    def convolve(
        self, x: torch.Tensor, coefs: torch.Tensor, table: torch.Tensor
    ) -> torch.Tensor:
        self._check(x, coefs, table)
        y = torch.empty_like(x)
        pointers = (t.data_ptr() for t in (x, coefs, table, y))
        self._run("convolve", struct.pack("<4Q", *pointers), x.shape[0])
        return y

    @staticmethod
    def _check(x: torch.Tensor, coefs: torch.Tensor, table: torch.Tensor) -> None:
        rows = x.shape[0]
        assert 0 < rows <= MAX_ROWS and rows % BLOCK == 0
        assert x.shape == (rows, H) and coefs.shape == (rows, 2 * TAPS * _GROUPS)
        assert table.shape == (TAPS, H) and table.dtype == torch.float32
        assert x.dtype == coefs.dtype == torch.bfloat16
        assert all(t.is_contiguous() for t in (x, coefs, table))

    def add_norm(
        self,
        branch: torch.Tensor,
        coefs: torch.Tensor,
        table: torch.Tensor,
        residual: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        edge: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._check(branch, coefs, table)
        m = branch.shape[0]
        assert residual.shape == (m, H) and residual.dtype == torch.float32
        assert next_weight.dtype == torch.float32 and next_weight.numel() == H
        residual_out, next_input = torch.empty_like(residual), torch.empty_like(branch)
        self._held = (branch, coefs, residual, residual_out)
        tags = self._next_tags(edge, next_input)
        few = m <= BESIDE_ROWS
        split = min(
            BESIDE_SPLIT if few else MAX_SPLIT,
            1 << max(0, max(0, NUM_CUS // m - 1).bit_length() - 1),
        )
        w = next_weight
        tensors = (branch, coefs, self.bufs, self.uses, residual, residual_out)
        tensors += (w, w, w, w, table, next_input)
        numbers = (self.rank, eps, m, split, *tags, 0, 0)
        pointers = [t.data_ptr() for t in tensors]
        pointers[1] += TAPS * _GROUPS * 2
        args = struct.pack("<12QifiiQ2iQ", *pointers, *numbers)
        self._run("boundary_plain", args, m * (1 + split))
        return residual_out, next_input
