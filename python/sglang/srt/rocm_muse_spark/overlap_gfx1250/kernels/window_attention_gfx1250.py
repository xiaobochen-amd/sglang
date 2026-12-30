# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/ergo/amd/ops/window_attention_gfx1250); edits are marked "sglang:".
"""Sliding-window attention for decode steps from the raw QKV projection: norms and rotation of Q
and K, cache write, attention. A workgroup has two query rows of one KV head."""

import ctypes
import functools

from .hip import _hip
from .rocm_code_fetch_gfx1250 import CODE_FETCH
from .rocm_placement_gfx1250 import PLACEMENT
from .shared_text_gfx1250 import TAGS

PART_ROWS = 448

COMMON = (
    CODE_FETCH
    + f"#define PART_ROWS {PART_ROWS}\n"
    + r"""
#include <hip/hip_runtime.h>
"""
    + TAGS
    + r"""
typedef __bf16 b16 __attribute__((vector_size(32)));
typedef __bf16 b8 __attribute__((vector_size(16)));
typedef float f8 __attribute__((vector_size(32)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned u2 __attribute__((ext_vector_type(2)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) i4 gi4;
typedef __attribute__((address_space(3))) i4 li4;
typedef __attribute__((address_space(3))) b8 lb8;
constexpr int D = 128;
__device__ __forceinline__ u4 load_four(const void *p) { return LOAD_FOUR(u4, p, "agent"); }
struct B8 { b8 a, b; };
struct U4 { u4 a, b; };
__device__ inline float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
typedef __bf16 b2 __attribute__((vector_size(4)));
__device__ inline unsigned pack(float a, float b) {
  return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b});
}
__device__ inline u4 pack8(const float *v) {
  return u4{pack(v[0], v[1]), pack(v[2], v[3]), pack(v[4], v[5]), pack(v[6], v[7])};
}
struct Tags { const unsigned *gate; unsigned *done, *clear; char *marks; int pieces, launched; };
"""
    + PLACEMENT
    + r"""
constexpr unsigned MARK = 0xffffffffu;
__device__ inline void mark_other(const Tags &tags) {
  if (!tags.marks) return;
  const int t = threadIdx.x, waves = blockDim.x / 32;
#pragma clang loop unroll(disable)
  for (int i = blockIdx.x * waves + t / 32; i < tags.pieces; i += tags.launched * waves)
    ((u4 *)(tags.marks + (size_t)i * 512))[t % 32] = u4{MARK, MARK, MARK, MARK};
}
__device__ inline bool marked(u2 v) {
  return (v.x & 0xffffu) == 0xffffu || v.x >= 0xffff0000u || (v.y & 0xffffu) == 0xffffu || v.y >= 0xffff0000u;
}
struct Deadline {
  int looks = 0;
  long long first = 0;
  __device__ inline void check() {
    if (++looks & 1023) return;
    const long long now = wall_clock64();
    if (!first) first = now;
    else if (now - first > 6000000000ll) asm volatile("s_trap 2");
  }
};
template <int N, class At> __device__ inline void load_parts(const float *parts, int cols, u2 (&raw)[N], At at) {
  Deadline wait;
  u4 v[N][4];
  auto word = [&](int i, int k) {
    const long a = at(i);
    return a < 0 ? u4{0, 0, 0, 0} : load_four(parts + (size_t)k * PART_ROWS * cols + a + threadIdx.x % 32 * 4);
  };
  const int probe = __builtin_amdgcn_readfirstlane(threadIdx.x / 32 % 4);
#pragma clang loop unroll(disable)
  for (;;) {
    const u4 one = word(0, probe);
    if (!__ballot(max(max(one.x, one.y), max(one.z, one.w)) == MARK)) break;
    wait.check();
  }
#pragma clang loop unroll(disable)
  for (;;) {
#pragma unroll
    for (int i = 0; i < N; i++)
#pragma unroll
      for (int k = 0; k < 4; k++) v[i][k] = word(i, k);
    unsigned top = 0;
#pragma unroll
    for (int i = 0; i < N; i++)
#pragma unroll
      for (int k = 0; k < 4; k++)
#pragma unroll
        for (int e = 0; e < 4; e++) top = max(top, v[i][k][e]);
    if (!__ballot(top == MARK)) break;
    wait.check();
  }
#pragma unroll
  for (int i = 0; i < N; i++) {
    const f4 s = (__builtin_bit_cast(f4, v[i][0]) + __builtin_bit_cast(f4, v[i][1])) + (__builtin_bit_cast(f4, v[i][2]) + __builtin_bit_cast(f4, v[i][3]));
    raw[i] = u2{pack(s.x, s.y), pack(s.z, s.w)};
  }
}
__device__ inline void store_dev(void *p, u4 v) {
  asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p), "v"(v) : "memory");
}
__device__ inline u2 get_dev(const void *p) {
  return __builtin_bit_cast(u2, __scoped_atomic_load_n((const unsigned long *)p, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
}
"""
)


@functools.cache
def _launcher():
    launch = _hip().hipExtModuleLaunchKernel
    p, z, u = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
    launch.argtypes = [p, *[u] * 6, z, p, p, p, p, p, u]
    return launch
