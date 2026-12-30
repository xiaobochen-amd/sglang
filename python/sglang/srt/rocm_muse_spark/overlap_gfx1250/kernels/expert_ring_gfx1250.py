# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/expert_ring_gfx1250); edits are marked "sglang:".
"""Shares the tiles of a step out over the two places of the experts that have a copy on the next
GPU."""

RING_TILES = r"""
#ifdef COPIES
constexpr int PREVIOUS = ME + 3 & 3, PLACES = E + COPIES;
static_assert(COPIES % 2 == 0 && COPIES <= 64);
__device__ __forceinline__ int expert_of(int lane, int k) { return (k < 2 ? ME : PREVIOUS) * E + lane * 2 + (k & 1); }
__device__ __forceinline__ int place_of(int lane, int k) { return (k < 2 ? 0 : E) + lane * 2 + (k & 1); }
__device__ __forceinline__ bool exists(int lane, int k) { return k < 2 || lane < COPIES / 2; }
__device__ __forceinline__ void deal(const unsigned (&all)[4][2], int (&h)[4]) {
  const int l = threadIdx.x & 31;
  constexpr unsigned COPIED = COPIES == 64 ? ~0u : (1u << COPIES / 2) - 1;
  unsigned tiles = 0, one[4][2];
  int n[4], x[4], ones[4], every = 0;
  UNROLL for (int g = 0; g < 4; g++) {
    const unsigned a = (all[g][0] + HEIGHT - 1) / HEIGHT, b = (all[g][1] + HEIGHT - 1) / HEIGHT;
    tiles |= a + b << 8 * g;
    one[g][0] = __builtin_amdgcn_ballot_w32(a == 1) & COPIED, one[g][1] = __builtin_amdgcn_ballot_w32(b == 1) & COPIED;
    ones[g] = __builtin_popcount(one[g][0]) + __builtin_popcount(one[g][1]);
  }
  const unsigned sum = __builtin_amdgcn_readlane(before(tiles) + tiles, 31);
  UNROLL for (int g = 0; g < 4; g++) n[g] = sum >> 8 * g & 255, every += n[g];
  NOUNROLL for (int T = every + 3 >> 2;; T++) {
    UNROLL for (int g = 0; g < 4; g++) x[g] = 0;
    UNROLL for (int turn = 0; turn < 2; turn++) UNROLL for (int g = 0; g < 4; g++) x[g] = max(0, n[g] + x[g + 3 & 3] - T);
    int room = 0;
    UNROLL for (int g = 0; g < 4; g++) room |= (ones[g] - x[g]) | (T - (n[g] - x[g] + x[g + 3 & 3]));
    if (room >= 0) break;
  }
#ifndef TAKES_LESS
#define TAKES_LESS 0
#endif
  UNROLL for (int k = 0; k < 4; k++) {
    const int g = k < 2 ? ME : PREVIOUS, i = k & 1;
#ifdef FEWEST_FIRST
    const unsigned a = __builtin_amdgcn_ballot_w32(all[g][0] == 1) & COPIED, b = __builtin_amdgcn_ballot_w32(all[g][1] == 1) & COPIED,
                   light = i ? b : a, rest = one[g][i] & ~light;
    const int lights = __builtin_popcount(a) + __builtin_popcount(b),
              nth = light >> l & 1 ? __builtin_amdgcn_mbcnt_lo(light, i ? __builtin_popcount(a) : 0)
                                   : __builtin_amdgcn_mbcnt_lo(rest, lights + (i ? __builtin_popcount(one[g][0] & ~a) : 0));
#else
    const int nth = __builtin_amdgcn_mbcnt_lo(one[g][i], i ? __builtin_popcount(one[g][0]) : 0);
#endif
    const bool on = (one[g][i] >> l & 1) && nth < x[g] - TAKES_LESS * (k > 1);
    h[k] = (k < 2 ? !on : on) ? all[g][i] : 0;
  }
}
struct Order {
  v4i h, z, row, tile;
  int rows, tiles;
};
__device__ __forceinline__ Order in_order(const int (&h)[4]) {
  Order o;
  UNROLL for (int k = 0; k < 4; k++) o.h[k] = h[k], o.z[k] = (h[k] + HEIGHT - 1) / HEIGHT;
  const int own = (h[0] + h[1] + h[2] + h[3]) | (o.z[0] + o.z[1] + o.z[2] + o.z[3]) << 16, s = before(own), all = __builtin_amdgcn_readlane(s + own, 31);
  o.rows = all & 0xffff, o.tiles = all >> 16, o.row[0] = s & 0xffff, o.tile[0] = s >> 16;
  UNROLL for (int k = 1; k < 4; k++) o.row[k] = o.row[k - 1] + h[k - 1], o.tile[k] = o.tile[k - 1] + o.z[k - 1];
  return o;
}
struct Found {
  int lane, k, nth, first, rows;
};
__device__ __forceinline__ Found tile_at(const Order &o, int want) {
  int k_ = 0, tile = o.tile[0], h = o.h[0], row = o.row[0];
  UNROLL for (int k = 1; k < 4; k++) k_ = want >= o.tile[k] ? k : k_, tile = want >= o.tile[k] ? o.tile[k] : tile, h = want >= o.tile[k] ? o.h[k] : h, row = want >= o.tile[k] ? o.row[k] : row;
  const int lane = __builtin_ctz(__builtin_amdgcn_ballot_w32(want >= o.tile[0] && want < o.tile[3] + o.z[3]) | 1u << 31), nth = want - __builtin_amdgcn_readlane(tile, lane);
  return {lane, (int)__builtin_amdgcn_readlane(k_, lane), nth, (int)__builtin_amdgcn_readlane(row, lane) + nth * HEIGHT, min(HEIGHT, (int)__builtin_amdgcn_readlane(h, lane) - nth * HEIGHT)};
}
template <int WM_> __device__ __forceinline__ void add_tally(const unsigned (*mask)[WM_], const Order &o, unsigned *tally) {
  const int l = threadIdx.x & 31;
  unsigned own = 0, every = 0;
  UNROLL for (int g = 0; g < 4; g++) UNROLL for (int i = 0; i < 2; i++) {
    const int e = g * E + l * 2 + i;
    unsigned m = 0;
    UNROLL for (int w = 0; w < WM_; w++) m += mask[e][w] * (2 * w + 1);
    m *= (unsigned)e * 2654435761u | 1u;
    every += m;
    own += (g == ME && o.h[i]) || (g == PREVIOUS && o.h[2 + i]) ? m : 0;
  }
  own += before(own), every += before(every);
  const int add[4] = {(int)own, (int)every, o.rows, o.tiles};
  if (l == 31) UNROLL for (int i = 0; i < 4; i++) __hip_atomic_fetch_add(tally + i, (unsigned)add[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#endif
"""

RING_CUT = r"""
#ifdef COPIES
__device__ __forceinline__ void cut(const Order &o, int share, int shares, int &b0, int &e0) {
  const int n = o.tiles;
  b0 = share * n >> 1, e0 = ((share + 1) * n >> 1) - 1;
  int q[4], p[4], own = 0;
  UNROLL for (int k = 0; k < 4; k++) q[k] = o.h[k] / HEIGHT * FULL + tile_weight(o.h[k] % HEIGHT), own += q[k];
  p[0] = before(own);
  UNROLL for (int k = 1; k < 4; k++) p[k] = p[k - 1] + q[k - 1];
  const int every = __builtin_amdgcn_readlane(p[3] + q[3], 31);
  const auto block_at = [&](int at) __attribute__((always_inline)) {
    if (at >= every) return n * PER;
    int from = p[0], first = o.tile[0], h = o.h[0];
    UNROLL for (int k = 1; k < 4; k++) from = at >= p[k] ? p[k] : from, first = at >= p[k] ? o.tile[k] : first, h = at >= p[k] ? o.h[k] : h;
    const int off = at - from, tile = off / FULL, rows = min(h - tile * HEIGHT, HEIGHT), in = off - tile * FULL - (PAIRS && rows > 32 ? EDGE : 0),
              block = (first + tile) * PER + min(max(in, 0) / block_weight(max(rows, 0)), PER);
    const unsigned there = __builtin_amdgcn_ballot_w32(at >= p[0] && at < p[3] + q[3]);
    return (int)__builtin_amdgcn_readlane(block, __builtin_ctz(there | 1u << 31));
  };
  if (every <= shares * LIGHT) b0 = block_at((int)((long long)share * every / shares)), e0 = block_at((int)((long long)(share + 1) * every / shares)) - 1;
}
#endif
"""


# sglang: for a wave that computes a tile of another group (claims_gfx1250)
TILE_OF = r"""
struct Tile { int place, first, rows; };
// Tile `want` of the launch: the place of its expert's weights, its first row among those of all experts, how many it has, and in `tokens`
// which rows of the step they are. `base`: for each expert the first row and, above 16 bits, the first tile, or -1.
template <int N, int WM_> __device__ __forceinline__ Tile tile_of(const unsigned (&mask)[N][WM_], const int (&base)[N], int want, int (&tokens)[HEIGHT]) {
  const int l = threadIdx.x & 31;
  Tile f = {};
  _Pragma("nounroll") for (int from = 0; from < N; from += 32) {
    int rows = 0;
    UNROLL for (int i = 0; i < WM_; i++) rows += __builtin_popcount(mask[from + l][i]);
    const int first = base[from + l], nth = want - (first >> 16);
    const unsigned here = __builtin_amdgcn_ballot_w32(first >= 0 && nth >= 0 && nth * HEIGHT < rows);
    if (!here) continue;
    const int lane = __builtin_ctz(here), expert = from + lane, before = __builtin_amdgcn_readlane(nth, lane) * HEIGHT;
#ifdef COPIES
    f.place = expert / E == ME ? expert % E : E + expert % E;
#else
    f.place = expert;
#endif
    f.first = (__builtin_amdgcn_readlane(first, lane) & 0xffff) + before, f.rows = min(HEIGHT, (int)__builtin_amdgcn_readlane(rows, lane) - before);
    int rank = -before;
    UNROLL for (int q = 0; q < WM_; q++) {
      const unsigned k = RFL(mask[expert][q]);
      const int at = __builtin_amdgcn_mbcnt_lo(k, rank);
      if ((k >> l & 1) && (unsigned)at < HEIGHT) tokens[at] = q * 32 + l;
      rank += __builtin_popcount(k);
    }
    break;
  }
  ORDER;
  return f;
}
"""


def ring_defines(copies: int, rank: int) -> tuple[str, ...]:
    return (f"-DCOPIES={copies}", f"-DME={rank}") if copies else ()
