# SPDX-License-Identifier: Apache-2.0
"""A launch whose groups wait for each other must not wait for a group that has not started: HIP starts the groups of a launch as
room becomes free and does not promise that all of them ever run at the same time. A group that needs a whole compute unit may
find none as long as the groups that run wait for it, and then nothing moves any more.

So the blocks of a launch belong to shares, one for each group, and a share belongs to whoever claims it first. A group claims its
own when it starts. A group that has nothing left but to wait claims the shares nobody came for and computes them itself; a group
that starts after that finds its share taken and stores nothing. Every block a group waits for is then in the hands of a group that
runs, so one running group is enough to finish the launch."""

CLAIMS = r"""
// One word for each of 256 shares, in the lines of 256 bytes that begin with the launch's counters: both are reset together, to `free`.
struct Claims {
  int *counters;
  int lines, free;
  __device__ __forceinline__ int *word(int share) const { return counters + share % lines * 64 + 16 * (1 + share / lines); }
  // Whether this wave is the first one that asks for `share`; the same answer in all lanes.
  __device__ __forceinline__ bool take(int share) const {
    int before = free;
    if (!(threadIdx.x & 31)) before = __hip_atomic_exchange(word(share), 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return __builtin_amdgcn_readfirstlane(before) == free;
  }
  // Which of the 32 shares from `first` on nobody has claimed.
  __device__ __forceinline__ unsigned left(int first) const {
    return __builtin_amdgcn_ballot_w32(__hip_atomic_load(word(first + (threadIdx.x & 31)), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == free);
  }
};
// Computes the shares that nobody has claimed, those of the own chiplet (32 in a row) first: `each(share, false)` for every one of them,
// which must not wait for any share, then `each(share, true)`. By then every share is claimed, so that part may wait for what the first
// part of any share brings.
template <class F> __device__ __forceinline__ void do_what_is_left(const Claims &claims, int own, F each) {
  const int l = threadIdx.x & 31;
  unsigned mine = 0;
  _Pragma("nounroll") for (int at = 0; at < 16; at++) {
    const bool second = at >= 8;
    const int j = at & 7, first = ((own >> 5) + j & 7) * 32;
    _Pragma("nounroll") for (unsigned left = second ? __builtin_amdgcn_readlane(mine, j) : claims.left(first); left; left &= left - 1) {
      const int share = first + __builtin_ctz(left);
      if (!second) {
        if (!claims.take(share)) continue;
        if (l == j) mine |= left & -left;
      }
      each(share, second);
    }
  }
}
"""
