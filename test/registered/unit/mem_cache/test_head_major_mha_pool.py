"""HeadMajorMHATokenToKVPool against an NHD MHATokenToKVPool of the same geometry.

The gfx1250 Muse decode kernels read and write the full-attention pool at byte
(head * slots + slot) * dim + dim_idx; every SGLang reader and writer goes through
the [slots, heads, dim] view. These cases pin both sides: the storage byte map, and
that slot-indexed writes and moves land on the same logical values as on NHD for
random slot maps (including slots at the top of the pool). Runs on CPU.

    python -m pytest test/registered/unit/mem_cache/test_head_major_mha_pool.py -v
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import (
    HeadMajorMHATokenToKVPool,
    MHATokenToKVPool,
    move_kv_cache_native,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

DTYPE = torch.float8_e4m3fn
HEAD_NUM = 4
HEAD_DIM = 64
PAGE_SIZE = 16
POOL_SIZE = 4096 - PAGE_SIZE  # buffers get POOL_SIZE + PAGE_SIZE rows
LAYER_NUM = 2


def _build(pool_class: type, *, enable_kv_cache_copy: bool) -> MHATokenToKVPool:
    return pool_class(
        size=POOL_SIZE,
        page_size=PAGE_SIZE,
        dtype=DTYPE,
        head_num=HEAD_NUM,
        head_dim=HEAD_DIM,
        layer_num=LAYER_NUM,
        device="cpu",
        enable_memory_saver=False,
        enable_alt_stream=False,
        enable_kv_cache_copy=enable_kv_cache_copy,
    )


def _hm_pool() -> HeadMajorMHATokenToKVPool:
    # Spec-decode targets ask for the tiled slot copy; the head-major pool declines it.
    return _build(HeadMajorMHATokenToKVPool, enable_kv_cache_copy=True)


def _nhd_pool() -> MHATokenToKVPool:
    # The tiled copy's warmup is a GPU kernel; the reference moves natively.
    with envs.SGLANG_NATIVE_MOVE_KV_CACHE.override(True):
        return _build(MHATokenToKVPool, enable_kv_cache_copy=False)


def _raw(pool: MHATokenToKVPool, layer_id: int):
    k, v = pool.get_kv_buffer(layer_id)
    return k.view(torch.uint8), v.view(torch.uint8)


def _random_slot_map(gen: torch.Generator, n: int) -> torch.Tensor:
    # Distinct slots, half of them in the top pages, where head offsets are largest.
    rows = POOL_SIZE + PAGE_SIZE
    top_rows = 8 * PAGE_SIZE
    top = rows - top_rows + torch.randperm(top_rows, generator=gen)[: n // 2]
    rest = torch.randperm(rows - top_rows - 1, generator=gen)[: n - len(top)] + 1
    return torch.cat([top, rest])[torch.randperm(n, generator=gen)]


def _random_kv(gen: torch.Generator, n: int):
    k = (torch.randn(n, HEAD_NUM, HEAD_DIM, generator=gen) * 3).to(torch.bfloat16)
    v = torch.randn(n, HEAD_NUM, HEAD_DIM, generator=gen).to(torch.bfloat16)
    return k, v


class TestHeadMajorLayout(unittest.TestCase):
    def test_storage_byte_map(self):
        # Kernel contract: byte (h * rows + s) * dim + d from the buffer's data_ptr.
        pool = _hm_pool()
        rows = POOL_SIZE + PAGE_SIZE
        gen = torch.Generator().manual_seed(1)
        k, v = _random_kv(gen, 64)
        loc = _random_slot_map(gen, 64)
        pool.set_kv_buffer(SimpleNamespace(layer_id=1), loc, k, v, 1.0, 1.0)
        for buf in _raw(pool, 1):
            self.assertEqual(tuple(buf.shape), (rows, HEAD_NUM, HEAD_DIM))
            self.assertEqual(buf.stride(), (HEAD_DIM, rows * HEAD_DIM, 1))
            flat = torch.empty(0, dtype=torch.uint8).set_(buf.untyped_storage())
            self.assertEqual(flat.numel(), rows * HEAD_NUM * HEAD_DIM)
            self.assertEqual(buf.data_ptr(), flat.data_ptr())
            for s in loc.tolist()[:8]:
                for h in range(HEAD_NUM):
                    start = (h * rows + s) * HEAD_DIM
                    self.assertTrue(
                        torch.equal(flat[start : start + HEAD_DIM], buf[s, h])
                    )

    def test_same_bytes_as_nhd(self):
        # Physical bytes (distinct storages), not view sizes: the pool must not grow.
        def physical_bytes(pool):
            storages = {
                buf.untyped_storage().data_ptr(): buf.untyped_storage().nbytes()
                for layer_id in range(LAYER_NUM)
                for buf in _raw(pool, layer_id)
            }
            return sum(storages.values())

        nhd, hm = _nhd_pool(), _hm_pool()
        self.assertEqual(hm.get_kv_size_bytes(), nhd.get_kv_size_bytes())
        self.assertEqual(physical_bytes(hm), physical_bytes(nhd))
        self.assertEqual(
            physical_bytes(hm),
            LAYER_NUM * 2 * (POOL_SIZE + PAGE_SIZE) * HEAD_NUM * HEAD_DIM,
        )


class TestHeadMajorMatchesNHD(unittest.TestCase):
    def _assert_pools_equal(self, hm, nhd):
        for layer_id in range(LAYER_NUM):
            for a, b in zip(_raw(hm, layer_id), _raw(nhd, layer_id)):
                self.assertTrue(torch.equal(a, b))
                # The paged view the attention kernels and the cache writer take.
                self.assertTrue(
                    torch.equal(
                        a.view(-1, PAGE_SIZE, HEAD_NUM, HEAD_DIM),
                        b.view(-1, PAGE_SIZE, HEAD_NUM, HEAD_DIM),
                    )
                )

    def _write_nhd(self, nhd, layer_id, loc, k, v, k_scale, v_scale):
        # The NHD store's semantics: scale, cast, copy whole slot rows.
        kb, vb = _raw(nhd, layer_id)
        kb[loc] = (k / k_scale).to(DTYPE).view(torch.uint8)
        vb[loc] = (v / v_scale).to(DTYPE).view(torch.uint8)

    def test_set_kv_buffer_random_slot_maps(self):
        nhd, hm = _nhd_pool(), _hm_pool()
        gen = torch.Generator().manual_seed(2)
        for step, n in enumerate((1, 7, 16, 255, 1024)):
            layer_id = step % LAYER_NUM
            k, v = _random_kv(gen, n)
            loc = _random_slot_map(gen, n)
            k_scale, v_scale = 0.5 + step, 2.0
            self._write_nhd(nhd, layer_id, loc, k, v, k_scale, v_scale)
            hm.set_kv_buffer(
                SimpleNamespace(layer_id=layer_id),
                loc,
                k.clone(),
                v.clone(),
                k_scale,
                v_scale,
            )
            self._assert_pools_equal(hm, nhd)

    def test_flat_token_rows_written_per_head(self):
        # Writers may hand K/V as [tokens, heads * dim]; heads must not be transposed.
        nhd, hm = _nhd_pool(), _hm_pool()
        gen = torch.Generator().manual_seed(3)
        k, v = _random_kv(gen, 32)
        loc = _random_slot_map(gen, 32)
        self._write_nhd(nhd, 0, loc, k, v, 1.0, 1.0)
        hm.set_kv_buffer(
            SimpleNamespace(layer_id=0),
            loc,
            k.reshape(32, -1).clone(),
            v.reshape(32, -1).clone(),
            1.0,
            1.0,
        )
        self._assert_pools_equal(hm, nhd)

    def test_move_kv_cache_random_slot_maps(self):
        nhd, hm = _nhd_pool(), _hm_pool()
        gen = torch.Generator().manual_seed(4)
        for layer_id in range(LAYER_NUM):
            k, v = _random_kv(gen, 512)
            loc = _random_slot_map(gen, 512)
            self._write_nhd(nhd, layer_id, loc, k, v, 1.0, 1.0)
            hm.set_kv_buffer(SimpleNamespace(layer_id=layer_id), loc, k, v, 1.0, 1.0)
        perm = _random_slot_map(gen, 256)
        src, tgt = perm[:128], perm[128:]
        move_kv_cache_native(nhd.k_buffer, nhd.v_buffer, tgt, src)
        hm.move_kv_cache(tgt, src)
        self._assert_pools_equal(hm, nhd)


class TestHeadMajorRefusesFlatRowPaths(unittest.TestCase):
    """Paths that address flat slot rows must refuse, not write the wrong heads."""

    def test_refusals(self):
        hm = _hm_pool()
        self.assertIsNone(hm._kv_copy_config)
        with self.assertRaises(NotImplementedError):
            hm.get_contiguous_buf_infos()
        with self.assertRaises(NotImplementedError):
            hm.get_device_pool_infos()
        with self.assertRaises(NotImplementedError):
            hm.set_kv_buffer_prefix_valid(None, None, None, None, None)
        k, v = _random_kv(torch.Generator().manual_seed(5), 4)
        with self.assertRaises(NotImplementedError):
            hm.set_kv_buffer(
                SimpleNamespace(layer_id=0),
                torch.arange(1, 5),
                k,
                v,
                dcp_kv_mask=torch.ones(4, dtype=torch.bool),
            )

    def test_hnd_refused(self):
        with envs.SGLANG_USE_HND_KVCACHE.override(True):
            with self.assertRaises(NotImplementedError):
                _hm_pool()


class TestSWACompositeHeadMajor(unittest.TestCase):
    def test_selection_default_off_and_target_only(self):
        # Flag off (the default) and a draft worker both keep the NHD full sub-pool.
        def select(*, is_draft_worker):
            return KVCacheConfigurator._use_head_major_full_kv(
                SimpleNamespace(is_draft_worker=is_draft_worker),
                swa_pool_class=MHATokenToKVPool,
                hybrid_pool_class=None,
            )

        self.assertFalse(select(is_draft_worker=False))
        with envs.SGLANG_USE_HEAD_MAJOR_FULL_KVCACHE.override(True):
            self.assertTrue(select(is_draft_worker=False))
            self.assertFalse(select(is_draft_worker=True))

    def test_full_layers_head_major_sliding_layers_nhd(self):
        # Layers 0 and 2 full, 1 and 3 sliding; writes route by layer id.
        pool = SWAKVPool(
            size=POOL_SIZE,
            size_swa=POOL_SIZE // 2,
            page_size=PAGE_SIZE,
            dtype=DTYPE,
            head_num=HEAD_NUM,
            head_dim=HEAD_DIM,
            swa_attention_layer_ids=[1, 3],
            full_attention_layer_ids=[0, 2],
            device="cpu",
            enable_alt_stream=False,
            full_kv_pool_class=HeadMajorMHATokenToKVPool,
        )
        rows = POOL_SIZE + PAGE_SIZE
        gen = torch.Generator().manual_seed(6)
        k, v = _random_kv(gen, 64)
        loc = _random_slot_map(gen, 64)
        for layer_id in (0, 2):
            kb, vb = pool.get_kv_buffer(layer_id)
            self.assertEqual(kb.stride(), (HEAD_DIM, rows * HEAD_DIM, 1))
            self.assertEqual(vb.stride(), (HEAD_DIM, rows * HEAD_DIM, 1))
            pool.set_kv_buffer(SimpleNamespace(layer_id=layer_id), loc, k, v)
            self.assertTrue(
                torch.equal(kb.view(torch.uint8)[loc], k.to(DTYPE).view(torch.uint8))
            )
        for layer_id in (1, 3):
            kb, vb = pool.get_kv_buffer(layer_id)
            self.assertTrue(kb.is_contiguous() and vb.is_contiguous())


if __name__ == "__main__":
    unittest.main()
