"""Stashing a prefill chunk must not overtake the forward that computes it.

The stash frees the chunk's SWA slots behind the window, and those of rows the
tree already holds, and clears their full-to-SWA mapping on the schedule stream.
Under overlap the chunk's forward is still running then, and every layer writes
its KV through that mapping.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_context
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

WINDOW = 4
LAYERS = 3
FREE_SLOTS = envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS


class _StopLoop(Exception):
    pass


class _Stream:
    """Holds its work until another stream waits for it, as a busy device does."""

    def __init__(self):
        self.pending = []

    def run(self):
        while self.pending:
            self.pending.pop(0)()

    def wait_stream(self, other):
        other.run()


def _scheduler(cache=None, *, barrier=False, hybrid_swa=True, overlap=True):
    s = Scheduler.__new__(Scheduler)
    s._war_barrier_enabled = barrier
    s.is_hybrid_swa = hybrid_swa
    s.forward_stream = _Stream()
    s.schedule_stream = _Stream() if overlap else s.forward_stream
    s.tree_cache = cache
    s._stash_waits_for_forward = s._stash_needs_forward_wait()
    return s


class TestChunkStashForwardOrder(UnifiedRadixCacheFixtures, CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _lost_rows(self, *, page_size, pages, wait=None, release=True, cached=0):
        """Stash a chunk whose forward has not started, after another request put
        the chunk's first ``cached`` pages into the tree; return, per layer, the
        chunk's rows whose KV missed the SWA slot the chunk was given."""
        self.cfg = CacheConfig(
            page_size=page_size,
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=WINDOW,
        )
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        req, rows = self._make_inflight_req(
            cache, allocator, req_to_token_pool, self._make_seq(1, pages)
        )
        chunk = len(rows)
        if cached:
            self._insert(cache, allocator, req_to_token_pool, self._make_seq(1, cached))
        mapping = allocator.full_to_swa_index_mapping
        given = mapping[rows].clone()
        values = torch.arange(1, chunk + 1)
        kv = torch.zeros(LAYERS, self.cfg.kv_size + page_size, dtype=torch.int64)

        with FREE_SLOTS.override(release):
            s = _scheduler(cache)
            if wait is not None:
                s._stash_waits_for_forward = wait
            for layer in range(LAYERS):
                s.forward_stream.pending.append(
                    lambda layer=layer: kv[layer].index_copy_(0, mapping[rows], values)
                )
            s.stash_chunked_request(req)
        s.forward_stream.run()

        # The stash did release slots, or this would show nothing.
        self.assertGreater(int((mapping[rows] == 0).sum()), 0)
        return [
            (kv[layer][given] != values).nonzero().flatten().tolist()
            for layer in range(LAYERS)
        ]

    def test_every_row_reaches_its_slot(self):
        for page_size in (1, 4):
            with self.subTest(page_size=page_size):
                self.assertEqual(
                    self._lost_rows(page_size=page_size, pages=16), [[]] * LAYERS
                )

    def test_without_the_wait_rows_behind_the_window_are_lost(self):
        """The stand-in does race: every layer loses the rows the stash freed."""
        lost = self._lost_rows(page_size=1, pages=32, wait=False)
        self.assertEqual(lost, [list(range(32 - 1 - WINDOW))] * LAYERS)

    def test_rows_the_tree_already_holds_reach_their_slots(self):
        """The insert frees the chunk's duplicates with the release switched off."""
        for page_size in (1, 4):
            with self.subTest(page_size=page_size):
                case = dict(page_size=page_size, pages=16, release=False, cached=8)
                self.assertEqual(self._lost_rows(**case), [[]] * LAYERS)
                self.assertEqual(
                    self._lost_rows(**case, wait=False),
                    [list(range(8 * page_size))] * LAYERS,
                )

    def test_waits_only_where_nothing_else_orders_the_two(self):
        # barrier, hybrid SWA, waits
        for barrier, hybrid_swa, waits in [
            (False, True, True),
            (True, True, False),
            (False, False, False),
        ]:
            with (
                self.subTest(barrier=barrier, hybrid_swa=hybrid_swa),
                patch("sglang.srt.managers.scheduler.checkpoint_kv_cache") as stash,
            ):
                s = _scheduler(barrier=barrier, hybrid_swa=hybrid_swa)
                order = []
                s.forward_stream.pending.append(lambda order=order: order.append("fwd"))
                stash.side_effect = lambda *_, order=order: order.append("stash")
                s.stash_chunked_request(SimpleNamespace())
                self.assertEqual(order, ["fwd", "stash"] if waits else ["stash"])

    def test_event_loop_decides_before_it_starts(self):
        for barrier in (False, True):
            with (
                self.subTest(barrier=barrier),
                patch.multiple(
                    "sglang.srt.managers.scheduler",
                    is_war_barrier_enabled=Mock(return_value=barrier),
                    triton_load_watch=Mock(),
                    freeze_env_reads=Mock(),
                    dispatch_event_loop=Mock(),
                ),
            ):
                s = _scheduler()
                s._stash_waits_for_forward = None
                s.device = "cpu"
                s.device_module = MagicMock()
                s.metrics_reporter = Mock()
                s.run_event_loop()
                self.assertEqual(s._stash_waits_for_forward, not barrier)

    def test_prefill_worker_waits_too(self):
        """A PD prefill worker's loop stashes its chunk from process_prefill_chunk."""
        s = _scheduler()
        order = []
        s.forward_stream.pending.append(lambda: order.append("fwd"))
        req = Mock(extend_end=8, prefix_len=0)
        s.checkpoint_disagg_prefill = lambda _: order.append("stash")
        s.check_bootstrap = Mock(side_effect=_StopLoop)
        with (
            patch.object(Scheduler, "chunked_req", req),
            patch.object(Scheduler, "disaggregation_mode", DisaggregationMode.PREFILL),
            self.assertRaises(_StopLoop),
        ):
            s.process_prefill_chunk(last_batch=None, running_batch=None)
        self.assertEqual(order, ["fwd", "stash"])

    def test_one_shared_stream_needs_no_wait(self):
        with patch("sglang.srt.managers.scheduler.checkpoint_kv_cache"):
            s = _scheduler(overlap=False)
            with patch.object(s.schedule_stream, "wait_stream", create=True) as wait:
                s.stash_chunked_request(SimpleNamespace())
            wait.assert_not_called()


if __name__ == "__main__":
    unittest.main()
