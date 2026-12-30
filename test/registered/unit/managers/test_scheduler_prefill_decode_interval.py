"""Tests for gating the prefill/decode interval on the running batch and on
chunked prefill."""

import threading
import unittest
from types import SimpleNamespace
from typing import List, Optional
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.prefill_delayer import (
    PrefillDelayer,
    RecentPrefillBatchSizeTracker,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_parallel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_scheduler(
    *,
    interval: int,
    min_bs: int,
    require_mlp_sync: bool = False,
    between_chunks: Optional[int] = None,
    full_bs: int = 0,
    least: int = 0,
    batches: int = 1,
) -> Scheduler:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.prefill_decode_interval = interval
    scheduler._prefill_decode_interval_remaining = 0
    scheduler.prefill_decode_interval_min_bs = min_bs
    scheduler.prefill_decode_interval_between_chunks = between_chunks
    scheduler.prefill_decode_interval_full_bs = full_bs
    scheduler.prefill_decode_interval_min = least
    scheduler.prefill_decode_interval_batches = batches
    scheduler._prefill_batches_in_a_row = 0
    scheduler.require_mlp_sync = require_mlp_sync
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    return scheduler


def _arm(scheduler: Scheduler) -> None:
    scheduler._arm_prefill_decode_interval(
        SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            is_extend_in_batch=True,
        )
    )


def _make_running_batch(batch_size: int, *, prefill_only: bool = False):
    return SimpleNamespace(
        batch_size=lambda: batch_size,
        is_empty=lambda: batch_size == 0,
        is_prefill_only=prefill_only,
    )


def _decode(scheduler: Scheduler) -> None:
    scheduler._arm_prefill_decode_interval(
        SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: False),
            is_extend_in_batch=False,
        )
    )


def _rounds(scheduler: Scheduler, batch_size: int) -> int:
    """Decode rounds between two prefills while ``batch_size`` requests run."""
    _arm(scheduler)
    rounds = 0
    while scheduler._should_defer_prefill(_make_running_batch(batch_size)):
        rounds += 1
    return rounds


class TestPrefillDecodeIntervalByBatchSize(unittest.TestCase):
    def test_interval_grows_with_the_running_batch(self):
        scheduler = _make_scheduler(interval=24, min_bs=4, full_bs=20, least=4)
        found = [_rounds(scheduler, n) for n in (3, 4, 12, 20, 64)]
        self.assertEqual(found, [0, 4, 14, 24, 24])

    def test_one_interval_without_it(self):
        scheduler = _make_scheduler(interval=12, min_bs=0)
        self.assertEqual([_rounds(scheduler, n) for n in (1, 20, 64)], [12, 12, 12])

    def test_shrinking_batch_admits_prefill_early(self):
        scheduler = _make_scheduler(interval=24, min_bs=0, full_bs=24)
        _arm(scheduler)
        for _ in range(10):
            self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(24)))
        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(11)))
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(11)))
        # the next prefill arms the interval anew
        self.assertEqual(_rounds(scheduler, 24), 24)


class TestPrefillDecodeIntervalBatches(unittest.TestCase):
    def test_interval_starts_behind_the_last_batch_in_a_row(self):
        scheduler = _make_scheduler(interval=3, min_bs=0, batches=2)
        _arm(scheduler)
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(8)))
        self.assertEqual(_rounds(scheduler, 8), 3)
        _arm(scheduler)
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(8)))

    def test_decode_between_two_prefills_starts_the_interval(self):
        scheduler = _make_scheduler(interval=3, min_bs=0, batches=2)
        _arm(scheduler)
        _decode(scheduler)
        for _ in range(3):
            self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(8)))
            _decode(scheduler)
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(8)))


class TestPrefillDecodeIntervalMinBs(unittest.TestCase):
    def test_large_running_batch_defers_prefill(self):
        scheduler = _make_scheduler(interval=2, min_bs=8)
        _arm(scheduler)

        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(8)))
        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(9)))
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(9)))

    def test_running_batch_shrinking_below_threshold_ends_interval(self):
        scheduler = _make_scheduler(interval=4, min_bs=8)
        _arm(scheduler)

        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(8)))
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(5)))
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)


class TestPrefillDecodeIntervalNothingDecodes(unittest.TestCase):
    # These use the default min_bs=0, where the interval applies at any batch size.

    def test_dp_defers_without_local_decode(self):
        # Under DP attention, peer ranks may still be decoding.
        scheduler = _make_scheduler(interval=2, min_bs=0, require_mlp_sync=True)
        _arm(scheduler)

        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(0)))
        running = _make_running_batch(3, prefill_only=True)
        self.assertTrue(scheduler._should_defer_prefill(running))
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(0)))


class _Prompt:
    """A request reduced to what admission spends on it: its uncached tokens."""

    pp_linker_verdict_pending = False
    extend_end = 0
    prefix_len = 0

    def __init__(self, rid: str, tokens: int):
        self.rid = rid
        self.tokens = tokens
        self.owner_list = None


def _make_tp_scheduler(
    *,
    interval: int,
    min_bs: int = 0,
    between_chunks: Optional[int] = None,
    chunk_tokens: int = 100,
    max_running: int = 128,
) -> Scheduler:
    """A scheduler without DP attention whose prefill planning is the admission
    order alone: one chunk budget a batch, the request between two chunks
    first, then the queue while the running batch has room, and nothing behind
    a request the budget cut."""
    s = _make_scheduler(interval=interval, min_bs=min_bs, between_chunks=between_chunks)
    s.scheduler_stage_metrics = None
    s.process_pending_chunked_abort = Mock()
    s._process_hicache_events = Mock()
    s.dllm_config = None
    s.enable_hisparse = False
    s.prefill_delayer = None
    s.waiting_queue = IndexedReqList(ListKind.WAITING)
    s.prefill_launched_reqs = IndexedReqList(ListKind.PREFILL_LAUNCHED)

    def plan_prefill(prefill_delayer_single_pass, running_batch):
        candidates = [s.chunked_req] if s.chunked_req is not None else []
        if not s._prefill_resume_only and running_batch.batch_size() < max_running:
            candidates += list(s.waiting_queue)
        budget = chunk_tokens
        took = []
        for req in candidates:
            if budget == 0:
                break
            tokens = min(budget, req.tokens)
            budget -= tokens
            req.tokens -= tokens
            took.append(f"{req.rid}:{tokens}")
            if req.tokens:
                if req.owner_list is not s.chunked_reqs:
                    move([req], s.chunked_reqs)
                break
            move([req], s.prefill_launched_reqs)
        if not took:
            return None, running_batch
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            is_extend_in_batch=True,
            took="+".join(took),
        )
        return batch, running_batch

    s._get_new_batch_prefill_raw = Mock(side_effect=plan_prefill)
    s.update_running_batch = lambda batch: batch
    s.dp_attn_adapter = Mock()
    s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = (
        lambda batch, need_sync=None: batch
    )
    s.dp_attn_adapter.maybe_convert_decode_to_extend.side_effect = lambda b: b
    s.ngram_embedding_manager = Mock()
    s.ngram_embedding_manager.prepare_for_forward.side_effect = lambda b, **_: b
    return s


def _run_passes(
    s: Scheduler, *, running: List[int], arrivals: Optional[dict] = None
) -> List[str]:
    """One scheduler pass per entry of `running` (the requests decoding in that
    pass); `arrivals` maps a pass to the (rid, tokens) queued before it. Returns
    what each pass ran: the prefill batch's "rid:tokens" rows, "decode" or "idle"."""
    ran = []
    for i, num_running in enumerate(running):
        for rid, tokens in (arrivals or {}).get(i, []):
            move([_Prompt(rid, tokens)], s.waiting_queue)
        batch = s.get_next_batch_to_run(_DecodingBatch(num_running), None).batch_to_run
        if batch is None:
            ran.append("idle")
        else:
            ran.append(batch.took if batch.forward_mode.is_extend() else "decode")
    return ran


class _CpuGroup:
    """A CPU group of DP ranks, one thread per rank. A collective completes
    only when every rank enters the same one, otherwise all of them fail, as a
    mismatched gloo collective does."""

    def __init__(self, world_size: int):
        self._barrier = threading.Barrier(world_size, timeout=10)
        self._entered = [None] * world_size
        self._thread = threading.local()
        self.log = [[] for _ in range(world_size)]

    def run(self, steps):
        errors = [None] * len(steps)

        def target(rank):
            self._thread.rank = rank
            try:
                steps[rank]()
            except Exception as e:
                errors[rank] = e

        threads = [
            threading.Thread(target=target, args=(r,)) for r in range(len(steps))
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return errors

    def collective(self, name, local):
        rank = self._thread.rank
        self.log[rank].append(name)
        self._entered[rank] = (name, local)
        self._barrier.wait()
        entered = list(self._entered)
        self._barrier.wait()
        if len({n for n, _ in entered}) > 1:
            raise RuntimeError(f"collective mismatch: {[n for n, _ in entered]}")
        return [row for _, row in entered]

    def delayer_all_gather(self, output, local, group=None):
        rows = self.collective("prefill_delayer", local)
        output.view(len(rows), -1).copy_(torch.stack(rows))


class _DecodingBatch:
    def __init__(self, num_reqs: int):
        self.reqs = [SimpleNamespace(finished=False) for _ in range(num_reqs)]
        self.forward_mode = SimpleNamespace(is_extend=lambda: False)
        self.is_extend_in_batch = False
        self.is_prefill_only = False
        self.batch_is_full = False

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return not self.reqs

    def filter_batch(self, reqs_to_exclude=()):
        pass


def _make_dp_rank(group, *, min_bs, delayer, waiting=0) -> Scheduler:
    """A DP-attention rank whose prefill planning only talks to the delayer:
    with `waiting` requests it asks to prefill and admits when allowed."""
    s = _make_scheduler(interval=2, min_bs=min_bs, require_mlp_sync=True)
    s.scheduler_stage_metrics = None
    s.process_pending_chunked_abort = Mock()
    s._process_hicache_events = Mock()
    s.enable_fpm = False
    s.dllm_config = None
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    s.enable_hisparse = False
    s.invariant_checker = Mock()
    s.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    s.prefill_delayer = delayer
    s.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(get_max_pool_usage=lambda: 0.5)
    )
    s.prefill_bs_tracker = RecentPrefillBatchSizeTracker()
    s.max_prefill_bs = 0
    s.max_running_requests = 8
    s.admitted = []

    def plan_prefill(prefill_delayer_single_pass, running_batch):
        if not waiting:
            return None, running_batch
        if prefill_delayer_single_pass is None or (
            prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=running_batch.batch_size(),
                max_prefill_bs=s.max_prefill_bs,
                max_running_requests=s.max_running_requests,
                waiting_queue_len=waiting,
            )
        ):
            s.admitted.append(waiting)
        return None, running_batch

    def mlp_sync(batch, need_sync=None):
        group.collective("mlp_sync", None)
        return batch

    s._get_new_batch_prefill_raw = Mock(side_effect=plan_prefill)
    s.update_running_batch = lambda batch: batch
    s.dp_attn_adapter = Mock()
    s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = mlp_sync
    s.dp_attn_adapter.maybe_convert_decode_to_extend.side_effect = lambda b: b
    s.ngram_embedding_manager = Mock()
    s.ngram_embedding_manager.prepare_for_forward.side_effect = lambda b, **_: b
    return s


class TestPrefillDecodeIntervalMinBsCollectives(CustomTestCase):
    """In the round after an extend, a DP rank at or above the min batch size
    defers prefill and a rank below it plans one. With the prefill delayer on,
    planning runs the delayer's all-gather, so the deferring rank must join it
    or the two ranks enter different collectives on the same group."""

    def setUp(self):
        super().setUp()
        self.enterContext(published_topology(tp_size=2, attn_dp_size=2))
        self.enterContext(
            get_parallel().override(
                tp_group=SimpleNamespace(cpu_group=None, device_group=None)
            )
        )
        self.group = _CpuGroup(world_size=2)
        self.enterContext(
            patch(
                "sglang.srt.managers.prefill_delayer.all_gather_single",
                side_effect=self.group.delayer_all_gather,
            )
        )

    def _delayer(self):
        return PrefillDelayer(max_delay_passes=30, token_usage_low_watermark=None)

    def _run_round_after_extend(self, ranks, running_sizes):
        for s in ranks:
            _arm(s)
        steps = [
            (lambda s=s, n=n: s.get_next_batch_to_run(_DecodingBatch(n), None))
            for s, n in zip(ranks, running_sizes)
        ]
        errors = self.group.run(steps)
        self.assertEqual(errors, [None, None])

    def test_ranks_on_either_side_of_min_bs_enter_the_same_collectives(self):
        ranks = [
            _make_dp_rank(self.group, min_bs=2, delayer=self._delayer())
            for _ in range(2)
        ]
        self._run_round_after_extend(ranks, running_sizes=[3, 1])

        # Rank 0 defers, rank 1 is below min-bs and plans a prefill.
        ranks[0]._get_new_batch_prefill_raw.assert_not_called()
        ranks[1]._get_new_batch_prefill_raw.assert_called_once()
        self.assertEqual(self.group.log[0], ["prefill_delayer", "mlp_sync"])
        self.assertEqual(self.group.log[1], ["prefill_delayer", "mlp_sync"])

    def test_deferring_rank_votes_nothing_prefillable(self):
        delayers = [self._delayer(), self._delayer()]
        ranks = [
            _make_dp_rank(self.group, min_bs=2, delayer=delayers[0], waiting=1),
            _make_dp_rank(self.group, min_bs=2, delayer=delayers[1], waiting=1),
        ]
        self._run_round_after_extend(ranks, running_sizes=[3, 1])

        # Only rank 1 can prefill, so the delayer holds it ("mixed") and both
        # ranks count the same delayed pass.
        self.assertEqual(ranks[1].admitted, [])
        self.assertEqual([d._curr_state.delayed_count for d in delayers], [1, 1])

    def test_min_bs_zero_ranks_defer_together_without_delayer_gather(self):
        ranks = [
            _make_dp_rank(self.group, min_bs=0, delayer=self._delayer())
            for _ in range(2)
        ]
        self._run_round_after_extend(ranks, running_sizes=[3, 1])

        for s in ranks:
            s._get_new_batch_prefill_raw.assert_not_called()
        self.assertEqual(self.group.log, [["mlp_sync"], ["mlp_sync"]])

    def test_no_delayer_adds_no_collective(self):
        ranks = [_make_dp_rank(self.group, min_bs=2, delayer=None) for _ in range(2)]
        self._run_round_after_extend(ranks, running_sizes=[3, 1])

        ranks[0]._get_new_batch_prefill_raw.assert_not_called()
        ranks[1]._get_new_batch_prefill_raw.assert_called_once()
        self.assertEqual(self.group.log, [["mlp_sync"], ["mlp_sync"]])


class TestPrefillDecodeIntervalBetweenChunks(CustomTestCase):
    """--prefill-decode-interval-between-chunks: the interval armed by a prefill
    batch that leaves a request between two chunks. Chunks hold 100 tokens."""

    # "a" needs three chunks; "b" and "c" queue behind it; "d" comes later.
    ARRIVALS = {0: [("a", 250)], 1: [("b", 20), ("c", 60)], 4: [("d", 30)]}

    def test_unset_keeps_the_interval_after_every_prefill_batch(self):
        s = _make_tp_scheduler(interval=3)
        self.assertEqual(
            _run_passes(s, running=[8] * 17, arrivals=self.ARRIVALS),
            ["a:100", "decode", "decode", "decode"]
            + ["a:100", "decode", "decode", "decode"]
            + ["a:50+b:20+c:30", "decode", "decode", "decode"]
            + ["c:30+d:30", "decode", "decode", "decode", "decode"],
        )

    def test_zero_defers_only_before_a_new_admission(self):
        s = _make_tp_scheduler(interval=3, between_chunks=0)
        self.assertEqual(
            _run_passes(s, running=[8] * 9, arrivals=self.ARRIVALS),
            # The early tail of "a" cannot start another prompt.
            ["a:100", "a:100", "a:50", "decode", "decode", "decode"]
            + ["b:20+c:60+d:20", "d:10", "decode"],
        )

    def test_tail_cannot_pass_its_short_interval_to_another_prompt(self):
        s = _make_tp_scheduler(interval=3, between_chunks=0)
        arrivals = {0: [("a", 150), ("b", 200), ("c", 200)]}
        self.assertEqual(
            _run_passes(s, running=[8] * 7, arrivals=arrivals),
            ["a:100", "a:50", "decode", "decode", "decode", "b:100", "b:100"],
        )

    def test_removed_chunk_preserves_decode_rounds_already_spent(self):
        s = _make_tp_scheduler(interval=3, between_chunks=1)
        arrivals = {0: [("a", 150), ("b", 20)]}
        self.assertEqual(
            _run_passes(s, running=[8, 8], arrivals=arrivals), ["a:100", "decode"]
        )
        # Model the empty slot seen by the gate after an abort is processed.
        s.chunked_reqs._leave([s.chunked_req])
        self.assertEqual(_run_passes(s, running=[8] * 3), ["decode", "decode", "b:20"])

    def test_failed_chunk_attempt_charges_one_decode_round(self):
        s = _make_tp_scheduler(interval=3, between_chunks=0)
        arrivals = {0: [("a", 150), ("b", 20)]}
        self.assertEqual(_run_passes(s, running=[8], arrivals=arrivals), ["a:100"])
        with patch.object(
            s,
            "_get_new_batch_prefill_raw",
            side_effect=lambda **kw: (None, kw["running_batch"]),
        ):
            self.assertEqual(_run_passes(s, running=[8]), ["decode"])
        s.chunked_reqs._leave([s.chunked_req])
        self.assertEqual(_run_passes(s, running=[8] * 3), ["decode", "decode", "b:20"])

    def test_value_is_the_interval_between_chunks_capped_by_the_interval(self):
        chain = {0: [("a", 250)]}
        for between_chunks, expected in (
            (1, ["a:100", "decode", "a:100", "decode", "a:50"] + ["decode"] * 4),
            (5, ["a:100"] + ["decode"] * 3 + ["a:100"] + ["decode"] * 3 + ["a:50"]),
        ):
            with self.subTest(between_chunks=between_chunks):
                s = _make_tp_scheduler(interval=3, between_chunks=between_chunks)
                self.assertEqual(
                    _run_passes(s, running=[8] * 9, arrivals=chain), expected
                )

    def test_full_running_batch_continues_the_chunks_and_holds_the_queue(self):
        s = _make_tp_scheduler(interval=3, between_chunks=0, max_running=8)
        move([_Prompt("a", 150)], s.chunked_reqs)
        self.assertEqual(
            _run_passes(s, running=[8, 8, 8, 8, 8, 8, 7, 7], arrivals={0: [("b", 20)]}),
            # The passes that admit nothing do not arm the interval again: "b"
            # goes in the first pass with a free slot.
            ["a:100", "a:50", "decode", "decode", "decode", "decode", "b:20", "decode"],
        )

    def test_changes_nothing_while_no_request_is_cut(self):
        bursts = {0: [("a", 60)], 1: [("b", 30), ("c", 30)], 2: [("d", 40)]}
        long_prompt = {0: [("a", 250)]}
        for name, min_bs, running, arrivals in (
            ("short prompts", 0, [8] * 12, bursts),
            ("empty queue", 0, [8, 8, 0, 0], None),
            ("nothing decodes", 0, [0] * 4, long_prompt),
            ("below min-bs", 4, [2] * 4, long_prompt),
        ):
            with self.subTest(scenario=name):
                unset, zero = (
                    _run_passes(
                        _make_tp_scheduler(
                            interval=3, min_bs=min_bs, between_chunks=between_chunks
                        ),
                        running=running,
                        arrivals=arrivals,
                    )
                    for between_chunks in (None, 0)
                )
                self.assertEqual(unset, zero)
        # What those traces are: requests that arrive during the interval share
        # one batch after it, and with nothing decoding there is no interval.
        self.assertEqual(
            _run_passes(
                _make_tp_scheduler(interval=3), running=[8] * 6, arrivals=bursts
            ),
            ["a:60", "decode", "decode", "decode", "b:30+c:30+d:40", "decode"],
        )
        self.assertEqual(
            _run_passes(
                _make_tp_scheduler(interval=3), running=[0] * 4, arrivals=long_prompt
            ),
            ["a:100", "a:100", "a:50", "idle"],
        )

    def test_dp_attention_keeps_the_synchronized_interval(self):
        for require_mlp_sync, expected in ((False, 0), (True, None)):
            with self.subTest(require_mlp_sync=require_mlp_sync):
                with published_topology(
                    prefill_decode_interval=3,
                    prefill_decode_interval_between_chunks=0,
                ):
                    s = Scheduler.__new__(Scheduler)
                    s.require_mlp_sync = require_mlp_sync
                    s.model_config = SimpleNamespace(is_multimodal=False)
                    with patch(
                        "sglang.srt.managers.scheduler.get_resolved_model_impl",
                        return_value=None,
                    ):
                        s.init_chunked_prefill()
                self.assertEqual(s.prefill_decode_interval_between_chunks, expected)


if __name__ == "__main__":
    unittest.main()
