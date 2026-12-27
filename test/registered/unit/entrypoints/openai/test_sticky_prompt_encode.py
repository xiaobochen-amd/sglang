"""A conversation's prompts are encoded in the tokenizer worker that owns it.

The ids must not depend on which worker encodes them, the owner's segment cache
must be the one that fills, and a worker that is gone or does not answer must
cost a local encode, never a wrong or missing prompt.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest.mock

import pytest
import zmq
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sglang.srt.entrypoints.openai import parallel_prompt_encode as ppe
from sglang.srt.entrypoints.openai import sticky_prompt_encode as spe
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_WORDS = ["hello", "world", "turn", "one", "two", "answer"]
_SPECIALS = ["<|user|>", "<|assistant|>"]


def _tokenizer():
    backend = Tokenizer(
        models.WordLevel(
            vocab={w: i for i, w in enumerate(["[UNK]"] + _WORDS)}, unk_token="[UNK]"
        )
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_tokens(
        [AddedToken(t, normalized=False, special=True) for t in _SPECIALS]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


def _history(n):
    return "hello world " * (40 + n)


def _prompt(n):
    return f"<|user|>{_history(n)}<|assistant|>answer<|user|>turn"


class TestConversationKey(CustomTestCase):
    def test_turns_share_a_key_and_conversations_with_one_system_prompt_do_not(self):
        system = {"role": "system", "content": "tools and rules"}
        first = [system, {"role": "user", "content": "task one"}]
        later = first + [
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "next"},
        ]
        other = [system, {"role": "user", "content": "task two"}]
        self.assertEqual(spe.conversation_key(first), spe.conversation_key(later))
        self.assertNotEqual(spe.conversation_key(first), spe.conversation_key(other))
        self.assertIsNone(spe.conversation_key([system]))


class TestStickyPromptEncode(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.override(0)
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)
        self.run_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.run_dir, ignore_errors=True)
        self.tokenizers = [_tokenizer(), _tokenizer()]
        self.encoders = [
            spe.StickyPromptEncoder(t, self.run_dir) for t in self.tokenizers
        ]

    def _key_owned_by(self, address):
        for i in range(1000):
            key = i.to_bytes(8, "little")
            if self.encoders[0]._owner(key) == address:
                return key
        self.fail(f"no key maps to {address}")

    def test_every_worker_encodes_a_conversation_in_its_owner(self):
        for owner, other in ((0, 1), (1, 0)):
            key = self._key_owned_by(self.encoders[owner].address)
            text = _prompt(owner)
            for encoder in self.encoders:
                self.assertEqual(
                    encoder.encode(key, text, {}), self.tokenizers[0].encode(text)
                )
            owner_cache = ppe._segment_encoder_for(self.tokenizers[owner]).cache
            other_cache = ppe._segment_encoder_for(self.tokenizers[other]).cache
            self.assertIn(_history(owner), owner_cache)
            self.assertNotIn(_history(owner), other_cache)

    def test_an_owner_that_does_not_answer_costs_a_local_encode(self):
        silent = zmq.Context.instance().socket(zmq.REP)
        silent.setsockopt(zmq.LINGER, 0)
        silent.bind(f"ipc://{self.run_dir}/{os.getpid()}-silent.sock")
        self.addCleanup(silent.close)
        self.encoders[0]._listed_at = float("-inf")
        key = self._key_owned_by(f"ipc://{self.run_dir}/{os.getpid()}-silent.sock")
        text = _prompt(2)
        with unittest.mock.patch.object(spe, "_CALL_TIMEOUT_MS", 100):
            for _ in range(2):
                start = time.monotonic()
                ids = self.encoders[0].encode(key, text, {})
                self.assertEqual(ids, self.tokenizers[0].encode(text))
            # The second call skips the silent owner instead of waiting again.
            self.assertLess(time.monotonic() - start, 0.1)

    def test_a_dead_workers_socket_is_not_an_owner(self):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        open(os.path.join(self.run_dir, f"{dead.pid}-0.sock"), "w").close()
        self.encoders[0]._listed_at = float("-inf")
        self.encoders[0]._owner(b"\0" * 8)
        self.assertEqual(
            self.encoders[0]._peers, sorted(e.address for e in self.encoders)
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
