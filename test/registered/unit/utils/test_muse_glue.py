"""The switches of Muse Spark's joined launches: one that is set decides, the others follow the overlapping kernels."""

import importlib
import os
import unittest
from unittest.mock import patch

from sglang.srt.utils import muse_glue
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PARTS = ("RELAY", "CONST", "DRAFT", "VERIFY", "RNG", "HOST")


class TestMuseGlueSwitches(CustomTestCase):
    def tearDown(self):
        importlib.reload(muse_glue)

    def read(self, **env):
        """(``joined("ONE_D2H")``, the GLUE_ parts) in a process with these variables."""
        kept = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_MUSE_")}
        kept.pop("SGLANG_ROCM_MUSE_OVERLAP", None)
        with patch.dict(os.environ, {**kept, **env}, clear=True):
            importlib.reload(muse_glue)
            return muse_glue.joined("ONE_D2H"), [
                getattr(muse_glue, "GLUE_" + part) for part in PARTS
            ]

    def test_unset_follows_the_overlap(self):
        self.assertEqual(self.read(), (False, [False] * 6))
        self.assertEqual(self.read(SGLANG_ROCM_MUSE_OVERLAP="1"), (True, [True] * 6))

    def test_set_decides(self):
        on = dict(SGLANG_MUSE_ONE_D2H="1", SGLANG_MUSE_GLUE_FOLD="127")
        self.assertEqual(self.read(**on), (True, [True] * 6))
        off = dict(SGLANG_MUSE_ONE_D2H="0", SGLANG_MUSE_GLUE_FOLD="5")
        self.assertEqual(
            self.read(SGLANG_ROCM_MUSE_OVERLAP="1", **off),
            (False, [True, False, True, False, False, False]),
        )


if __name__ == "__main__":
    unittest.main()
