"""Tests of the opt-in gfx1250 TP4 / EP4 grouped-MoE tile table of Muse Spark (the switch and the bundled rows).

No kernel runs; the AMD suite is needed because the module under test imports aiter."""

import csv
import os
import sys
import types

import pytest

from sglang.srt.environ import envs
from sglang.srt.rocm_muse_spark import mxfp4_moe
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd")

_KEY = "AITER_CONFIG_GROUPED_FMOE"
_BUNDLED = os.path.join(
    os.path.dirname(os.path.abspath(mxfp4_moe.__file__)),
    "configs",
    "gfx1250_tp4_ep4_a8w4_fmoe.csv",
)


@pytest.fixture
def chip(monkeypatch):
    """Stand-in for aiter's chip lookup; counts the calls and answers what the test sets."""
    state = types.SimpleNamespace(runtime="gfx1250", device="gfx1250", calls=0)

    def get_gfx_runtime():
        state.calls += 1
        return state.runtime

    def get_gfx_runtime_for_device(device):
        state.calls += 1
        return state.device

    chip_info = types.ModuleType("aiter.jit.utils.chip_info")
    chip_info.get_gfx_runtime = get_gfx_runtime
    chip_info.get_gfx_runtime_for_device = get_gfx_runtime_for_device
    for name in ("aiter", "aiter.jit", "aiter.jit.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip_info)
    monkeypatch.delenv(_KEY, raising=False)
    return state


def _configure(value):
    with envs.SGLANG_ROCM_MUSE_GFX1250_EP4_TABLE.override(value):
        mxfp4_moe.configure_ep4_grouped_table("cuda:0")


def test_switch_is_off_by_default(chip, monkeypatch):
    monkeypatch.delenv("SGLANG_ROCM_MUSE_GFX1250_EP4_TABLE", raising=False)
    assert envs.SGLANG_ROCM_MUSE_GFX1250_EP4_TABLE.get() == ""
    mxfp4_moe.configure_ep4_grouped_table("cuda:0")
    for value in ("", "0"):
        _configure(value)
    assert _KEY not in os.environ
    assert chip.calls == 0  # off does not even ask which chip this is


def test_one_registers_the_bundled_table_once(chip, monkeypatch):
    monkeypatch.setenv(_KEY, "/some/other/table.csv")
    _configure("1")
    assert os.environ[_KEY] == os.pathsep.join(("/some/other/table.csv", _BUNDLED))
    _configure("1")
    assert os.environ[_KEY] == os.pathsep.join(("/some/other/table.csv", _BUNDLED))


def test_other_chips_keep_their_rows(chip):
    chip.runtime = "gfx950"
    _configure("1")
    assert _KEY not in os.environ
    # aiter can serve gfx1250 rows to a gfx1250-strict device; the table was timed on gfx1250 only.
    chip.runtime, chip.device = "gfx1250", "gfx1250-strict"
    _configure("1")
    assert _KEY not in os.environ


def test_a_path_names_a_custom_table(chip, tmp_path):
    table = tmp_path / "rows.csv"
    table.write_text("gfx,cu_num,token\n")
    _configure(str(table))
    assert os.environ[_KEY] == str(table)


def test_a_missing_table_stops_the_load(chip, tmp_path):
    missing = str(tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError, match="SGLANG_ROCM_MUSE_GFX1250_EP4_TABLE"):
        _configure(missing)
    assert _KEY not in os.environ


def test_bundled_rows_are_the_ep4_buckets():
    with open(_BUNDLED, newline="") as f:
        rows = list(csv.reader(f))
    header, rows = rows[0], rows[1:]
    assert all(len(row) == len(header) for row in rows)
    rows = [dict(zip(header, row)) for row in rows]
    # Large batches keep the EP mask, under which aiter looks rows up with topk -1.
    assert [(int(row["token"]), row["topk"]) for row in rows] == [
        *((tokens, "8") for tokens in (8, 16, 32, 64, 128, 256)),
        *((tokens, "-1") for tokens in (8192, 16384, 32768)),
    ]
    for row in rows:
        # Two stage-2 LDS buffers can store stale bytes (see mxfp4_moe.py).
        assert int(row["num_buffer_stage2"]) >= 3
        # One EP4 rank of the 816B checkpoint: 64 local experts, top-8 routes, 4096-wide FP8 x MXFP4 experts.
        assert (row["gfx"], row["cu_num"]) == ("gfx1250", "")
        assert (row["model_dim"], row["inter_dim"]) == ("4096", "4096")
        assert row["expert"] == "64"
        assert row["q_dtype_a"] == "torch.float8_e4m3fn"
        assert row["q_dtype_w"] == "torch.float4_e2m1fn_x2"
        assert row["kernelName1"] == "grouped_gemm1_a8w4_tdm"
        assert row["kernelName2"] == "grouped_gemm2_a8w4_tdm"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
