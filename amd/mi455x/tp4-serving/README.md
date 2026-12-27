# Muse Spark Open on 4x MI455X (TP4 / EP4): the SGLang side

## Current best TEP8 c=1 configuration (2026-12-26)

This branch contains the SGLang side of the best measured TEP8 c=1 configuration (TP 8 + EP 8 on 2 nodes x 4 MI455X, one
request at a time): AgentX c=1 P90 938.0 tok/s/user, 3,507 tok/s/chip, GSM8K-200 0.975 [M, 2026-12-26]. That was measured
before the merge, on `mi455x/tp4-serving` 310bd22370 over SGLang `afeee9ccff`. The launch, the env files,
the bench commands and the result are in the sgl-amd-mono fork, branch `mi455x/tp4-mono`, directory
`scripts/muse_tp8/repro/c1_best_1226/` (README.md there). The sections below describe the earlier TP4 build.

## TP4 build

The commits below come from `mi455x/tp4-serving` of JohnQin-llm/sglang-amd, now merged here, so that repository is no
longer needed. Together with the sgl-amd-mono monokernels they serve Muse Spark Open 816B (Quark MXFP4) with the DFlash2
draft on one node of 4x MI455X (gfx1250).

The monokernels, the launch scripts and the full guide live in the sgl-amd-mono fork, branch `mi455x/tp4-mono`:

- `sgl_amd_mono/muse_spark/README.md`: what the launches cover, widths, numerics, results, limits.
- `scripts/muse_spark_tp4/`: `launch.sh` (one server for every measured point), the environment files,
  `sglang_overlay.sh`, and the AgentX client with the InferenceX metric (`agentx.sh`, `agx_req.py`).

## Commits

| Commit | What |
| --- | --- |
| stock-path per-layer kernels | QKV + gate projection with QK-norm / RoPE / FP8 cache store, the norm-residual boundary kernel, the gfx1250 decode GEMM table and o_proj small-M kernel, verify attention splits, MoE align / BF16 expert tile / routing glue, and the FP8 joint router (off) |
| DFlash2 draft-side kernels | draft split-KV attention, the draft selection in five launches, the draft fc on the row-major split-K launch |
| eager-section folds | fewer launches and host syncs between the target and draft CUDA graphs (verify commit, draft prep, KV commit, verify metadata, one D2H, one all-gather, full embedding table, no dead event records) |
| sharded pooler / unpooler, per-N lm_head, MoE warm-up | the pieces the c=32 point adds: router pooler / unpooler split over TP4, lm_head split-K configs at 17-64 rows, the A8W4 MoE warm-up at load |
| prefill attention and projection kernels | full-layer FP8 extend over a cached prefix on the FlyDSL varlen kernel, split-KV for short extends over long prefixes (FP32 partials), FP8 Ulysses QKV + gate / O prefill projections, TunableOp rows for the BF16 prefill GEMMs |
| verify lm_head argmax fold, one-launch draft prep | the verify lm_head folds the logit scale and the softcapped argmax partials into its epilogue; the decode draft prep in one launch; the normalized embedding table published for the monokernel verify prologue; draft selection reads the anchor ids with their stride; eager streaming of a reply's first tokens (off); the one-gather fill off where the draft instance replaces its fc projection; `SGLANG_MUSE_PREP_TRIM` removed |
| chat prompt segment cache and sticky encode | the token ids of a rendered chat prompt's segments cached per tokenizer, the encode of a conversation's prompts in the tokenizer worker that owns it, text-only prompts decoded lazily, an optional per-request encode log |

Almost every new knob defaults to stock behavior; the exceptions are listed under Defaults below. These changes
also apply without a knob:

- The DFlash draft's QKV / down / gate-up `nn.Linear` calls at up to 64 rows run on aiter's tgemm instead of the
  row-major launch. This affects the draft only.
- The lm_head split-K takes per-N configs for the TP4 head shard at 17-64 rows. These keep the same K order and are
  bitwise.
- `SGLANG_MUSE_QKV_FUSED=1` routes 17-32 rows to the streaming kernel. This is bitwise.
- gfx1250 sequence-parallel prefill reads `rocm_muse_spark/configs/gfx1250_prefill_gemm_tunableop.csv`: its BF16
  GEMMs at the listed shard shapes take the hipBLASLt / rocBLAS solution TunableOp picked (lookups only, no tuning).
  Prefill only; the solution, and so the K order, can differ from the default heuristic's.
- Chat prompts: the segment-id cache (under the existing `SGLANG_PARALLEL_PROMPT_ENCODE`), the sticky encode with
  several tokenizer workers, and the lazy decode of text-only prompts. Host side only: the token ids are the same.

## Deploying

Mount this checkout's whole `python` directory over the image's `/sgl-workspace/sglang/python`, then start the server with
`launch.sh` from the sgl-amd-mono branch, which sources the knobs below. Do not use that branch's `sglang_overlay.sh` or
`apply_sglang.sh`: they copy single files over SGLang `afeee9ccff`, and this branch is on a newer SGLang.

Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN`, benchmarks only) always runs the real sampled verify and applies the forced
length after it. `SGLANG_OPT_DFLASH_SPARSE_VERIFY=1` runs that verify on each row's top-k instead of the gathered logits.

## Knobs

The served values are in the sgl-amd-mono branch `mi455x/tp4-mono`: `scripts/muse_spark_tp4/env/sglang.env` (these
SGLang knobs) and `env/mono.env` (the monokernel knobs), the same at every measured point. They are the source of
truth; its `sgl_amd_mono/muse_spark/README.md` has the results table. This table says what each knob does and its
numerics against stock SGLang.

| Knob | What | Numerics |
| --- | --- | --- |
| `SGLANG_MUSE_COMPACT_REBUILD_FUSED` | compact draft lengths and the req-to-token rebuild in one launch | bitwise |
| `SGLANG_MUSE_SET_KV_ONE_LAUNCH` | draft KV commit: per-layer FP8 prefix-valid writes as one launch | bitwise |
| `SGLANG_MUSE_SCHED_ON_FORWARD_STREAM` | scheduler GPU work on the forward stream | bitwise |
| `SGLANG_MUSE_VERIFY_COMMIT_FUSED` | greedy verify commit (cross-rank argmax merge, accept / bonus, relay writes) in one launch | bitwise |
| `SGLANG_MUSE_DRAFT_PREP_FOLD` | cached draft `num_token_non_padded` | bitwise |
| `SGLANG_MUSE_KVPROJ_SUM_FOLD` | draft KV projection split-K sum inside the norm / RoPE kernel | bitwise |
| `SGLANG_MUSE_VERIFY_META_FOLD` | verify metadata (page tables, KV lengths, qo_indptr) in one launch | bitwise |
| `SGLANG_MUSE_ONE_D2H` | one device-to-host copy for accepted tokens and lengths | bitwise |
| `SGLANG_MUSE_DRAFT_SELECT_GFX1250` | DFlash2 draft selection in five launches | bitwise |
| `SGLANG_MUSE_DRAFT_FULL_EMBED` | draft block embedding from a gathered, normalized full table (about 3.1 GiB per GPU), also published for the monokernel verify prologue | bitwise (a -0.0 in the table is logged; the prologue checks the table's rows against the lookup) |
| `SGLANG_MUSE_DRAFT_PREP_ONE` | the decode draft prep (block prep, noise embedding, compact rebuild) in one launch; with `COMPACT_REBUILD_FUSED` and `DRAFT_FULL_EMBED` | bitwise |
| `SGLANG_MUSE_LMHEAD_ARGMAX` | verify lm_head with the logit scale and the softcapped argmax partials in its epilogue; the accept runs only the final reduction | bitwise |
| `SGLANG_MUSE_NO_DEAD_EVENTS` | no GPU event records that nothing waits on | bitwise |
| `SGLANG_MUSE_ONE_GATHER`, `_ONE_GATHER_MERGE` | argmax rows and the draft fc slice in one all-gather | draft only. Off where the draft instance replaces its fc projection, as the sgl-amd-mono draft kernels do at TP4 (every `launch.sh` point), so under the launch scripts it has no effect; elsewhere bitwise against SGLang's own fc projection |
| `SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY`, `SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS`, `SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH` | existing SGLang options | bitwise |
| `SGLANG_PF_EXTEND_PAGED_FLY` | full-layer FP8 extend over a cached prefix on the FlyDSL varlen kernel (Muse P numerics: P biased by 2^8, rescale threshold 0) after a per-layer gather of each request's keys; extends of 256+ new tokens with 8192+ keys in the longest sequence | prefill only; not bitwise against the Triton extend, the same error against float64 |
| `SGLANG_PF_EXTEND_SPLIT_KV`, `_SPLIT_KV_F32` | split-KV for short extends over long prefixes (prefix segments as extra non-causal batches), partials merged by LSE in FP32 | prefill only; relative L2 error against float64 0.17 %, as the unsplit kernel (BF16 partials, `_F32=0`: about 0.24 %) |
| `SGLANG_PF_ULYSSES_FP8` | Ulysses QKV + gate / O prefill projections on FP8 copies (per-row activations, per-channel weights) on aiter's WMMA preshuffle a8w8 GEMM | prefill only; FP8 rounding of these projections, as MI355X's prefill dense FP8 recipe; decode / verify unchanged |
| `SGLANG_ROCM_MUSE_ULYSSES_PIPELINE` | existing option (default 1): the Ulysses all-to-alls in row chunks overlapped with the projections | - |
| `SGLANG_LOG_CHAT_PROMPT_ENCODE` | one WARNING-level log line a chat request with its prompt render and encode time | logging only |
| `SGLANG_ROCM_MUSE_GFX1250_MOE_WARMUP` | A8W4 MoE prefill variants built at load | startup only |
| `AITER_CONFIG_GROUPED_FMOE` | grouped-MoE tile table for TP4 / EP4 A8W4 (in the sgl-amd-mono branch's `scripts/muse_spark_tp4/cfg/`); at MRR 1 the stock MoE runs only in prefill | tile choice |
| `SGLANG_MUSE_QKV_TDM`, `_QKV_SPLIT_EPI` | QKV + gate projection: TDM split-K partials and split epilogue at up to 16 rows | bitwise |
| `SGLANG_MUSE_QKV_FUSED` | streaming partials at 17-32 rows | bitwise |
| `SGLANG_MUSE_NORM_RESIDUAL_HOIST` | hoisted-load norm-residual boundary kernel | bitwise |
| `SGLANG_GFX1250_DECODE_GEMM`, `_SHAPES` | gfx1250 decode GEMM table for these shapes | float64 error equal to stock |
| `SGLANG_MUSE_OPROJ_SMALL_M` | o_proj small-M kernel at 1-64 rows | float64 error equal to stock |
| `SGLANG_MUSE_VERIFY_FULL_SPLITS`, `_SWA_SPLITS` | verify attention split counts at one sequence | reduction order |
| `SGLANG_MUSE_VERIFY_FULL_FP8_SMALL` | full layers at one sequence in exact BF16 QK / PV instead of FP8 Q / P | error about 12x lower than stock's |
| `SGLANG_MUSE_ALIGN_SMALL_VEC`, `SGLANG_MUSE_BF16_SMALL_GFX1250`, `SGLANG_ROCM_MUSE_GFX1250_MOE_GLUE` | MoE: vectorized small-M align, BF16 expert small tile (layers 0 / 61), one-launch routing and quant glue | bitwise |
| `SGLANG_MUSE_DRAFT_ATTN_SPLITS`, `_BLOCK_N`, `_MAX_BS` | draft split-KV attention at up to 2 requests | draft only, at most 1 BF16 ulp |
| `SGLANG_MUSE_FC_TP4_ROWMAJOR` | draft fc slice on the row-major split-K launch | draft only, rounding |
| `SGLANG_MUSE_GFX1250_SHARDED_PROJ`, `_SHARDED_PROJ_EXACT` | router pooler / unpooler split over TP4, gathered inside the consumer kernels with bounded polls | fast mode: fixed-order K split, error against float64 about 6x lower than stock's; `EXACT=1` is bitwise |

`launch.sh` also sets these existing SGLang / ROCm options: `SGLANG_OPT_SCHEDULER_SHM_SYNC=1` and
`HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`.

`launch.sh` runs one request at a time (MRR 1), so every decode and verify step runs the monokernel graph and the
stock-path decode / verify knobs take effect only with more running requests (its `MRR=8` setting).

### Defaults

Code defaults that differ from 0 / unset:

- `SGLANG_MUSE_QKV_FUSED=1`.
- `SGLANG_ROCM_MUSE_GFX1250_MOE_WARMUP`: a row list; `0` disables it.
- `SGLANG_MUSE_DRAFT_ATTN_MAX_BS=2`.
- `SGLANG_MUSE_VERIFY_SPLITS_MAX_SEQS=1`.
- `SGLANG_PF_EXTEND_SPLIT_KV_F32=1` (FP32 split partials, with `SGLANG_PF_EXTEND_SPLIT_KV=1`).
- `SGLANG_PF_EXTEND_WARMUP=1`: with the paged FlyDSL extend on, its launches compile at init instead of in the
  first long prefill. Startup only.
- `SGLANG_ENABLE_STICKY_PROMPT_ENCODE=1`: with several tokenizer workers, a long chat prompt is encoded in the
  worker its conversation picks; any failure encodes locally. The token ids do not depend on the worker.

### Opt-in knobs not served

- `SGLANG_STREAM_EAGER_HEAD_TOKENS=N`: a streamed request is flushed after every step until N of its tokens are
  sent, so the first visible content after a channel header the reasoning parser holds back is not held for a
  whole stream interval. Output tokens unchanged.
- `SGLANG_ROCM_MUSE_GFX1250_EXTEND_FLY=1`: the prefix-free FlyDSL extend (slower than the Triton extend except on
  full layers from about 16K tokens).
- `SGLANG_MUSE_FP8_JOINT_GFX1250`: the FP8 joint router / pooler at up to 16 rows. It changes numerics.
- `SGLANG_MUSE_SHARDED_PROJ_EXACT=1`: test mode.
- `SGLANG_MUSE_OPLOG`, `SGLANG_PF_KV_DUMP`: debug only (a per-rank log of two decode steps' eager ops; one
  extend's FP8 K / V cache rows).

## Limits

- The kernels target gfx1250 at TP4 / EP4; the knobs were measured only there.
