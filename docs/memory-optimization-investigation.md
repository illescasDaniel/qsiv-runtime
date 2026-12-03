# Memory optimizations for larger contexts

Investigation date: 2026-12-03. This records the initial inspection and estimates.
Subsequent CUDA measurements and runtime changes are in the
[experiment log](memory-optimization-progress.md).

## Findings

The main opportunity is reducing the upstream FP8 runtime's persistent plan buffers. The
wrapper already serializes inference, sets a 1 GiB plan-cache budget, and trims large cached
plans after a quiet period. These measures reduce retained memory, but do not shrink a single
large plan. The upstream cache budget is not a hard allocation limit: even an oversized plan
is retained, and new plans are constructed before older ones are evicted.

Recommended order:

1. Make question grouping memory-aware, preserving whole-request calibration.
2. Reuse buffers whose lifetimes do not overlap, starting with `u` and `y`.
3. Evict old plans before constructing a large replacement.
4. Investigate smaller state buckets and tiled question attention if further savings are needed.

The first and third changes concern service scheduling/cache policy. Buffer reuse and plan
layout changes belong in upstream QSIV or an explicitly maintained runtime patch; changing
an installed copy would not survive a fresh setup.

## Evidence and limits

Inspected the locally installed pinned QSIV source at revision
`f1ee842daf758c0ab535cf7d281c85439d6e4b25`, including `runtime/engine.py`,
`runtime/service.py`, `runtime/kernels_gemm.py`, `runtime/kernels_qsiv.py`,
`runtime/calibration.py`, and `constants.py`. The model-directory and installed
`runtime/engine.py` files are identical. Existing live measurements are in
[manual-gpu-check.md](manual-gpu-check.md).

New numbers below are analytical tensor-storage estimates, not new GPU measurements.
`nvidia-smi` could not communicate with the NVIDIA driver in this environment, so live
latency, allocation peaks, and numerical equivalence remain unverified. Estimates omit
weights, shared weight relayouts, allocator rounding/reservations, CUDA context/graph
overhead, and the tiny GEMM placeholder allocations. All MB/GB below are decimal
(1 GB = 1,000,000,000 bytes).

The supported request limit remains 65,536 actual rendered tokens, including questions.
Memory optimization alone does not establish support beyond that limit.

## Where memory goes

The upstream `Plan` allocates buffers for every padded row, even though GDN layers,
attention layers, and MLPs execute in different phases. Let:

- `G` = bucketed state rows;
- `NQ` = bucketed question count (1, 2, 4, or 8);
- `QB` = largest question's bucketed slot length;
- `T = G + NQ * QB`.

For a `(65536, 4, 32)` plan, the explicit tensor allocations are approximately:

| Allocation | Size |
|---|---:|
| GDN projection `u` (BF16, `T × 8192`) | 1,076 MB |
| GDN `Wb`, `Ub`, `Qg`, `Kd`, `ob` (five BF16 `T × 2048` arrays) | 1,345 MB |
| Attention projection `y` (BF16, `T × 5120`) | 672 MB |
| Attention `Qb`, `Kb`, `Vb` | 403 MB |
| Three upper-layer K/V pairs | 403 MB |
| FP8 MLP intermediate `h8` | 235 MB |
| Residual `x` and FP8 normalized input `xn8` | 202 MB |
| FP8 attention output `o8` | 134 MB |
| Evidence-memory K/V projection `kvm` | 134 MB |
| GDN chunk matrices/scales and recurrent state | 68 MB |
| Question-attention partials | 35 MB |
| RoPE tables, gate projections, input block, logits | 22 MB |
| **Total explicit plan buffers** | **4,730 MB** |

This is consistent with the earlier measured growth of roughly 71–73 kB per additional
padded state row. It does not imply that a 65K request fits in 4.73 GB: weights and the
other omitted costs still need memory. The example is a plan shape; an actual state of
65,536 tokens plus questions would exceed the request limit.

## 1. Memory-aware question grouping

Upstream `plan_groups` chooses one or two groups using a latency model, rather than a
memory limit. Long questions have a second substantial cost: FP32 split-attention partials.
Their combined storage is:

```text
(NCH + 1) × NQ × QB × ATT_HEADS × (ATT_HD + 2) × 4 bytes
```

`ATT_HEADS = 8`, `ATT_HD = 256`; `NCH` is the state split count selected by `Plan`.
The existing cap can still allow about 2.7 GB of partials for long question slots.

| Plan shape | Explicit plan buffers | Attention partials alone |
|---|---:|---:|
| `(32768, 8, 2048)` | 5.78 GB | 2.30 GB |
| `(32768, 1, 2048)` | 2.77 GB | 0.29 GB |
| `(1024, 8, 8192)` | 7.32 GB | 2.71 GB |
| `(1024, 1, 8192)` | 0.98 GB | 0.34 GB |

The shapes illustrate allocation requirements, not validation of arbitrary requests.
For example, seven roughly 7.6K-token questions fit the actual token limit with a short
state, yet question-count padding produces eight slots in the second-to-last row.

Sequential groups can reuse a single plan when shapes match. When shapes differ, discard
previous oversized plans before constructing the next; otherwise old/new overlap can
erase the benefit. The cost is repeating state processing, potentially once per question.
Prefer the largest group that fits with measured headroom, with latency as a secondary
objective. This primarily helps large or mixed question sets; it does little for one long
state with a few short questions.

**Calibration caveat:** `QSIVService.decide` calls `_temp(type, total)` with the whole
request's token count. Calling `decide` separately for each subgroup can select different
length-band temperatures and change final probabilities. Group within the original
`logits` execution, then calibrate once with the original total. Preserve question order,
templates, candidate labels, and whole-request validation. Although question isolation is
an upstream contract, compare both raw logits and calibrated outputs on the target GPU.

## 2. Reuse phase-local buffers

The simplest candidate is aliasing attention projection `y` onto the larger GDN projection
allocation `u`. These projections are consumed in separate layer phases. Their consumers
expect different contiguous row strides, so create separate contiguous views of the same
flat storage, rather than slicing columns of a two-dimensional array with the wrong stride.

For `(65536, 4, 32)`, this removes `T × 5120 × 2 = 672,399,360` bytes, about **0.67 GB**.
At `(49152, 4, 32)`, the same saving is about **0.50 GB**.

Further candidates are the MLP intermediate and the ordinary attention Q/K/V buffers
sharing GDN scratch storage. Their separate allocations total another 0.64 GB at the
65K plan shape. This is a candidate storage reduction, not a validated combined saving:
perform a complete lifetime/stream audit before designing the shared arena.

Do not alias away the residual state, concurrently used inputs and outputs, or upper-layer
evidence K/V that the memory side stream prepares ahead of consumption. Keep views alive
for every CUDA-graph replay and verify warm-up, capture, and repeated execution. Buffer
reuse should preserve arithmetic, but synchronization mistakes can cause silent corruption.

Simply setting `QSIV_OVERLAP` to disable concurrency does not reduce allocations: `Plan`
still constructs all of them. A separate serial-memory design could compute upper-layer
evidence K/V on demand into one reusable pair, saving about 0.27 GB at the 65K shape, at
the expense of overlap and with additional scheduling changes.

## 3. Evict before building a replacement

`QSIVService._runner` constructs `Runner(Plan(...))` before evicting cached plans against
the budget. It retries after clearing the cache on OOM, but that incurs a failed allocation
attempt and does not reduce the new plan's own footprint.

Estimate the incoming plan size, evict enough old plans first, collect unreachable runners,
then release unused allocator cache if needed before construction. Retain the existing OOM
fallback because an estimate cannot account for every allocation or another GPU process.
This helps transitions between different large shapes; it cannot make an intrinsically
oversized single plan fit. Reducing the existing idle-trim delay also changes retention,
not the peak of an active request.

## 4. Finer state buckets

The largest state buckets are 32,768, 49,152, and 65,536. A state of 49,153 tokens jumps
to the final bucket. For an approximately 50K-token state, an additional 53,248-row bucket
would remove about **0.88 GB** of explicit buffers with four short questions, based on the
same allocation formulas.

This does not help inputs already near 65K. It adds plan shapes, compilation/capture work,
and cache churn. Preserve chunk/tile alignment and test around each boundary. New buckets
can change attention splitting, padding alignment, and shape-specific GEMM choices, so
bitwise equivalence must be demonstrated rather than assumed.

## 5. Larger runtime changes

- **Tile question-attention queries.** Reuse partial storage for a subset of query blocks,
  keeping the existing state split and per-row reduction order. This can reduce the large
  partial buffers without lowering precision, but requires kernel indexing, launch, and
  CUDA-graph changes. More launches trade latency for memory.
- **Reduce state-attention split count.** This also shrinks partials, but changes floating
  point reduction order. Treat it as a numerical change and recheck calibration/accuracy.
- **Stream state processing.** Potentially replaces full-state GDN scratch with bounded
  working storage, while retaining evidence needed by questions. Carry convolution and
  recurrent state, local-attention history, token positions, and evidence correctly. This
  is an architectural execution rewrite, not a wrapper switch or text chunking shortcut.

## Lower-priority approaches

- `empty_cache()` releases unused allocator memory, not live plan buffers. The wrapper
  already uses it after idle trim. Calling it more often cannot eliminate the 4.73 GB plan.
- Allocator tuning may help fragmentation; first inspect allocated versus reserved memory
  and a memory snapshot. Do not expect it to eliminate explicit tensor storage.
- CUDA-graph pool sharing alone does not merge these buffers: `Plan` allocates them before
  capture. Arbitrary LRU replay order also needs more care than the documented ordered
  pool-sharing example.
- FP8 weights are already in use. Further weight compression/offloading targets fixed
  memory rather than the dominant context-dependent scratch and changes kernels or
  numerical behavior. Quantizing the BF16/FP32 scratch also requires accuracy validation.
- Input truncation, summarization, and independently scoring text chunks change semantics.
  They are unsuitable as transparent memory optimizations.

## Validation before implementation is accepted

On the real target GPU, use isolated manual checks outside the fake-only test suite:

1. Record driver/runtime versions, free GPU memory, and the exact source revision.
2. Compare fresh processes and warm mixed-shape sequences; report tensor allocated peak,
   allocator reserved peak, process GPU usage, plan-build time, and warm latency separately.
3. Include state lengths around 32,768, 49,152, and new bucket boundaries, a valid near-limit
   request, all question counts, mixed lengths, long Choices, and calibration-band boundaries.
4. Compare raw logits and calibrated answers against the unmodified runtime; check question
   isolation, order, and repeated graph replay. For storage-only changes, require bitwise
   equivalence. Evaluate accuracy/calibration explicitly for numerical changes.
5. Exercise OOM recovery, alternating plan shapes, idle trim, and a short request after a
   large one. Confirm a fresh `setup` installs the intended maintained implementation.

Existing measurements show signal dilution on some long safety-review inputs. Making a
request fit does not by itself improve the model's long-context decision quality.

## References

- [Pinned QSIV source](https://huggingface.co/djinn-san/QSIV/tree/f1ee842daf758c0ab535cf7d281c85439d6e4b25/qsiv/runtime)
- [QSIV model card](https://huggingface.co/djinn-san/QSIV)
- [PyTorch CUDA memory management and graph memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [Existing manual GPU measurements](manual-gpu-check.md)
