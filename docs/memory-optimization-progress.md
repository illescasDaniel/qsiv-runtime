# Memory optimization experiments

2026-12-03, branch `main`. CUDA and Unix-socket binds work in the unrestricted session.
Measurements use the RTX 4070 Laptop GPU and PyTorch 2.11.0+cu130 with NVIDIA driver
620.73.04, local artifacts from QSIV revision `f1ee842daf758c0ab535cf7d281c85439d6e4b25`,
and the default graph stream overlap. Other desktop processes were active and free GPU
memory varied between runs. MB and GB are decimal.

The benchmark stages the hash-verified upstream sources in temporary copies and starts a
fresh process per variant. Both use the service's 1 GiB plan-cache setting. Each case records
free memory at entry, PyTorch allocated and reserved peaks, the first request and plan-build
times, individual warm replay times, raw logits, calibrated answers, and replay stability.
CUDA OOM cases are recorded individually. The same worker clears its plan cache after an OOM
and continues the sequence. A candidate-only success has no paired baseline output in that
run. The automated gate uses identical outputs, stable replay, at least one lower allocated
peak, no increase in allocated or reserved peaks, and at most 10% warm median slowdown across
fitting pairs. When a previous OOM changes which plans and relayouts are resident, the next
case still verifies correctness, while its peak represents a different cache history.

## 1. Share GDN and attention projection storage — accepted

The attention projection `y` is a contiguous view of the larger GDN projection allocation
`u`. GDN's side-stream reads join the main stream before the layer finishes, and the same is
true of attention. The evidence side stream only projects into `kvm` and separate evidence
buffers. Warm-up, capture, and repeated execution use the same plan-owned storage.

| State rows | Question slots | Rows per slot | Baseline meta storage | Candidate meta storage | Saved |
|---:|---:|---:|---:|---:|---:|
| 64 | 4 | 32 | 0.01662 GB | 0.01465 GB | 0.00197 GB |
| 32,768 | 4 | 32 | 2.38765 GB | 2.05079 GB | 0.33686 GB |
| 49,152 | 4 | 32 | 3.55062 GB | 3.04599 GB | 0.50463 GB |
| 65,536 | 4 | 32 | 4.73049 GB | 4.05809 GB | 0.67240 GB |
| 32,768 | 8 | 2,048 | 5.77765 GB | 5.27433 GB | 0.50332 GB |

The [meta storage comparison](memory-experiment-01-allocations.json) deduplicates
explicit buffer storages. It excludes loaded weights, CUDA graphs, and the allocator.

| Paired GPU run | Peak allocated, before → after | Peak reserved, before → after | Plan build | Warm median |
|---|---:|---:|---:|---:|
| 31,500 state tokens | 4.576 → 4.210 GB | 4.683 → 4.322 GB | 1.118 → 1.125 s | 0.561 → 0.586 s |
| 49,152 state tokens, fresh worker | 5.090 → 4.584 GB | 5.165 → 4.660 GB | 1.975 → 2.047 s | 0.826 → 0.860 s |

The [first unrestricted mixed-shape run](memory-experiment-01-gpu-rerun.json) matched
all 11 fitting outputs. Both variants hit OOM on 49,152 and 65,000 state tokens and on
the 65,536-total request. Short-case latency varied and reserved memory after the OOMs was
21 MB higher, so the first run failed the automated gate. The [fitting replay run](memory-experiment-01-gpu-fitting-replay.json)
passed across ten workloads, including mixed question types and calibration boundaries,
with 21 replays per case and a maximum warm slowdown of 4.4%. The
[fresh 49,152-state comparison](memory-experiment-01-gpu-isolated-49152.json) passed
with 15 replays and saved 505 MB allocated and reserved. The
[restricted-session result](memory-experiment-01-gpu.json) is preserved.

## 2. Initial memory-aware grouping — superseded

The prototype estimates resident plan storage and FP32 question partials against available
memory, then splits oversized groups within `logits`. It keeps original question indices
and the whole-request token count used by `decide` for calibration. Three baseline OOMs
completed with grouping. The 8-choice cases with 8,192 and 31,500 state tokens took 1.33 s
and 4.68 s warm. Seven long choices took 5.74 s warm. The 16,384-state 8-choice request
still failed after a preceding large plan. Both paired fitting cases used the original
group shapes and saved zero bytes. Numerical validation of changed group layouts followed
in the tiled trials.
[Grouping measurements](memory-experiment-02-gpu.json).

## 3. Evict cached plans before building a replacement — accepted

The production threshold uses a conservative lower bound of 40,000 bytes per row from
residual, normalized input and GDN scratch buffers. When it already exceeds the cache
budget, any previous plan would be evicted by the existing policy after construction.
The final candidate releases cached plans and unused allocator blocks before constructing
that replacement. It preserves cache hits and the existing OOM fallback.

On the 4,095-to-31,500 transition the [final trial](memory-experiment-03-gpu-release-cache.json)
saved 292 MB allocated and 312 MB reserved (4.322 → 4.010 GB reserved). The first plan
build took 1.136 → 1.306 s and warm replay took 0.582 → 0.583 s, with identical logits and
answers. The next 49,152-state case completed where the sequential baseline hit OOM. Its
outputs also exactly matched the separate, successful projection-sharing baseline above.
Afterward the small case matched numerically, with a higher reported peak because the
candidate started with the live 49,152 plan while the baseline had already cleared the
cache on OOM. The earlier prototypes [before allocator release](memory-experiment-03-gpu.json)
and [with a conservative threshold](memory-experiment-03-gpu-fitting.json) also saved
292 MB on the 31,500-state transition. Their automated gates recorded variation on small
cases. The acceptance decision uses the measured transition benefit, the fresh reference
for the newly fitting case, and the trade-off in cold plan-build time.

## 4. Finer state buckets — accepted

Added 40,960, 53,248, 57,344 and 61,440 state-row buckets between the original large
buckets. All added sizes preserve 4,096-row alignment. Six paired cases were stable and
matched bitwise at and around the affected boundaries. At 49,153 state tokens, the
bucket changed from 65,536 to 53,248. Peak allocated memory went from 5.597 to 4.832 GB,
peak reserved fell by 755 MB, plan build took 2.367 → 1.854 s, and warm replay took
1.113 → 0.875 s. A follow-up also matched all four cases across the 57,344 and 61,440
boundaries, saving 378 MB at 57,344 state tokens.
[Bucket measurements](memory-experiment-04-gpu.json) and
[upper boundary follow-up](memory-experiment-04-gpu-upper-boundaries.json).

## 5. Share additional scratch buffers — accepted

The FP8 MLP intermediate uses a byte view of the GDN projection allocation. The ordinary
attention Q/K/V buffers reuse GDN's Wb/Ub storage. Lower attention waits for its side
stream before the next GDN layer can reuse those views. The asynchronous evidence
projection uses separate outputs and its head-preparation launch writes no Q rows.
All six fitting pairs matched bitwise across five warm replays.

At 65,000 state tokens, allocated peak fell from 5.923 to 5.284 GB and reserved peak from
6.027 to 5.381 GB. Warm replay was approximately 1.019 s on both variants. An exactly
65,536-token mixed request completed at 5.444 GB allocated and 5.543 GB reserved where the
baseline OOMed. Its repeated output was stable. This run establishes a passing request at
the limit under the measured headroom. It supplies no paired raw output for that specific
input. [Scratch measurements](memory-experiment-05-gpu.json).

## 6. Project upper-layer evidence K/V on demand — accepted

Each upper attention layer projects the unchanged state rows into the shared K/V workspace
on the main stream before preparing its question rows. The three persistent per-layer
K/V pairs and the evidence-stream dependencies are removed from the execution schedule.
All six pairs matched bitwise across five warm replays. The 65,536-total request fell
from 5.376 to 4.972 GB allocated and 5.480 to 5.065 GB reserved. Median replay was
1.033 → 1.032 s. This also supplies a fitting paired reference for the exact-limit request
that succeeded only in the scratch-sharing variant in experiment 5.
[Evidence measurements](memory-experiment-06-gpu.json).

## 7. Tile question-attention queries — accepted

Successive tiles of up to 32 query blocks share one FP32 partial workspace. Global query
coordinates still select the original question slot and causal keys. Tile-local coordinates
index partial results, and each row keeps the existing state splits and combine order.
All six fitting pairs matched bitwise.

| Choice workload | Peak allocated, before → after | Peak reserved, before → after | Warm median |
|---|---:|---:|---:|
| Eight choices, 8,192 state tokens | 5.592 → 3.580 GB | 5.669 → 3.660 GB | 1.117 → 1.131 s |
| Eight choices, 16,384 state tokens | 5.964 → 3.951 GB | 6.038 → 4.045 GB | 1.660 → 1.672 s |
| Eight choices, 31,500 state tokens | OOM → 4.694 GB | OOM → 4.784 GB | 2.712 s |
| Seven long choices | OOM → 5.173 GB | OOM → 5.266 GB | 3.030 s |

The two newly fitting cases and the 8,192-state case exactly matched the earlier
grouped outputs from experiment 2. Tiling ran those three workloads in one original
group, with lower GPU peaks and shorter warm latency than the grouped runs.
[Query tiling measurements](memory-experiment-07-gpu.json).

## 8. Fewer attention splits — rejected

The prototype doubled the target state chunk size. It saved up to 272 MB allocated,
but changed raw logits in three of four cases. The largest observed absolute logit
difference was 0.366. At the exact request limit the largest probability difference
was 0.0128, and one 60-option Choice prediction changed in the medium-slot workload.
The original split policy stays active. [Split measurements](memory-experiment-08-gpu.json).

## 9. Expandable allocator segments — accepted

The native allocator had up to 1.203 GB of inactive split blocks in the mixed-shape
comparison, so an allocator trial was warranted. With expandable segments those
reported blocks went to zero. At the 65,536-total request, peak allocated memory fell
from 5.296 to 5.253 GB and reserved memory from 5.509 to 5.266 GB. The eight paired
cases matched bitwise, with at most 2.1% higher warm median latency. This is a separate
allocator effect on a mixed cache history. The standalone evidence trial used a
different history and recorded 4.972 GB allocated at the same token count.

The FP8 service process defaults to expandable segments on PyTorch 2.11.0, the
setup version used in the trial. It preserves any explicit allocator setting.
[Allocator measurements](memory-experiment-09-gpu.json).

## 2 follow-up. Memory-aware grouping with query tiling — accepted

Eight wide 255-option questions plus state reach exactly 65,536 rendered tokens while
padding the single upstream plan to 98,304 rows. The [first tiled grouping trial](memory-experiment-02-gpu-tiled-limit.json)
completed with two groups of four after the unsplit case ran out of memory. A rerun
against the full accepted baseline, including expandable segments, reproduced that
capacity gain with equal free device memory at case entry. The grouped case peaked
at 5.215 GB allocated and 5.222 GB reserved. Its cold plan build took 10.638 s and
median warm replay took 10.382 s.

The unsplit baseline supplied no output. An independent one-question-plan reference
matched all raw logits bitwise. Calibrating the reference with the **original
65,536-token total** also produced identical answers. The report keeps that check
separate from direct unsplit equivalence. The automated gate still records no
allocated improvement among its directly paired cases. The acceptance decision uses
the newly fitting workload, stable replay, and the independent reference.

Production estimates the tiled workspace and keeps the original groups when those
shapes fit. It discounts persistent weight relayouts from reclaimable cached memory.
The original question order and token total are preserved by upstream logits and
calibration. [Grouping and isolation measurements](memory-experiment-02-gpu-tiled-isolation.json).

## Production verification

The stock QSIV client launched the patched FP8 service through its usual Unix socket
using the existing GPU virtualenv. The loader exposed the patched Triton kernel signature.
Two mixed-type requests at exactly 65,536 tokens returned identical results. A separate
exact-limit request with eight 255-option Choices returned all eight probability vectors
in 21.14 s on its first call. A 65,537-token request returned `too_large`, the subsequent
short request matched its earlier result, and idle exit removed the socket.

These workloads reached the supported limit on the tested GPU. State streaming was
deferred after the simpler changes achieved that result. Available GPU memory still
depends on request shape, cached plans, and other processes.

## Quality gate

Ruff lint and format checks, mypy on `src` and `tests`, and the complete 176-test pytest
suite passed. The pinned engine, service, Triton source and weights retained their expected
SHA-256 hashes after the production check.

## Reproducing the experiments

From the checkout, with the installed GPU environment:

```bash
~/.local/share/qsiv-runtime/venv/bin/python scripts/benchmark_memory.py \
  --model-directory ~/.local/share/qsiv-runtime/model \
  --mode gpu \
  --output docs/memory-experiment-01-gpu-repeat.json
```

Choose a new output file. Use `--experiment` for one candidate and repeat `--baseline`
for already accepted changes. Use `--case` to select GPU cases in order, `--fresh-plans`
to measure standalone plans, or `--extended` to include additional bucket-boundary and
large-choice cases. Use `--isolation-check` with `--fresh-plans` to validate raw
outputs against single-question plans and calibrate the reference at the original
whole-request token count. The benchmark never installs a candidate. The service loads approved
changes from verified source in its own process using the artifacts prepared by setup.
The request limit remains 65,536 rendered tokens including questions.
