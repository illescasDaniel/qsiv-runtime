<p align="center">
  <img src="https://raw.githubusercontent.com/illescasDaniel/qsiv-runtime/main/assets/icon.svg" width="96" alt="qsiv-runtime icon: a question-mark ring with probability bars">
</p>

# qsiv-runtime

[![CI](https://github.com/illescasDaniel/qsiv-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/illescasDaniel/qsiv-runtime/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/qsiv-runtime)](https://pypi.org/project/qsiv-runtime/) [![Python](https://img.shields.io/pypi/pyversions/qsiv-runtime)](https://pypi.org/project/qsiv-runtime/) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/illescasDaniel/qsiv-runtime/blob/main/LICENSE)

A small local decision model ([QSIV](https://huggingface.co/djinn-san/QSIV)) that answers typed questions about a
piece of text with probabilities: yes/no, pick one of several options, or grade on an ordered scale. This package runs it for you: one resident GPU service shared by every tool on
the machine, a stdlib-only client for your program, and `setup` / `doctor` commands. No key, no network at inference.

## How it works

<img src="https://raw.githubusercontent.com/illescasDaniel/qsiv-runtime/main/assets/how-it-works.svg" alt="Diagram: your program sends text and typed questions through the stdlib client over a private Unix socket to one shared GPU service running the QSIV model, which returns one probability per question. setup downloads the pinned weights once." width="800">

In text: your program calls `QSIVClient`, which (stdlib only) starts the shared GPU service if it is not running.
The service runs the QSIV model on the GPU and returns one probability in [0, 1] per question over a private Unix
socket. `setup` is the only step that downloads anything.

## Requirements

- Linux x86_64
- An NVIDIA GPU with compute capability 8.9 or higher (FP8); the `reference` runtime needs 8.0 or higher
- GPU memory for the service process (`fp8` runtime, four questions, measured per process with `nvidia-smi` on an
  8 GB RTX 4070 Laptop GPU): 1.7 GiB once loaded, then by state length 2.0 GiB (1K tokens), 2.2 GiB (4K), 2.5 GiB
  (8K), 3.1 GiB (16K), 4.2 GiB (32K) and 5.2 GiB (49K). After 30 s without requests the memory held for requests
  over about 4K tokens is given back: after a 32K-token request the service went from 4.2 GiB to 1.9 GiB (see
  `QSIV_RUNTIME_TRIM_SECONDS`). A state of about 65K tokens ran out of memory with 6.0 GiB free. Long `Choice`
  questions cost much more than yes/no ones (see "Typed questions" below). See
  [docs/manual-gpu-check.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/docs/manual-gpu-check.md)
- [uv](https://docs.astral.sh/uv/) and Python 3.12 for the isolated GPU environment that `setup` creates
- Several GB of disk and network access for `setup` only (never at inference)
- The client itself needs only Python 3.10 or newer and the standard library

## Install

Install with [uv](https://docs.astral.sh/uv/). Pick one of the two options:

**Per project** (the package goes into the repository's own environment; run commands with `uv run`; run `uv init`
first if the repository has no `pyproject.toml`):

```bash
uv add qsiv-runtime
uv run qsiv-runtime setup --dry-run   # print what would be created and downloaded
uv run qsiv-runtime setup             # create the GPU environment, download the pinned weights, verify the checksum
uv run qsiv-runtime doctor            # one line per check; exit code 0 only when everything is ready
```

**Global** (the `qsiv-runtime` command is available in every directory):

```bash
uv tool install qsiv-runtime
qsiv-runtime setup --dry-run
qsiv-runtime setup
qsiv-runtime doctor
```

Setup options (all optional):

- `setup --model-directory DIR`: where the weights go (default `~/.local/share/qsiv-runtime/model`).
- `setup --venv-directory DIR`: where the GPU virtualenv goes (default `~/.local/share/qsiv-runtime/venv`).
- `setup --dry-run`: print the plan and change nothing.
- `doctor --model-directory DIR`, `doctor --python PATH` (interpreter of the GPU virtualenv; needed after a custom
  `--venv-directory`, or set `QSIV_RUNTIME_PYTHON`), `doctor --runtime {fp8,reference}`, `doctor --verify` (also hashes
  the weights; slow).

Environment overrides (`QSIV_RUNTIME_MODEL_DIRECTORY`, `QSIV_RUNTIME_PYTHON`, `QSIV_RUNTIME_RUNTIME`, and others) are
listed in [docs/python-api.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/docs/python-api.md).

`setup` is the only code that downloads anything. It refuses before any download on an unsupported machine, verifies
the pinned SHA-256 of the weights, and writes an install marker only when everything succeeded. Default locations are
`~/.local/share/qsiv-runtime/model` and `~/.local/share/qsiv-runtime/venv` (an existing agemem install under
`~/.local/share/agemem/` is used when the defaults do not exist).

## Python API

```python
from qsiv_runtime import QSIVClient, QSIVUnavailable

questions = [
    "Does the script escalate privileges?",
    "Does the script modify files outside its own directory?",
]
try:
    with QSIVClient() as client:
        probabilities = client.decide('{"script": "rm -rf /var/lib/app"}', questions)
except QSIVUnavailable as exc:
    # exc.message is user-readable; exc.diagnostic.cause is one of qsiv_runtime.Cause
    print(exc.message, exc.diagnostic.hint)
else:
    flagged = [q for q, p in zip(questions, probabilities) if p >= 0.5]
```

`decide()` returns one probability per question. Typed questions (`ask()` with `Noul`, `Choice`, `Score`), the
error causes, timeouts, memory use per question and environment overrides are in
[docs/python-api.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/docs/python-api.md).

## Privacy and trust

Text stays on the machine: it goes only to a local service over a private Unix socket, and inference never downloads.
Details, the environment variables that are not passed to the service, and the limits are in
[docs/privacy-and-trust.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/docs/privacy-and-trust.md).

## Relation to agemem and aiscript

The service code is adapted from [agemem](https://github.com/illescasDaniel/agemem), which will later depend on this
package instead of its own copy; until then both share one GPU model by taking the same model lock.
[aiscript](https://github.com/illescasDaniel/aiscript) can use it as a local safety reviewer
(`reviewer_provider: qsiv`).

## Evaluation

Measured by hand on an 8 GB RTX 4070 Laptop GPU; the automated suite uses fakes and does not measure the model:

- Live checklist (setup, service, doctor, the 65,536-token limit) and GPU memory per state length, idle trim and typed
  questions: [docs/manual-gpu-check.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/docs/manual-gpu-check.md)
- Memory optimizations for long states, with the accepted and rejected experiments:
  [docs/memory-optimization-progress.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/docs/memory-optimization-progress.md) and
  [docs/memory-optimization-investigation.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/docs/memory-optimization-investigation.md)

The model's decision quality is not benchmarked in this repository: a very long input can dilute its signal (see
Privacy and trust), so keep your own static checks.

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check . && uv run mypy src tests && uv run pytest -q
```

Tests use fakes only (no GPU, no weights, no network). The live check on a real GPU is manual:
[docs/manual-gpu-check.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/docs/manual-gpu-check.md).

## License

MIT. QSIV (Apache-2.0) is downloaded by `setup`, not bundled; see [THIRD_PARTY.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/THIRD_PARTY.md).
