# qsiv-runtime

A small local decision model ([QSIV](https://huggingface.co/djinn-san/QSIV)) that answers typed questions about a
piece of text with probabilities: yes/no, pick one of several options, or grade on an ordered scale. This package runs it for you: one resident GPU service shared by every tool on
the machine, a stdlib-only client for your program, and `setup` / `doctor` commands. No key, no network at inference.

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

```bash
uv tool install qsiv-runtime        # or: pip install qsiv-runtime
qsiv-runtime setup --dry-run        # print what would be created and downloaded
qsiv-runtime setup                  # create the GPU environment, download the pinned weights, verify the checksum
qsiv-runtime doctor                 # one line per check; exit code 0 only when everything is ready
```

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

`decide(state, questions)` returns one probability in [0, 1] per question (at most 8), in order. The client is lazy:
nothing happens until the first call, then it checks the machine, connects to the shared service and starts it if
absent. Every failure is a `QSIVUnavailable` (never a traceback) with a `diagnostic.cause`: `no_gpu`,
`not_installed`, `startup_failed`, `service_exited`, `model_in_use`, `invalid_answer`, `unsafe_directory`,
`bad_checksum`, `too_large`, `timeout`. Treat any of them as "not reviewed" (fail closed).

### Typed questions: yes/no, choice and score

`ask(state, questions)` takes up to 8 `Noul`, `Choice` and `Score` questions, mixed freely, and answers them in one
model call, one typed answer per question in order:

```python
from qsiv_runtime import Choice, Noul, QSIVClient, Score

with QSIVClient() as client:
    failed, first, severity = client.ask(
        open("deploy.log").read(),
        [
            Noul("Did the deploy at 14:02 fail?"),
            Choice("Which service failed first?", ["api", "db", "cache"]),
            Score("How severe is the incident?", ["none", "minor", "major", "critical"]),
        ],
    )
# failed:   NoulAnswer(p_true, decision, confidence)
# first:    ChoiceAnswer(index, option, probabilities, confidence)
# severity: ScoreAnswer(level, label, expected, uncertainty, probabilities, confidence)
```

| Question | Takes | Answer |
| --- | --- | --- |
| `Noul(text)` | a yes/no question | `p_true` (probability of yes), `decision` (`p_true >= 0.5`), `confidence` |
| `Choice(text, options)` | 2 to 255 options | `index` and `option` of the most probable one, `probabilities` per option, `confidence` |
| `Score(text, levels)` | 2 to 26 levels, lowest first | most probable `level` and its `label`, `expected` (probability-weighted level), `uncertainty` (std), `probabilities`, `confidence` |

With only one kind of question the result is typed precisely (`list[NoulAnswer]`, `list[ChoiceAnswer]` or
`list[ScoreAnswer]`); mixed, it is `list[Answer]` (narrow with `isinstance`). Too few or too many options, levels or
questions raise `ValueError` before anything starts; a single string where options are expected raises `TypeError`.
Each answer is checked against its question (type, one probability per option or level, each in [0, 1], summing to
1), and option and level names are taken from your question, never from the reply. `decide()` stays as it is: plain
yes/no questions in, probabilities out. A question block is limited to 8,192 tokens by the model; very long option
lists can exceed it and then fail as `startup_failed`.

GPU memory grows with the questions as well as the state: the model reserves room for every question at the size of
the longest one, and for 1, 2, 4 or 8 questions (7 count as 8). Measured with a 1K-token state (same GPU as above):
8 yes/no questions 2.2 GiB, 8 `Choice` questions of 10 options 2.2 GiB, one of 255 short options (about 1.9K tokens)
2.4 GiB, 8 of 255 short options 3.9 GiB, one of 255 long options (about 7.6K tokens) 3.0 GiB. Seven 7.6K-token
`Choice` questions ran out of memory with 6.1 GiB free, and so did a 32K-token state with 8 questions of 255 short
options, although a 49K-token state with yes/no questions fits. On a small GPU, keep long option lists short or ask
them in separate calls.

Timeouts: service startup 120 s, idle exit 300 s, one request 60 s. A service that exits mid-request is restarted
once; nothing else is retried. After 30 s without requests the service drops its cached plans for requests over about
4K tokens (state plus questions) and gives that GPU memory back (the next long request rebuilds its plan, about 0.3
to 3 s); the model stays loaded until idle exit.

Environment overrides: `QSIV_RUNTIME_MODEL_DIRECTORY`, `QSIV_RUNTIME_PYTHON`, `QSIV_RUNTIME_RUNTIME` (`fp8` or
`reference`), `QSIV_RUNTIME_SOCKET_DIRECTORY`, `QSIV_RUNTIME_IDLE_SECONDS`, `QSIV_RUNTIME_TRIM_SECONDS` (set it at
or above the idle time to keep every plan until exit). Precedence: constructor arguments, then
environment, then the package defaults, then the legacy agemem location.

## Privacy and trust

- The text you send goes only to a local process over a Unix socket in `/tmp/qsiv-runtime-<uid>` (mode 0700, owned by
  you, never a symlink). Nothing is sent to a network service and inference never downloads.
- The service is started with Hugging Face offline mode set and without these environment variables
  (case-insensitive): any name containing `API_KEY`, `APIKEY`, `TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`,
  `CREDENTIAL`, `PRIVATE_KEY` or `ACCESS_KEY`, or with a whole `_`-, `-`- or `.`-separated segment equal to `AUTH`
  (`SSH_AUTH_SOCK`; `AUTHOR` stays). Everything else (`PATH`, `HOME`, ...) is passed on, except `PYTHONPATH`: the service gets only a directory holding a symlink to this package, never the caller's `PYTHONPATH`.
- The GPU environment is an ordinary virtualenv; it is not sandboxed. Inputs are never truncated. QSIV 1.0 takes at
  most 65,536 tokens per request (`qsiv.constants.MAX_CONTEXT`: the state plus every templated question block,
  counted with the model's own tokenizer); a longer request is rejected with `too_large` before inference. On a GPU
  with little free memory a long request can fail earlier with `startup_failed` ("QSIV service failed", CUDA out of
  memory in the service log): on an 8 GB laptop GPU a 49,143-token state answered and a 49,175-token one ran out of
  memory (it depends on the free GPU memory). A decision-model signal can dilute for very long inputs (remote-code probability 0.95 at
  ~300 tokens, 0.13 at ~47K), so keep your own static checks and never treat a safe answer as clearance. See [docs/manual-gpu-check.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/docs/manual-gpu-check.md).
- `runtime: reference` (`QSIV_RUNTIME_RUNTIME=reference`) relies on a model directory you place manually; `setup`
  does not install it and its weights are not pinned or checksummed.
- The client validates every answer as a whole (a list of the right length of real numbers in [0, 1]; booleans,
  strings and NaN are rejected; for `ask()`, also the answer type and one probability per option or level). Callers should still treat the result as untrusted data.

## Relation to agemem and aiscript

The service code is adapted from [agemem](https://github.com/illescasDaniel/agemem), which will later depend on this
package instead of its own copy; until then both share one GPU model by taking the same model lock.
[aiscript](https://github.com/illescasDaniel/aiscript) can use it as a local safety reviewer
(`reviewer_provider: qsiv`).

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check . && uv run mypy src tests && uv run pytest -q
```

Tests use fakes only (no GPU, no weights, no network). The live check on a real GPU is manual:
[docs/manual-gpu-check.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/docs/manual-gpu-check.md).

## License

MIT. QSIV (Apache-2.0) is downloaded by `setup`, not bundled; see [THIRD_PARTY.md](https://github.com/illescasDaniel/qsiv-runtime/blob/main/THIRD_PARTY.md).
