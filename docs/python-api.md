# Python API

Full reference for the client. The quick start is in the [README](https://github.com/illescasDaniel/qsiv-runtime/blob/main/README.md).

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

## Typed questions: yes/no, choice and score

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

