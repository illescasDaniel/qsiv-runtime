# Privacy and trust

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
  ~300 tokens, 0.13 at ~47K), so keep your own static checks and never treat a safe answer as clearance. See [manual-gpu-check.md](manual-gpu-check.md).
- `runtime: reference` (`QSIV_RUNTIME_RUNTIME=reference`) relies on a model directory you place manually; `setup`
  does not install it and its weights are not pinned or checksummed.
- The client validates every answer as a whole (a list of the right length of real numbers in [0, 1]; booleans,
  strings and NaN are rejected; for `ask()`, also the answer type and one probability per option or level). Callers should still treat the result as untrusted data.

