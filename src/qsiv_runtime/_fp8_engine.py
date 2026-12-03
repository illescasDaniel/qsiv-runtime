"""Use validated FP8 engine changes for the pinned upstream source."""

from __future__ import annotations

import hashlib
import importlib.util
import linecache
import os
import sys
from importlib.machinery import ModuleSpec
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ENGINE_SHA256 = "77b6e791d6faafef9ca4bb20d3b135a1dfeee3a4ee5db1d50425d0e6a34bc638"
SERVICE_SHA256 = "89f221988b90a52a8467f5e91b860e176723927b7629bc264b38f2a181238cfd"
KERNELS_SHA256 = "11b4c90e0dd78ebedcb6d47568c4487711482a390fbf14910ce6910d86f3cd88"

_Y_ALLOCATION = "s.y = z(T, Ha * hd * 2 + 2 * Hkv * hd); s.kvm = z(G, 2 * Hkv * hd)"
_Y_SHARED = (
    "# GDN and attention side-stream readers join before the next layer uses this storage.\n"
    "        s.y = s.u.view(-1)[:T * (Ha * hd * 2 + 2 * Hkv * hd)]"
    ".view(T, Ha * hd * 2 + 2 * Hkv * hd); s.kvm = z(G, 2 * Hkv * hd)"
)
_STATE_BUCKET_TAIL = "             49152, 65536]"
_FINER_STATE_BUCKET_TAIL = "             40960, 49152, 53248, 57344, 61440, 65536]"
_MLP_SCRATCH = "s.h8 = z(T, C.FFN, dt=F8)"
_ATTENTION_SCRATCH = "s.Qb = z(T, Ha, hd); s.Kb = z(T, Hkv, hd); s.Vb = z(T, Hkv, hd)"
_MEASURE_PLAN = "            m0 = torch.cuda.memory_allocated(s.dev)\n"
_PRE_EVICT = (
    """            # Residual, normalized input and GDN scratch use 40,000 bytes/row.
            if s.plans and 40_000 * (shape[0] + shape[1] * shape[2]) >= s.plan_budget:
                s.plans.clear()
                torch.cuda.empty_cache()
"""
    + _MEASURE_PLAN
)
_EVIDENCE_ON_DEMAND = """    def _evidence_memory(s, p):
        Hkv, hd = C.ATT_KV_HEADS, C.ATT_HD
        P = p["P"]
        s._nq(0, s.G, P["n1"], 1.0 / P["xs_mem"])
        p["gkv"](s.xn8[:s.G], s.kvm)
        s._heads(s.kvm, 2 * Hkv * hd, 0, 0, Hkv * hd, P, 0, s.G, False, 0)

"""

_QUESTION_TILES = """            # Reuse the same partial storage for successive query tiles.
            for qb0 in range(0, s.nqb, s.query_blocks):
                blocks = min(s.query_blocks, s.nqb - qb0)
                row = G + qb0 * s.BMQ
                attn_question_partial_kernel[(s.NCH + 1, blocks, Ha)](
                    s.Qb[G:], kb, vb, s.part_o, s.part_ml, s.Mq, G, s.s0,
                    s.CH, s.NCH, scale, qb0, H=Ha, HKV=Hkv, HD=hd, BM=s.BMQ, BN=32,
                    QB=s.QB, num_warps=8, num_stages=2)
                attn_combine_kernel[(blocks, Ha)](
                    s.part_o, s.part_ml, s.y[row:], ys, s.o8[row:], blocks * s.BMQ,
                    s.NCH + 1, inv_o, H=Ha, HD=hd, BM=s.BMQ, num_warps=8)
"""

_TILED_GROUPS = """def memory_groups(s, enc):
    groups = plan_groups(enc)
    if all(len(group) == 1 for group in groups):
        return groups

    def workspace_bytes(shape):
        G, NQ, QB = shape
        # Match the tiled plan's split layout. Each partial row holds 8 FP32
        # vectors with 256 output components and two softmax statistics each.
        bm = 32 if QB % 64 else 64
        chunk = max(256, 1 << (((G + 31) // 32) - 1).bit_length())
        splits = min((G + chunk - 1) // chunk, (4096 + 8 * QB // bm - 1) // (8 * QB // bm))
        return (43_100 * (G + NQ * QB) + 2304 * G + 256 * QB + 2_000_000
                + (splits + 1) * min(NQ * QB, 32 * bm) * 8256)

    free, _ = torch.cuda.mem_get_info(s.dev)
    # Runner.nbytes can include persistent weight relayouts from its first build.
    # Count only estimated workspaces as reclaimable and leave room for graph allocations.
    cached = sum(min(r.nbytes, workspace_bytes(shape)) for shape, r in s.plans.items())
    budget = (free + torch.cuda.memory_reserved(s.dev) - torch.cuda.memory_allocated(s.dev)
              + cached - 256_000_000)

    def fits(indices):
        sub = {"state_ids": enc["state_ids"], "questions": [enc["questions"][i] for i in indices]}
        shape = plan_shape(sub)
        return shape in s.plans or workspace_bytes(shape) <= budget

    selected = []
    for group in groups:
        while len(group) > 1 and not fits(group):
            cut = next((k for k in range(len(group) - 1, 1, -1) if fits(group[:k])), 1)
            selected.append(group[:cut])
            group = group[cut:]
        selected.append(group)
    return selected


"""


def share_projection(source: bytes) -> bytes:
    if hashlib.sha256(source).hexdigest() != ENGINE_SHA256:
        raise ValueError("unrecognized QSIV engine.py; inspect the source before applying changes")
    text = source.decode("utf-8")
    if text.count(_Y_ALLOCATION) != 1:
        raise ValueError("expected exactly one projection allocation")
    return text.replace(_Y_ALLOCATION, _Y_SHARED).encode("utf-8")


def add_state_buckets(source: bytes) -> bytes:
    old = _STATE_BUCKET_TAIL.encode()
    if source.count(old) != 1:
        raise ValueError("expected exactly one state bucket list")
    return source.replace(old, _FINER_STATE_BUCKET_TAIL.encode())


def share_scratch(source: bytes) -> bytes:
    text = source.decode("utf-8")
    if text.count(_MLP_SCRATCH) != 1 or text.count(_ATTENTION_SCRATCH) != 1:
        raise ValueError("expected exactly one allocation for each scratch buffer")
    text = text.replace(_MLP_SCRATCH, "s.h8 = s.u.view(F8).view(-1)[:T * C.FFN].view(T, C.FFN)")
    return text.replace(
        _ATTENTION_SCRATCH,
        "# Lower attention joins before GDN reuses Wb/Ub. Upper evidence head\n"
        "        # preparation launches with QH=0 and does not write into Qb.\n"
        "        s.Qb = s.Wb.view(T, Ha, hd); s.Kb, s.Vb = s.Ub.view(-1).split(T * Hkv * hd)[:2]\n"
        "        s.Kb = s.Kb.view(T, Hkv, hd); s.Vb = s.Vb.view(T, Hkv, hd)",
    ).encode("utf-8")


def _replace(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"expected exactly one occurrence of {old!r}")
    return source.replace(old, new)


def project_evidence_on_demand(source: bytes) -> bytes:
    text = source.decode("utf-8")
    text = _replace(
        text,
        '                p["Kb"], p["Vb"] = z(T, Hkv, hd), z(T, Hkv, hd)'
        "              # own K/V: state rows are filled early\n",
        "",
    )
    text = _replace(
        text,
        '        kb, vb = (s.Kb, s.Vb) if p["lower"] else (p["Kb"], p["Vb"])',
        "        kb, vb = s.Kb, s.Vb",
    )
    text = _replace(
        text, '            torch.cuda.current_stream().wait_event(p["mem_ready"])\n', ""
    )
    text = _replace(
        text,
        "        else:                                                                   "
        "# state K/V: _evidence_memory (side stream)\n",
        "        else:\n            s._evidence_memory(p)\n",
    )
    # The upper layers never modify state rows. Project them on the main stream into
    # the ordinary K/V scratch directly before preparing that layer's question rows.
    start = text.index("    def _evidence_memory")
    end = text.index("    def forward", start)
    text = text[:start] + _EVIDENCE_ON_DEMAND + text[end:]
    text = _replace(
        text,
        "        for i, p in enumerate(s.plans):\n"
        "            if i == C.SPLIT_L: s._evidence_memory()\n",
        "        for p in s.plans:\n",
    )
    return text.encode("utf-8")


def tile_query_launches(source: bytes) -> bytes:
    text = _replace(
        source.decode("utf-8"),
        "        s.nqb = s.Mq // s.BMQ",
        "        s.nqb = s.Mq // s.BMQ; s.query_blocks = min(s.nqb, 32)",
    )
    text = _replace(
        text,
        "        s.part_o = torch.empty((s.NCH + 1) * s.nqb",
        "        s.part_o = torch.empty((s.NCH + 1) * s.query_blocks",
    )
    text = _replace(
        text,
        "        s.part_ml = torch.empty((s.NCH + 1) * s.nqb",
        "        s.part_ml = torch.empty((s.NCH + 1) * s.query_blocks",
    )
    start = text.index("            attn_question_partial_kernel[")
    end = text.index('        if p["lower"]:', start)
    return (text[:start] + _QUESTION_TILES + text[end:]).encode("utf-8")


def tile_query_kernel(source: bytes) -> bytes:
    text = source.decode("utf-8").replace("\r\n", "\n")
    text = _replace(
        text,
        "RQ, G, s0_ptr, CH, NCH, sm_scale_log2,",
        "RQ, G, s0_ptr, CH, NCH, sm_scale_log2, qb0,",
    )
    text = _replace(
        text,
        "    rq = qb * BM + tl.arange(0, BM);",
        "    local_qb = qb; qb = qb + qb0\n    rq = qb * BM + tl.arange(0, BM);",
    )
    # Absolute query blocks address the original question slots. Local query blocks
    # address the partial workspace, so the existing combine kernel can stay as is.
    return _replace(
        text,
        "    pb = (ch * NQB + qb) * H + h\n    lr",
        "    pb = (ch * NQB + local_qb) * H + h\n    lr",
    ).encode("utf-8")


def _optimized_engine(source: bytes) -> bytes:
    source = share_projection(source)
    source = add_state_buckets(source)
    source = share_scratch(source)
    source = project_evidence_on_demand(source)
    return tile_query_launches(source)


def pre_evict_plans(source: bytes) -> bytes:
    if hashlib.sha256(source).hexdigest() != SERVICE_SHA256:
        raise ValueError("unrecognized QSIV service.py; inspect the source before applying changes")
    text = source.decode("utf-8")
    if text.count(_MEASURE_PLAN) != 1:
        raise ValueError("expected exactly one initial plan allocation measurement")
    return text.replace(_MEASURE_PLAN, _PRE_EVICT).encode("utf-8")


def group_queries_for_tiled_plans(source: bytes) -> bytes:
    text = _replace(source.decode("utf-8"), "def _softmax", _TILED_GROUPS + "def _softmax")
    # Keep upstream logits' index scatter and whole-request total. Decide still
    # calibrates one complete set of answers using that total.
    return _replace(
        text, "for idx in plan_groups(enc):", "for idx in memory_groups(s, enc):"
    ).encode("utf-8")


def _pinned_module(name: str, digest: str) -> tuple[ModuleSpec, bytes] | None:
    module_name = f"qsiv.runtime.{name}"
    if module_name in sys.modules:
        return None
    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.origin is None or not spec.has_location:
        return None
    path = Path(spec.origin)
    if path.suffix != ".py" or not path.is_file():
        return None
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        return None
    return spec, source


def _exec_module(spec: ModuleSpec, source: bytes) -> None:
    filename = f"<qsiv-runtime:{spec.origin}>"
    code = compile(source, filename, "exec")
    module = importlib.util.module_from_spec(spec)
    # Triton obtains decorated functions through inspect.getsourcelines. Keep the
    # compiled source available under its own name, alongside the installed source.
    linecache.cache[filename] = (
        len(source),
        None,
        source.decode().splitlines(keepends=True),
        filename,
    )
    sys.modules[spec.name] = module
    try:
        exec(code, module.__dict__)
    except BaseException:
        sys.modules.pop(spec.name, None)
        linecache.cache.pop(filename, None)
        raise
    vars(sys.modules["qsiv.runtime"])[spec.name.rsplit(".", 1)[-1]] = module


def load_optimized_fp8() -> None:
    """Load verified source into this service process; leave external installations intact."""
    kernels = _pinned_module("kernels_qsiv", KERNELS_SHA256)
    engine = _pinned_module("engine", ENGINE_SHA256)
    service = _pinned_module("service", SERVICE_SHA256)
    if kernels is None or engine is None or service is None:
        return
    # The kernel signature and its call sites must change together.
    patched = (
        (kernels[0], tile_query_kernel(kernels[1])),
        (engine[0], _optimized_engine(engine[1])),
        (service[0], group_queries_for_tiled_plans(pre_evict_plans(service[1]))),
    )
    for spec, source in patched:
        _exec_module(spec, source)


def configure_allocator() -> None:
    """Set the measured allocator default before the service imports PyTorch."""
    if "PYTORCH_ALLOC_CONF" in os.environ or "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
        return
    try:
        torch_version = version("torch")
    except PackageNotFoundError:
        return
    if torch_version == "2.11.0":
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
