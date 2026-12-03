"""Version-checked FP8 engine loading with fake modules (no SDD scenario)."""

from __future__ import annotations

import hashlib
import inspect
import linecache
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from qsiv_runtime import _fp8_engine


@pytest.mark.parametrize("pinned", [True, False])
def test_given_engine_source_when_loading_then_only_pinned_source_is_patched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pinned: bool
) -> None:
    # given
    package = tmp_path / "qsiv" / "runtime"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()
    (package / "__init__.py").touch()
    engine_source = (
        f'def projection():\n    return """{_fp8_engine._Y_ALLOCATION}"""\n\n'
        f"BUCKETS = [64,\n{_fp8_engine._STATE_BUCKET_TAIL}\n"
        f'MLP_SCRATCH = """{_fp8_engine._MLP_SCRATCH}"""\n'
        f'ATTENTION_SCRATCH = """{_fp8_engine._ATTENTION_SCRATCH}"""\n'
    ).encode()
    service_source = f'DESCRIPTION = """{_fp8_engine._MEASURE_PLAN}"""\n'.encode()
    kernels_source = b"KERNEL = 1\n"
    sources = {"engine": engine_source, "service": service_source, "kernels_qsiv": kernels_source}
    for name, source in sources.items():
        path = package / f"{name}.py"
        path.write_bytes(source)
        filename = f"<qsiv-runtime:{path}>"
        monkeypatch.setitem(linecache.cache, filename, (0, None, [], filename))
        monkeypatch.delitem(linecache.cache, filename)
    monkeypatch.setattr(_fp8_engine, "project_evidence_on_demand", lambda source: source)
    monkeypatch.setattr(_fp8_engine, "tile_query_launches", lambda source: source)
    monkeypatch.setattr(_fp8_engine, "tile_query_kernel", lambda source: b"KERNEL = 2\n")
    monkeypatch.setattr(_fp8_engine, "group_queries_for_tiled_plans", lambda source: source)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("qsiv", "qsiv.runtime", *(f"qsiv.runtime.{name}" for name in sources)):
        # Track these entries so the imports done by the loader are undone after the test.
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(_fp8_engine, "ENGINE_SHA256", hashlib.sha256(engine_source).hexdigest())
    monkeypatch.setattr(_fp8_engine, "SERVICE_SHA256", hashlib.sha256(service_source).hexdigest())
    if pinned:
        monkeypatch.setattr(
            _fp8_engine, "KERNELS_SHA256", hashlib.sha256(kernels_source).hexdigest()
        )

    # when
    _fp8_engine.load_optimized_fp8()

    # then
    engine = sys.modules.get("qsiv.runtime.engine")
    service = sys.modules.get("qsiv.runtime.service")
    kernels = sys.modules.get("qsiv.runtime.kernels_qsiv")
    if pinned:
        assert engine is not None
        assert service is not None
        assert kernels is not None
        assert "s.u.view(-1)" in engine.projection()
        assert "s.u.view(-1)" in inspect.getsource(engine.projection)
        assert "s.u.view(F8)" in engine.MLP_SCRATCH
        assert "s.Wb.view" in engine.ATTENTION_SCRATCH
        assert engine.BUCKETS == [64, 40960, 49152, 53248, 57344, 61440, 65536]
        assert "s.plans.clear()" in service.DESCRIPTION
        assert kernels.KERNEL == 2
        assert sys.modules["qsiv.runtime"].engine is engine
    else:
        assert engine is service is kernels is None
    for name, source in sources.items():
        assert (package / f"{name}.py").read_bytes() == source


@pytest.mark.parametrize(
    ("torch_version", "override", "enabled"),
    [
        ("2.11.0", None, True),
        ("2.10.0", None, False),
        ("2.11.0", "PYTORCH_ALLOC_CONF", False),
        ("2.11.0", "PYTORCH_CUDA_ALLOC_CONF", False),
    ],
)
def test_given_allocator_environment_when_configuring_then_explicit_settings_take_precedence(
    monkeypatch: pytest.MonkeyPatch, torch_version: str, override: str | None, enabled: bool
) -> None:
    # given
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.setenv(key, "backend:native")
        if key != override:
            monkeypatch.delenv(key)
    monkeypatch.setattr(_fp8_engine, "version", lambda package: torch_version)

    # when
    _fp8_engine.configure_allocator()

    # then
    assert (os.environ.get("PYTORCH_ALLOC_CONF") == "expandable_segments:True") is enabled
    if override is not None:
        assert os.environ[override] == "backend:native"


@pytest.mark.parametrize(("free", "expected_groups"), [(4_300_000_000, 2), (5_400_000_000, 1)])
def test_given_cached_small_plan_when_grouping_then_only_workspace_is_reclaimable(
    free: int, expected_groups: int
) -> None:
    # given
    order = [1, 0, 3, 2, 5, 4, 7, 6]
    cached = {(64, 4, 32): SimpleNamespace(nbytes=600_000_000)}
    service = SimpleNamespace(dev="fake", plans=cached)
    encoded = {"state_ids": [0], "questions": [{"ids": [0]} for _ in order]}
    cuda = SimpleNamespace(
        mem_get_info=lambda _dev: (free, 8_000_000_000),
        memory_reserved=lambda _dev: 1_500_000_000,
        memory_allocated=lambda _dev: 1_500_000_000,
    )
    namespace = {
        "torch": SimpleNamespace(cuda=cuda),
        "plan_groups": lambda _encoded: [order],
        "plan_shape": lambda subset: (
            32768,
            1 << (len(subset["questions"]) - 1).bit_length(),
            8192,
        ),
    }
    exec(_fp8_engine._TILED_GROUPS, namespace)
    group = namespace["memory_groups"]
    assert callable(group)

    # when
    groups = group(service, encoded)

    # then
    assert len(groups) == expected_groups
    assert [index for indices in groups for index in indices] == order
