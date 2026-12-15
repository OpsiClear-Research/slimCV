"""Smoke and parity tests for SlimCV GPU backends (CUDA & opt-in Vulkan)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

import slimcv as cv


def test_default_pipeline_does_not_regress_without_vulkan():
    img = np.arange(64, dtype=np.float32).reshape(8, 8)
    p = cv.Pipeline()
    x = p.input()
    plan = p.compile(p.clamp(p.add(p.scale(x, 0.02), 0.1)))
    out = plan.run(img)
    backend = os.environ.get("SLIMCV_PIPELINE_BACKEND")
    if backend in ("cuda", "vulkan"):
        assert f"backend={backend}" in plan.explain()
    expected = np.clip(img * np.float32(0.02) + np.float32(0.1), 0.0, 1.0).astype(np.float32)
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)


def test_shaders_and_embed_spv_present():
    repo = Path(__file__).resolve().parent.parent
    shader_dir = repo / "gpu" / "shaders"
    for name in ("reindex.comp", "inspect.comp", "transform.comp",
                 "stencil.comp", "remap_2d.comp", "sgm_pass.comp"):
        path = shader_dir / name
        assert path.is_file(), f"missing shader: {path}"
        text = path.read_text(encoding="utf-8")
        assert "#version 450" in text
    assert (repo / "tools" / "embed_spv.cpp").is_file()


def test_vulkan_or_cuda_native_executable_if_built():
    exe = shutil.which("test_gpu_backends_native")
    if exe is None:
        pytest.skip("test_gpu_backends_native not on PATH")
    args = [exe]
    backend = os.environ.get("SLIMCV_PIPELINE_BACKEND")
    if backend in ("cuda", "vulkan"):
        args.append(f"--{backend}-only")
    proc = subprocess.run(args, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"native backend test failed:\n{proc.stdout}\n{proc.stderr}"
