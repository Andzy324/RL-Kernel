"""Reproduce the native-only CUDA supplement requested in #1353, comment 8159941679.
From #1631 at a729cd2 with PYTHONPATH=. run python native_errors.py SET MODEL OUTPUT.
SET contains recipe-seed42. MODEL contains the Wan VACE 1.3B transformer.
"""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import torch
from rl_engine.validation.common.native_limits import pair_errors
from tools.validation.models import vace_native_inputs as ref
from torch.nn.attention import SDPBackend, sdpa_kernel

data, model_path, out = map(Path, sys.argv[1:])
rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert rev == "a729cd2d88b8fe78728a807235da8e983aa5ec3c"
case = ref.contract.load_native_inputs(data, "vace-recipe")
bf, fp = torch.bfloat16, torch.float32
backends = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
}
report = {
    "revision": rev,
    "scope": (
        "Native CUDA errors only. Hardware identity is withheld. "
        "This summary cannot establish a hardware-specific calibration profile."
    ),
    "manifest_sha256": hashlib.sha256((case.case / "manifest.json").read_bytes()).hexdigest(),
    "adapter_sha256": case.manifest["adapter_sha256"],
    "tf32": False,
    "autocast": False,
    "fp32_backend": "efficient",
    "metrics": ["relative_l2", "max_abs_over_fp32_rms"],
    "errors": {k: {"base": {}, "adapter": {}} for k in backends},
    "profiles": {},
    "inputs": {},
}

models, _ = ref.load_diffusers(model_path, [bf, fp])
wraps = [ref.attach_adapter(m, case.case / "adapter").cuda() for m in models]


def replay(dtype, backend):
    idx = int(dtype == fp)
    arm = ref.Arm(
        ("diffusers_fp32" if idx else "diffusers_bf16") + ("_adapter" if adapted else ""),
        models[idx],
        wraps[idx],
    )
    with (
        arm.settings(),
        sdpa_kernel(backends[backend]),
        torch.profiler.profile(record_shapes=True) as prof,
    ):
        values, _ = ref.replay_blocks(
            models[idx], case.layout.blocks, captured, dtype, adapter=adapted
        )
    assert not arm.flags["matmul_allow_tf32"] and not arm.flags["cudnn_allow_tf32"]
    events = list(prof.events())
    query = "float" if idx else "c10::BFloat16"
    # #1631 flags the "flash" substring in cuDNN's own native kernels.
    # Check the two native families locally. Keep every ATen event
    # for the original backend, call count, dtype and backward checks.
    native = {}
    if backend == "cudnn":
        for event in events:
            if event.device_type != torch.autograd.DeviceType.CUDA:
                continue
            match = re.fullmatch(
                r"cudnn_generated_fort_native_sdpa_sm\d+_flash_([fb]prop)_f16_knob_[0-9x_]+cga[0-9x_]+kernel[0-9_]+",
                event.name,
            )
            if match:
                native[match[1]] = event.name
        assert set(native) == {"fprop", "bprop"}
    forward = ref.common.check_attention(
        [e for e in events if not e.name.endswith("_backward") and e.name not in native.values()],
        4,
        backend=backend,
        dtype=query,
    )
    backward = ref.check_backward(events, 4, backend, query)
    report["profiles"][f"{kind}/{step:02d}/{dtype}/{backend}"] = {
        "forward": forward,
        "backward": backward,
    }
    return values


for step in case.layout.block_steps:
    captured = {
        k: v.cuda() for block in case.layout.blocks for k, v in case.block(step, block).items()
    }
    report["inputs"][f"{step:02d}"] = case.manifest["files"][
        f"blocks/{step:02d}-inputs.safetensors"
    ]["sha256"]
    for kind in ("base", "adapter"):
        adapted = kind == "adapter"
        reference = replay(fp, "efficient")
        for backend in backends:
            pairs = pair_errors(replay(bf, backend), reference)
            assert len(pairs) == (41 if adapted else 65)
            report["errors"][backend][kind][f"{step:02d}"] = pairs
            print(step, kind, backend, len(pairs))
        del reference
assert len(report["profiles"]) == 48
out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
