# Wan VACE velocity and hint calibration

Native-only evidence for [RL-Kernel #1353](https://github.com/RL-Align/RL-Kernel/issues/1353#issuecomment-8217994721), using [#1631 at c4d74a23e](https://github.com/RL-Align/RL-Kernel/tree/c4d74a23e5689550cd7d206fd914c59e94292972). No strict results enter these measurements.

One NVIDIA B200 (SM 10.0), driver 580.126.20, CUDA 13.0, PyTorch 2.14.0, Diffusers 0.43.0. The BF16 runs use flash, efficient and cuDNN SDPA. The native FP32 reference uses efficient SDPA.

| Published case | Steps | Error pairs |
| --- | ---: | ---: |
| recipe-seed42 | 25 | 4,800 |
| noref-seed42 | 1 | 192 |
| long-seed135301 | 10 | 1,920 |

The three files retain the measured condition digest, kernel readbacks, software and hardware identity, flags, weight and adapter digests and complete errors. Each pair is relative L2 followed by maximum absolute error divided by FP32 RMS. Each step covers both CFG branches, with and without LoRA, for velocity and 15 hints.

This is an allowlisted export from one measurement invocation. Private execution metadata was removed. Use the error subtrees for calibration. These are not raw process records for the current merge command. The existing join command does not ingest these additional measurements.

## Reproduce

Follow the [pinned setup](https://github.com/RL-Align/RL-Kernel/blob/c4d74a23e5689550cd7d206fd914c59e94292972/docs/validation/vace-native-inputs.md) with the published row 03 set and the Wan2.1 VACE 1.3B checkpoint. Use a fresh output directory.

```bash
unset NVIDIA_TF32_OVERRIDE TORCH_CUDNN_SDPA_DEPRIORITIZED DIFFUSION_ATTENTION_BACKEND
unset DIFFUSERS_ATTN_BACKEND CUBLAS_WORKSPACE_CONFIG CUDA_LAUNCH_BLOCKING
python -m tools.validation.models.vace_native_kernels measure --without-blocks \
    --model "$MODEL" --set "$SET" --out "$OUT"
```

Check the export with `sha256sum -c SHA256SUMS` from this directory. To read the 96 maxima and their locations from the pinned RL-Kernel checkout, set EVIDENCE to this directory and run the following snippet.

```python
import json
import os
from pathlib import Path
from tools.validation.models.vace_native_kernels import largest_errors

runs = []
for path in sorted(Path(os.environ["EVIDENCE"]).glob("*.kernels.json")):
    case = path.name.removesuffix(".kernels.json")
    for kernel, result in json.loads(path.read_text())["kernels"].items():
        runs.append((case, kernel, result["errors"]))
print(json.dumps(largest_errors(runs), indent=2))
```

The exported maxima and their locations matched the original measurements exactly. For 14 of the 32 mode/tensor combinations the maximum over RMS increased relative to the published maxima at this revision. The largest ratio was 1.168. None of the 6,912 pairs exceeded the existing numerical bounds for the other card. The B200 velocity and hint profile still needs the row 03 owner's update.
