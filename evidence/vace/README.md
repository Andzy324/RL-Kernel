# Wan VACE native CUDA block errors

For [#1353](https://github.com/RL-Align/RL-Kernel/issues/1353#issuecomment-8159941679) and [#1631](https://github.com/RL-Align/RL-Kernel/pull/1631). Only native Diffusers replays are included. This supplement contains no strict measurements, candidate code or revised limits.

Read `errors[backend][kind][step][tensor]` in `native-errors.json`. Backends are `flash`, `efficient` and `cudnn`. Kinds are `base` and `adapter`. Steps are zero-padded strings 00, 05, 09, 14, 18 and 23. Each pair is [relative L2, maximum absolute error divided by FP32 RMS]. Each backend has 6 × (65 + 41) = 636 pairs covering both recorded blocks. Each step and kind shares one native FP32 memory-efficient SDPA replay across all three BF16 backends.

Keep the published relative L2 limits. Only the second metric contributes to the joint maximum in the revised RFC. Row 03 owns the joined limits and their provenance.

## Reproduce

Use the #1631 native environment on CUDA. The JSON includes pinned input hashes and profiler checks. Device identity and infrastructure metadata are withheld. Treat this as a numerical supplement only. It cannot certify hardware-specific limits. Use Wan-AI/Wan2.1-VACE-1.3B-diffusers at ec4d2cb062b548996b179d493fdd05340de702a1 as MODEL. SET is issue-1353/row03-vace_native_reference from barry0916/RL-Kernel-fixtures at f2a2ac57e9f30d6a07dbc42f7fdca5661bf0379e. Run from the evidence branch using absolute paths and normal Python assertions.

```bash
script="$PWD/evidence/vace/native_errors.py"
tmp=$(mktemp -d)
git worktree add --detach "$tmp/native" a729cd2d88b8fe78728a807235da8e983aa5ec3c
cd "$tmp/native"
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
unset NVIDIA_TF32_OVERRIDE TORCH_CUDNN_SDPA_DEPRIORITIZED DIFFUSION_ATTENTION_BACKEND DIFFUSERS_ATTN_BACKEND
python "$script" "$SET" "$MODEL" "$tmp/replay.json"
```

The original #1631 profiler check flags native cuDNN kernels containing the word flash. The public script checks cuDNN fprop and bprop locally and omits kernel symbols from its output. It generalizes the architecture token in the original trace check. The numerical data is from the original run with hardware metadata removed. All ATen backend, dtype and call count checks remain active. Each trace must show four self/cross attention calls in each direction across the two blocks. Native backward can vary slightly across repeats. This is one run per backend, step and adapter setting.
