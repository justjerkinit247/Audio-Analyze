# Mandatory local night GPU runtime gate

A successful CPU graph/checkpoint test does not establish that PyTorch can
execute on the installed GPU. The Windows portable GTRG night preparation
now requires a separate process using the selected ComfyUI embedded Python.
It reports the PyTorch build and actual CUDA runtime (not the driver-reported
CUDA version), GPU capability, compiled native architectures, available VRAM,
physical RAM, commit headroom and storage free space. A tiny synchronized
float32 elementwise and matrix calculation must return known correct values.
No model is loaded and no video is rendered.

On a GTX 1070 (Pascal, compute capability 6.1), CUDA 13+ is blocked.
The gate requires a compatible native cubin; PTX-only is deliberately not
accepted by this conservative pilot policy. ComfyUI's legacy cu126 build is
recommended. A supported runtime alone is not proof of all model kernels.
The resource floors are diagnostic minimums, not an LTX capacity estimate.

## Operation

Run only while ComfyUI is stopped or idle. A standalone probe (not a render):

```powershell
$p="$env:USERPROFILE\Downloads\ComfyUI-Setup\ComfyUI_windows_portable"; python scripts/gtrg_gpu_runtime.py --embedded "$p\python_embeded\python.exe" --storage "$p\ComfyUI" --report "gpu-runtime-$(Get-Date -Format yyyyMMdd-HHmmss).json"
```

The JSON and sibling log are write-once. Native crash, timeout, missing or
failed receipt prevents preparation. No dependency installation or rollback
is performed by the probe. Inspect the log/receipt before any repair.

After the standalone probe passes, prefer the short model pilot before a
full continuation run: `python scripts/gtrg_local_night_preflight.py --pilot`.
This prepares a 2-second, 48-output-frame, 1-scene LTX 2.3 run with
one attempt, using the same guarded submit command. It retains the independent
three-scene synthetic regression check. The pilot does not prove real scene
continuation or ASMO improvement.

The supported preflight also reuses the earlier live-run Ollama startup helper
for the current Gemma 3 4B default. The server/model must be available, and
submission checks again without starting, restarting, or downloading anything.
This checks availability, not actual prompt/vision inference or all workers
using the same model; do not substitute another tag without binding the worker.

After repair, rerun the night preflight; previous CPU-only preparations
are not valid for guarded submission. Use the exact guarded command printed
by the new preflight, with explicit operator approval. The submitter verifies
graph/input hashes, adapter identity, checkout commit where available,
server-reported Python/PyTorch/device and an idle queue; it reruns the
isolated CUDA probe before posting. A unique attempt marker is written before
POST. If there is an ambiguous network failure, inspect queue/history; do not
blindly retry. Do not update the checkout or adapter while a run is active.

Limitations: queue checks are not a server-side lock; matching server metadata
cannot prove the server's executable path; neither gate ensures model loading,
offload, continuation or production memory use will succeed. This is a gate
on the supported repository night commands, not on arbitrary manual GUI
workflow submissions or direct API calls. Actual workstation GPU and
full multi-scene rendering still require operator validation.

## External evidence

- [NVIDIA CUDA compatibility: binary compatibility](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#binary-compatibility)
- [NVIDIA CUDA 13 release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)
- [ComfyUI manual install and legacy GPU wheels](https://github.com/Comfy-Org/ComfyUI#manual-install-windows-linux)
- [Microsoft MEMORYSTATUSEX](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-memorystatusex)
