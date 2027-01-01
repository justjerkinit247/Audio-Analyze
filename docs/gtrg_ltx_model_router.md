# GTRG ASMO model selector

The model selector on the GTRG ASMO Continuous node controls the visible
render graph. The generated workflow retains scene continuation, ASMO review,
the original soundtrack and the optional rhythmic editor and export.

| Selection | Checkpoint | Text encoder | Render route |
| --- | --- | --- | --- |
| LTX Video 2B distilled | `ltxv-2b-0.9.6-distilled-04-25.safetensors` | `t5xxl_fp8_e4m3fn_scaled.safetensors` | Video-only, 8 steps, CFG 1 |
| LTX Video 2B dev | `ltxv-2b-0.9.6-dev-04-25.safetensors` | `t5xxl_fp8_e4m3fn_scaled.safetensors` | Video-only, 20 steps, CFG 3 |
| Original LTX-2 19B distilled | `ltx-2-19b-distilled.safetensors` | `gemma_3_12B_it_fp4_mixed.safetensors` | Joint audio/video latent, 8-step distilled schedule, CFG 1 |

The 2B options belong to the original LTX Video family. The original LTX-2
is the 19B model. The joint route uses the source soundtrack for the final
export, as do the video-only routes. The checkpoint supplies the video VAE.
The LTX-2 route also loads the checkpoint's audio VAE for its audio latent.

## Install in the existing ComfyUI

Close the idle ComfyUI server before applying an adapter or diagnostics upgrade.
From the Audio-Analyze repository on Windows, set `$portable` to the existing
ComfyUI portable directory, then run

```powershell
$portable = "E:\Downloads\ComfyUI-Setup\ComfyUI_windows_portable"
python scripts/install_gtrg_model_selection.py --portable $portable
python scripts/install_gtrg_model_selection.py --portable $portable --apply
python scripts/install_gtrg_diagnostics.py --portable $portable --upgrade --model-router-workflow
```

The first command checks the adapter. The apply step backs up recognized
source files. Unknown adapter changes or a missing required backup stop the
upgrade. The diagnostics command installs a separately named GTRG ASMO
workflow and preserves existing workflows. Open the new **LTX Video and
LTX-2** workflow after restarting ComfyUI. Select a model on its Continuous
node to switch the render connections. Save the workflow after switching.
The generated model-router canvas switches between the three models above.
The Continuous node also accepts LTX 2.3 development, LTX 2.3 distilled and
LTX 2.5 in compatible production workflows, including the rhythmic editorial
workflow. Use the corresponding production canvas for those selections. The
installer preserves existing workflow files and backs up recognized adapter
sources before upgrading.

Checkpoints belong in `models/checkpoints` and text encoders in
`models/text_encoders`, or in the corresponding configured model paths.
The fast-disk launcher also prioritizes `C:/AI_MODELS/checkpoints` and
`C:/AI_MODELS/text_encoders`. Install the selected files before queuing.
Model sources are [LTX Video](https://huggingface.co/Lightricks/LTX-Video)
and [LTX-2](https://huggingface.co/Lightricks/LTX-2).

The 19B model and its encoder require substantially more memory than the 2B
route. The GTX 1070 runtime has not been validated for this route. No GPU
render or actual ComfyUI frontend session was run during this change.

## Automatic selection in the existing Rhythmic Video Editor

The existing **AAOContinuous** node now offers `auto` and `auto::...` entries.
Select an installed LTX file from the list, or select `auto` to choose the first
complete supported local profile in the preferred order. Automatic routing
uses `prompt_only` motion. The editor stays in place and the child render uses
the selected model's encoder and VAE components. The saved legacy renderer
connection is temporarily disconnected when selecting an automatic entry and
restored when switching back.

Close ComfyUI, pull the feature branch and run the existing installers from
the repository. The first command checks the adapter and the second applies
the backed-up update.

```powershell
$portable = "E:\Downloads\ComfyUI-Setup\ComfyUI_windows_portable"
python scripts/install_gtrg_model_selection.py --portable $portable
python scripts/install_gtrg_model_selection.py --portable $portable --apply
python scripts/install_gtrg_diagnostics.py --portable $portable --nodes-only --upgrade
```

Restart ComfyUI and open your existing workflow. If the model uses a filename
that cannot be identified, create `ComfyUI/user/gtrg_ltx_models.json` with an
explicit local profile. Paths are relative to the corresponding ComfyUI model
folder. For example

```json
{
  "profiles": [
    {
      "name": "My LTX 2.3",
      "family": "ltx23_distilled",
      "source": "checkpoints",
      "model": "my_ltx_2_3.safetensors",
      "text_encoder": "gemma_3_12B_it_fp4_mixed.safetensors"
    }
  ]
}
```

Supported families are `ltxv096_distilled`, `ltxv096_dev`,
`ltx23_dev`, `ltx23_distilled`, `ltx2_distilled` and
`ltx25_distilled`. Split 2.5 profiles use `diffusion_models` as the source
and require `video_vae` and `audio_vae`. You can also specify a compatible
`video_vae` for other families and an `audio_vae` for joint A/V families.
An optional `lora` is supported for `ltx23_dev`. GGUF routes require the
corresponding ComfyUI-GGUF nodes. Ambiguous or missing components stop before
rendering. Renamed models must use a profile with the correct family.

## Fast disk

Launch the existing server with `scripts/Start-GTRG-FastDisk.ps1` and your
portable root. The launcher passes `--fast-disk` and prioritizes the SSD
model-path configuration. The setting belongs to the ComfyUI process and
cannot be changed by the workflow. Inspect the running command line with

```powershell
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
  Where-Object { $_.CommandLine -match 'main\.py' } |
  Select-Object ProcessId, CommandLine
```

You can also run `.\scripts\Start-GTRG-FastDisk.ps1 -InspectRunning` to inspect
the running process without starting another server.

Check for `--fast-disk` and absence of `--disable-fast-disk`. The latter
overrides the former. Disk-backed loading may be slower on SATA storage.
