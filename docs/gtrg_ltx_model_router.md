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
