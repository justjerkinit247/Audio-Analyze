# GTRG visible diagnostics

GTRG 0.14.0-alpha.6 / ASMO 0.6.0-alpha.3. This is integration, not a new learning algorithm or a replacement renderer.

Close ComfyUI after its queue is empty. From the repo run
`python scripts/install_gtrg_diagnostics.py --portable <ComfyUI_windows_portable>`.
The installer adds a separate custom node package and a version-labelled copy of the
existing native editor workflow; it refuses collisions with different bytes. It does
not install dependencies, alter existing saved graphs or start a server.
Restart ComfyUI and open the new workflow. The source settings and controller
remain those of the original repository graph: set your own paths and intended
model, duration, scene count and name before queueing. The existing native API
and renderer are untouched. Other saved workflows can add the nodes manually.

- **Dependency Readiness** passes the original config through only after the existing
  Ollama helper (may start service, never pulls/restarts) and tiny CUDA smoke test
  succeed. Logs and GPU report are in `outputs/gtrg_node_diagnostics/<id>`.
  The existing worker model remains Gemma 3 4B; this does not select another model.
  The tiny check is not a model memory guarantee. Only queue when idle.
- **Run Status** reads the continuous coordinator's returned status path, or an
  exact existing run name when disconnected. The frontend polls read-only until
  a terminal/review state. It never waits in the backend queue or submits a prompt.
- **Body Motion Observer** is disabled by default. After a run finishes, mute the
  controller and gate, disconnect its status input, set the exact existing run
  name, enable the observer and supply a local MediaPipe pose .task model and
  project Python (override if needed). Alternatively disconnect the observer's
  run input and supply a specific video. Requires the existing body observer's
  CPU dependencies (PyAV, MediaPipe). A linked completed export is checked by
  hash before analysis. Optional cue JSON supplies beat/motion timing. No memory
  update. It does not automatically evaluate a future result from the same queue.
- **Cumulative Learning Evaluation** is disabled by default; explicitly supply
  the sealed experiment manifest and observations from the existing cumulative
  experiment protocol. Mute the controller and gate for retrospective evaluation.
  Reports are separate; no automated promotion or fabricated improvement.

For retrospective-only work, use partial execution of the chosen diagnostic if
supported, or disconnect controller links and mute it before queueing; never queue
the full active production graph just to refresh an observation.
Verify all four node types appear under GTRG/Diagnostics before running any GPU
generation. Python contract tests are separate from actual workstation registration,
browser polling and pose inference. References: [Comfy custom node properties](https://docs.comfy.org/custom-nodes/backend/server_overview),
[frontend extension hooks](https://docs.comfy.org/custom-nodes/js/javascript_hooks).
