# GTRG visible diagnostics

GTRG 0.14.0-alpha.7 / ASMO 0.6.0-alpha.4. This is integration, not a new learning algorithm or a replacement renderer.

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
- **Body Motion Observer** is opt-in until CPU pose dependencies and a local model are validated. With a linked run, explicitly enable it and provide the local .task model and project Python; the node reserves one observation for that run, waits outside the Comfy queue until export completion, and uses verified retained scene checkpoints. Failed/review-required/timed-out runs do not initiate inference. No automatic retry, render or policy promotion. Status is visible in the run status/observer widgets and durable in `asmo_body_observation/status.json` beside the run's receipts. The report path is not returned as an existing file while scheduled. A server restart interrupts an in-flight observation; do not requeue rendering to recover it. The direct video mode remains retrospective, and its cue JSON is a single metric map; linked runs instead use per-scene cue maps.
- **Cumulative Learning Evaluation** is disabled by default; explicitly supply
  the sealed experiment manifest and observations from the existing cumulative
  experiment protocol. Mute the controller and gate for retrospective evaluation.
  Reports are separate; no automated promotion or fabricated improvement.

For retrospective-only work, use partial execution of the chosen diagnostic if
supported, or disconnect controller links and mute it before queueing; never queue
the full active production graph just to refresh an observation.
For an existing installation, after the GPU run ends and ComfyUI is closed: `python scripts/install_gtrg_diagnostics.py --portable <portable> --nodes-only --upgrade`. This verifies the exact alpha.6 package (allowing Windows line-ending conversion), backs it up outside custom_nodes and updates the package only; all saved workflows stay intact. An unknown package is rejected.

Verify all four node types appear under GTRG/Diagnostics before running any GPU
generation. Python contract tests are separate from actual workstation registration,
browser polling and pose inference. References: [Comfy custom node properties](https://docs.comfy.org/custom-nodes/backend/server_overview),
[frontend extension hooks](https://docs.comfy.org/custom-nodes/js/javascript_hooks).
