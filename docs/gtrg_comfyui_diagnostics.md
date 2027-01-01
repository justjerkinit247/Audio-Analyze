# GTRG visible diagnostics

Current component versions are recorded in [versions.json](../versions.json); milestone history is in [CHANGELOG-GTRG.md](../CHANGELOG-GTRG.md). This is integration, not a new learning algorithm or a replacement renderer.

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

## Full-canvas restoration - draft, not approved to install

The original **GTRG ASMO V4 1.4 Production Reel - Motion Gate Repair** has 36 nodes
and 62 links (uploaded SHA-256
`38643bac76127895a7207fa490c047da16930947cbcd682fb4f65441c87b32de`).
The two additional recovery/integration files uploaded at 06:40 have exactly
the same bytes, not new functionality. The restored canonical editor graph
retains all 36 original node IDs and types, with 61 original links unchanged
and the original source-to-controller link routed through readiness. It adds
the four diagnostics and the existing, unconnected frontend telemetry widget
from the saved telemetry graph (41 nodes, 67 links). Personal paths and stale
result displays are removed from the repository template; local originals
remain untouched. The default is one attempt and automatic unique run naming;
the original automatic trajectory and manual track fallback are retained.

The recovered workstation coordinator captures the controller's connected
ancestor graph for each child scene. It rejects the new dependency gate as an
unknown render-path node. `comfy/phase4/full-canvas-readiness-recovery.patch`
is a **review-only** source correction: leave the outer operator graph intact,
verify that the gate directly passes the same AAOInputs config used by the
scene window, and normalize only the child capture copy. The original audited
continuation source SHA-256 is
`5ec76a933d9e53e6f95a7698c9eb4b4e2805bbca51561ac5f4055c44f08d8977`;
the proposed in-memory result is
`2bfdd78da0fb4a1f575701134c117f16db38e4451a0215eca81ee186ed2e3fce`.
The installed adapter fingerprint manifest is deliberately unchanged. Do not
apply the patch, install this full canvas, or submit a render from it until the
workstation changes are reconciled, the actual GUI/API serialization and
registered runtime are validated, and a reviewed versioned reconciliation is
approved. The draft's nodes-only upgrade is separate.

`tests/test_gtrg_full_canvas_capture.py` checks the editor link/node fingerprints,
and, with GTRG_RECOVERED_ADAPTER set to the verified local RenderBridge directory,
exercises the real capture function extracted from its exact audited source
and recipe. It patches only an in-memory string. All 36 captured node records
must match the original child graph; invalid gate wiring is rejected. The
structural API projection is not a live browser API export or GPU test. It
does not prove the original motion trajectory's real quality or timing.

The unpatched recovered adapter still rejects a connected LTX 2.5 canvas.
The restored 2.3 graph retains its connected trajectory controls; its
`prompt_only` protocol value selects legacy canvas capture, not the absence
of a visible trajectory guide. The separate LTX 2.5 conversion and combined
review-only patch are documented in [the full-canvas integration](gtrg_ltx25_full_canvas.md).
Do not switch renderers by editing the controller alone. The older
57-node workflow contains an additional separate renderer/feedback branch:
it is not blindly attached, because that would duplicate execution. Cumulative
evaluation requires controlled and calibrated evidence; it remains explicit.

### Legacy API versus restored editor

The existing `GTRG ASMO Final LTX 2.3 Native Local Version 1.4 API.json`
is the two-node coordinator interface, not a browser export of the restored
41-node editor. Its historical editor is retained as a sanitized CPU test fixture
from commit `558b2143`; the existing API and recipe tests remain strict.
The restored graph is checked independently, including its readiness edge and
all serialized links in the structural projection. A real browser export and
registered node check are still required before a render. See the
[workstation handoff](gtrg_pr121_workstation_handoff.md).
