# Independent GTRG and ASMO versioning

GTRG is the video production application; ASMO (Adaptive Semantic Motion
Orchestration) is the intelligence engine. They share this repository but
have independent release lifecycles. Neither component must reach 1.0 at
the same time as the other.

## Source of truth

Root [versions.json](../versions.json) contains the independent component
versions. The baseline source commit is the historical source snapshot used
to initialize version tracking; it is not a runtime compatibility pin.
The manifest schema version is separate from both component versions.

- [GTRG changelog](../CHANGELOG-GTRG.md)
- [ASMO changelog](../CHANGELOG-ASMO.md)

Both start in pre-1.0 development. GTRG 0.14.0-alpha.1 adopts the agreed
development numbering; ASMO 0.6.0-alpha.1 starts tracking its priority-six
CPU learning milestone separately. These labels are assigned prospectively
to the baseline and do not invent earlier releases.

Follow [Semantic Versioning 2.0.0](https://semver.org/) conventions:
major.minor.patch with optional prerelease identifiers. Before 1.0, APIs
may change; document incompatible changes and migration explicitly.
For each component, use a minor increment for a new capability or breaking
pre-1.0 change, patch increment for a compatible fix, and an increased
alpha/beta/rc number for another build of the same target version.
Once stable, use normal SemVer rules (major for incompatible public API
changes). Do not bump an unrelated component just because it shares a
commit; bump both when shared changes affect both contracts. Numbering
does not imply percent completion.

## Boundaries and ownership

| Area | Owner |
| --- | --- |
| Input/UI, queue, renderer selection, runtime and API transport | GTRG |
| Scene scheduling, checkpoint handoff, assembly and export | GTRG |
| Audio/lyric timing, semantic motion and beat-plan intelligence | ASMO |
| Motion assessment, feedback, memory, strategy and evidence gates | ASMO |
| Gemma service integration and renderer adapter | GTRG |
| Semantic planning prompt contracts and guidance semantics | ASMO |
| Interface and integration contract between app and engine | Both |

Changes are classified by behavior and interfaces, not a blind directory
split. This policy does not move existing modules or duplicate code.

## Releases and changes

- Update the affected component version in the manifest and its own
  changelog together. Record evidence, migration notes and known limitations.
- When formally releasing, create an immutable component-specific tag
  (e.g. gtrg-v0.14.0-alpha.1 or asmo-v0.6.0-alpha.1), only after its
  release gate passes; two component tags may point to different commits.
  This baseline creates no release tags and makes no public release.
- Review compatibility and test the actual supported GTRG/ASMO pair;
  never imply compatibility based on version numbers alone.
- Legacy workflow filenames, checkpoint version "1.4", output paths,
  adapter hashes and memory/receipt schema versions are separate contracts.
  Do not rename or modify them as part of product numbering.

## Run provenance

Cloud canary and local CPU preflight now write a separate, write-once
preparation_provenance.json for newly prepared runs. This records declared
component versions, registry hash, actual Git HEAD and dirty status when
known, project Python, requested model, configuration and input hashes.
Local preflight additionally records the static ComfyUI version if found and
the checked adapter source hashes. The record is preparation-only, not proof
of actual rendering, a signed attestation, or a verified runtime model.
Full runtime integration remains a separate task.

For future execution receipts, record the two independent versions from versions.json,
the actual checkout commit, adapter/source hashes, LTX model/checkpoint,
Gemma model, and ComfyUI/runtime identifiers in immutable run provenance.
Record unknown values honestly, and distinguish the declared versions from
the actual validated runtime. Do not overwrite existing manifests, invent
versions for old runs, or invalidate resumable checkpoints merely to add
labels. Implement and test this separately after the currently active run.
The preparation sidecar does not stamp the actual ComfyUI execution manifest.

## Independent 1.0 acceptance gates

### GTRG

- Repeated unattended full runs from intended seed/audio/optional lyrics
  in the supported ComfyUI interface; no shell-only production step.
- Real multi-scene render, verified frame/audio continuity and visually
  acceptable boundaries; final playable reel.
- Clear progress, previews, failure/recovery behavior, no duplicate
  submission, and reproducible installation/runtime.
- Record the supported ASMO version(s) and tested model/runtime matrix.

### ASMO

- Versioned, calibrated motion and visual evaluators with artifact-bound
  receipts, measured beat and action adherence and appropriate uncertainty.
- Repeated matched comparisons and held-out inputs across intended
  subjects/models; document failures and effect sizes, no cherry-picking.
- Demonstrate meaningful repeatable and cumulative adaptive improvement across
  successive policy revisions, with retention/rollback tests (see
  [compounding learning research](asmo_compounding_learning.md)), while protecting
  other quality metrics; no automatic promotion of unverified observations.
- Verify memory integrity, provenance, replay/concurrency handling,
  failure recovery and independent interface/contract tests.

Neither gate is satisfied by CPU synthetic tests or a single favorable cloud
canary alone. A stable GTRG release may pin a validated ASMO prerelease;
ASMO may independently reach stable release before or after GTRG.

## Check the version registry

From the repository root:

    python -m unittest discover -s tests -p test_component_versions.py -v

The test checks manifest shape, SemVer syntax, and separate changelog
headings. It does not prove rendering or adaptive learning efficacy.
