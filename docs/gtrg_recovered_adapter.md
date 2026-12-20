# Recovered installed workstation adapter — December 20, 2026

The workstation archive revealed a newer, divergent Phase 4 implementation.
For tonight's canary the source fingerprint receipt recognizes the exact
uploaded 12 source files; it does not install them, replace the existing
repository implementation, or attest to unsubmitted files. The compatibility
preflight rejects unexpected phase4 Python/JSON source or changed hashed files.
The original repository profile remains available.

Recovered behavior:
- LTX 2.3 prompt-only three-scene continuation; LTX 2.5 guided pilot limited
  to two-second scenes; FAST requires its dedicated connected canvas.
- A single seed uses last-frame handoff with original identity retained;
  multiple seed files use independent scenes (not the proposed pilot).
- Usable editorial draft checkpoints can continue without operator review.
  A draft in any scene yields continuous-draft.mp4, not verified
  continuous.mp4. Neither export alone proves beat synchronization.
- The default full ASMO gate writes observations into run-local learning;
  one attempt was requested; this is not global memory promotion.
- The uploaded source contains direct worker and gate hooks; other installed
  orchestration/bridge files were not included, so runtime validation remains
  required.

The recovered CPU contract test uses actual installed Phase 4 source and
exercises three four-second scenes, absolute 288-frame/576000-sample clock,
anchor handoff and original identity, corrupted anchor rejection, draft
classification and actual synthetic FFV1 checkpoint and MP4 assembly (media
mode). The cloud workspace ran contract-only mode with dummy artifacts, as
Torch/PyAV were absent; the workstation preflight requires those dependencies
and tests real CPU media. No generation is submitted by preflight.
FFmpeg documentation describes timestamp adjustment in concat demuxing:
https://ffmpeg.org/ffmpeg-formats.html#concat — exact final PTS/sample checks
remain important even when scene file duration looks correct.

This is a narrow compatibility route. A full source reconciliation, review
of remaining worker dependencies, and installation migration are separate
work; do not replace a working installed adapter with the older repo one.
