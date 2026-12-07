# vLLM-Omni v0.34.0 Midstream sync audit

## Immutable inputs

- Upstream tag: `v0.34.0`
- Upstream commit: `06a28821a7f72bdb436c3df656b10f67fded0846`
- Previous released downstream: `v0.30.0+rhaiv.4`
- Previous released commit: `0ad64463b14feaf2133c19126a143badfe981ee3`
- Infrastructure replay source: `main` at `5d192a218518c8c63b8c88cd14802a0ed9b5003a`
- Paired base-vLLM wheel run: `44125752574` from `nm-vllm-ent:sync-v0.34.0`

## Infrastructure replay

Restored the reviewed Midstream integration surface from the preserved `main`
tip: `midstream/`, the three UBI Dockerfiles, `docker-bake.hcl`, and the two
Midstream-owned workflows. Upstream-owned `.github/` metadata and workflows
remain aligned with the immutable upstream baseline; `pre-commit.yml` carries
only the reviewed replacement-tree diff-base adaptation. Automatic Omni
dispatches use `nm-cicd:sync-v0.34.0` rather than the historical feature branch.

The candidate tree was constructed from the immutable upstream tag without
merging the old downstream tree. Before publication, an `ours`-strategy merge
records `main` as ancestry solely so the replacement-tree sync can merge through
the protected-branch PR workflow; that merge imports no files or content from
`main`.

## Carry disposition

The previous sync inventory was discovered with the transition-safe equivalent
of:

```jql
project IN (INFERENG, RHAI)
AND component = "INFERENG Midstream"
AND labels = omni-carry
AND labels = omni-sync-v0-30-0
ORDER BY assignee, key
```

The following versioned v0.30.0 carries are present in upstream v0.34.0 and are
not replayed into the new source tree:

- INFERENG-10371 — package runtime assets; upstream PR #7956
- INFERENG-11438 — multimodal watermarking; **partially absorbed** via upstream
  PR #7366, which landed the framework and AudioSeal only. The VideoSeal
  image/video watermarking half (`vllm_omni/watermarking/video_seal.py`, the
  `videoseal` extra, and the image/video watermarking tests) is not in
  upstream v0.34.0 or upstream `main`. Image and video watermarking is
  explicitly dropped from the v0.34.0 initial tag; restoration is tracked in
  [RHAI-149687](https://redhat.atlassian.net/browse/RHAI-149687)
  (steward: Alex Brooks).
- INFERENG-11446 — Qwen3-Omni realtime; upstream PRs #7285, #8279, #8339, #8566 and #8294
- INFERENG-11737 — OmniVoice instructions; upstream PR #6105
- INFERENG-11738 — realtime duplex compatibility; upstream PRs #8839, #8840 and #8896
- INFERENG-11768 — Blackwell Code2Wav dtype; upstream PR #9144
- INFERENG-11811 — OmniVoice ASR fallback; upstream PR #5784
- INFERENG-11812 — long-form OmniVoice generation; upstream PR #6409

Focused artifact and runtime checks remain the retirement gate. Until those
checks pass, the Jira carry records remain historical evidence rather than an
unqualified retirement claim.

Retained static release invariants:

- Exclude `fa3-fwd` from the shipped dependency set. Upstream v0.34.0 treats it
  as optional at runtime, so the adapted replay removes only the dev dependency.
- Exclude unsupported `cosmos-guardrail` from the runtime dependency set.

Approved dependency adaptation under RHAI-137135:

- Preserve the current downstream AV floor: `av>=13.1.0`.
- Preserve the latest released downstream accelerate requirement:
  `accelerate==1.15.0`.

The UBI image retains the existing `libxcb` and `mesa-libGL` packages. Their
presence does not resolve the VideoSeal/TensorBoard FIPS dependency chain;
INFERENG-11931 is explicitly non-gating for the initial Midstream tag.

## Initial validation contract

The December 1 initial-tag gate is intentionally narrow:

1. paired Omni wheel and image build completes;
2. the image starts; and
3. at least one representative request succeeds.

Broader model, modality, security, FIPS, and performance validation continues
through the first-RC and final-RC milestones.

## December 1 review correction

Review found that the initial infrastructure replay treated `.github/` as a
blanket downstream-owned directory and restored stale pre-v0.34 copies of
`.github/CODEOWNERS` and `.github/PULL_REQUEST_TEMPLATE.md`. That overwrote
upstream ownership additions, retained rules for removed paths, and discarded
newer contributor guidance.

The correction restores both files byte-for-byte from upstream `v0.34.0` at
`06a28821a7f72bdb436c3df656b10f67fded0846` and replaces the blanket policy
with per-path classification. A complete audit of the reviewed head classified
all 34 changed paths: only six overlapped files present upstream, these two were
the only exact previous-downstream copies, and the other four contained bounded
reviewed integration or dependency hunks. After restoring the two files, the
current baseline delta contains 32 paths. There are no other source, runtime,
model, or test-code deltas, deletions, renames, binary changes, submodules, or
mode changes outside the declared integration surface.

Future syncs must flag an upstream-existing path when its candidate blob equals
the previous downstream blob but differs from the selected upstream baseline,
and must review every remaining upstream-file hunk rather than relying on a
directory allowlist.

## December 7 review follow-up

A second review (2026-12-03, after the December 1 correction) found two
remaining issues; both are corrected in this commit:

- `midstream/tests.yaml` referenced five test paths that upstream v0.34.0
  renamed or removed. The Voxtral TTS entries now use
  `test_voxtral_tts_expansion.py`, the online FLUX.2 Klein entries are
  replaced by `test_flux2_expansion.py` (the offline Klein test is unchanged
  and still present), and the removed
  `tests/e2e/offline_inference/test_flux2_dev_text2img.py` entry is dropped.
  Every remaining path in the file was re-validated against the synced tree.
- The INFERENG-11438 disposition above was corrected from "present upstream"
  to "partially absorbed", with the explicit drop decision and the
  restoration carry recorded as [RHAI-149687](https://redhat.atlassian.net/browse/RHAI-149687).
  The reviewer's remaining two findings (upstream `.github/` workflow policy
  and the stale `CODEOWNERS`/`PULL_REQUEST_TEMPLATE.md` overwrites) were
  already resolved in the December 1 correction commit `8fa845cfe`, which
  postdates the review comment.
