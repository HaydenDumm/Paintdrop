# Paintdrop 0.2.8 - Sculpt Review checks

Tested with background Blender 5.3.1 on Windows. Results describe local execution, excluding assistant inference, network time and artist review.

## Character evidence

Append the relevant objects from copies in an isolated session with automatic scripts disabled. Record the SHA-256 of the source blend before loading and again on completion. The harness never calls save. Render front and profile orthographically and a 40 degree three-quarter perspective at 3.4 frame widths. Use a fixed neutral light, rest geometry and approximate base paint. Capture 224 px tiles and hashes in the output directory.

| Target | Base triangles | First review | Median of 5 repeated reviews |
| --- | ---: | ---: | ---: |
| Elizabeth, The Huntress head with eyes, lashes and brows | 24,962 | 3,690 ms | 218 ms |
| Elizabeth, The Hunted head with eyes, lashes and brows | 24,962 | 4,700 ms | 302 ms |
| Draken body | 73,824 | 682 ms | 213 ms |

Repeated requests reuse the same view and evidence if dependencies still match. Timings vary under concurrent load. A cold character review can occupy the Blender thread for several seconds. For smaller edits omit unrelated context and whole-head eye diagnostics. To skip retransmitting unchanged images, repeat the same request with its revision in `since`.

- The two Elizabeth reviews returned 15 estimated skin landmarks each. The control leaves the original head intact. A separate test adds a known 0.85 mm peak distortion near the upper lip on an in-memory copy, then tries a 0.8 mm local depth correction. The solver changed 75 vertices and reduced RMS depth error in the test region from 0.275 to 0.123 mm. Front X and Z coordinates remained identical. Blink, open and smile were inspected at fixed framing. All 11 shape key arrays were restored byte for byte. Both original character files retained their hashes. The mouth interior and final shader stack are outside this probe.
- The Leshra trial uses an isolated synthetic branch fragment and a crop from the approved base sheet. Two surface handles and a radial profile changed 1,781 vertices while preserving the side projection and both attachment rings. No completed Leshra mesh was available for the test.
- Earlier broad lip attempts were refused by the self-intersection guard. Shrinking the affected area and moving away from the mouth seam produced the accepted probe. No geometry safety thresholds were relaxed.

## Release comparison

Two orders, five warm repetitions per order, same fixtures, Blender version and local machine. Pooled medians follow. The quick generator itself was unchanged. Its output geometry matched exactly between versions.

| Synthetic case | 0.2.7 | 0.2.8 |
| --- | ---: | ---: |
| Quick clay body, 93,724 vertices | 5.263 s | 4.574 s |
| Existing live edit, identical 27 vertices | 52.34 ms | 54.13 ms |
| New review + preview + apply on an 8,827 vertex head | unavailable | 147.59 ms |

The new solver had different falloff and moved 23 vertices on the synthetic head. The live edit was 3.4% slower in these runs. No general speedup, artistic preference, token reduction or end-to-end time improvement is established. The blind artist comparison, equivalent fresh champion builds across three workflows and full animation tests remain open. Diagnostics use static motion samples. The material preview approximates layers and excludes procedural shading, scene lights and evaluated modifiers. Verify the final look in Blender or the game.

## Reproduce

Run from the repository root with Blender, Python and NumPy available. Use an empty local evidence directory and your own approved project assets. Inspect the generated PNGs before adding `--verify-rollback` to the character check.

```text
python tests/run_sculpt28.py
python tests/run_portrait26.py
python build.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/smoke_release28.py -- dist/paintdrop-0.2.8.zip
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/bench_sculpt28.py -- PROJECT EVIDENCE
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/bench_branch28.py -- PROJECT/references/champions/leshra/leshra_base_body.png EVIDENCE
python tests/bench_draft28.py BLENDER_EXE OLD_SOURCE.zip EVIDENCE/draft
python tests/bench_draft28.py BLENDER_EXE OLD_SOURCE.zip EVIDENCE/draft/reverse --reverse
```

The prior source archive was the 0.2.7 checkout at 821104dd. The 0.2.8 checks exercise movement, masks, connected surfaces, proof reuse and invalidation, expression and pose diagnostics, garment contacts, topology transfer, stale edits, confirmation, undo data and panel registration. No interactive viewport, AI provider comparison or game engine was needed for these checks.
