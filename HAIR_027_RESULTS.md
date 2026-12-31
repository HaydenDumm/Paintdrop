# Paintdrop 0.2.7 verification

Tested in Blender 5.3.1 on Windows using generated scenes. The release ZIP was validated, installed into a clean profile and checked against the source files. All 205 files matched on an additional startup after upgrading an existing 0.2.6 installation.

## Speed

The tests below measure Blender operations with the process already running. Timing includes the view-layer update for a rebuild or slider. Timings vary with machine load and character complexity.

| Operation | Goal | Before | 0.2.7 |
| --- | --- | --- | --- |
| Rebuild 220 mixed live meshes | <5 s | 1.263 s | 0.668 s median of three |
| Paint and apply 220 locks, 60 strips | <5 s | 55.687 s | 3.231 s |
| Repeat paint with unchanged input | — | 51.594 s | 0.738 s |
| One width or length slider | <30 ms | 75.95 / 76.17 ms | 18.24 / 15.11 ms warm median |
| First width edit with live scalp discarded | <30 ms | 81.55 ms | **79.82 ms, missed** |
| Check 220 locks against four views | <3 s | New | 1.586 s |
| Six viewport views with 220 locks at 420 px height | <5 s | No matched run | 0.154 s |

The first width and length edits after rebuilding took 15.53 and 15.07 ms. The slow cold case has to rebuild the collision surface. The paint benchmark uses four projections of a 512×512 synthetic drawing on the same 220 side-lock positions. The final benchmark also labels ten of those locks as covered filler to exercise the calmer strip. The initial paint test includes the material update and rebuilding lock meshes from existing guides. It excludes placing and physically settling new locks. The check benchmark uses a deliberately mismatched test drawing to exercise all four comparisons. Its overlap scores of 41.7–43.9% measure that fixture only.

## Accuracy and export

- The 68-lock acceptance head reached 100% sampled scalp cover. Maximum measured penetration was 0.00 mm. The root ring itself is intentionally embedded. A separate test sank a first-ring vertex and verified that the check named its lock.
- The initial fringe left 15.47 mm visible on each side. After lengthening the reported locks the gaps were 0.00 mm against 3.44 mm in the drawing. Both ears had a continuous over-and-behind path. Separate checks detected flared ends and mirror patterns.
- The sparse-head test went from 10% to 94% with 30 fillers. Coverage depends on the starting roots. The 100% result uses the denser acceptance head.
- Export reduced 62,480 triangles to 26,000. The GLB was 10.38 MB with 60 packed strips in a 2560×3072 atlas, one head bone and 16 chains sharing 64 swing bones. The export preview took 1.315 s, writing finished at 8.484 s, and reimport and weight checks finished at 8.761 s.
- Distances from original vertices to their corresponding reduced lock measured 0.797 mm mean and 2.607 mm at the 95th percentile. This is one-way static surface error. It does not estimate motion quality.
- The Blender exporter warned about multiple texture nodes sharing a sampler. Reimport checks passed for material, UV direction, normals, joint counts and normalized weights. The small fixture also checked paint colours, fibre alpha, mask, normal data, file collision handling and rollback.

## Coverage and reproducibility

The clean install suite returned 190 PASS lines. The portrait and hair suite including its window run returned 108. The real-window tests exercised switching Place, Style and Comb, one-step stroke undo, storing and comparing versions, reference marking and mirrored face paint. The Workshop and Image Consistency window checks, legacy Wardrobe, Portrait, Live Studio and standalone face-paint checks passed.

Run from this checkout with Python 3 and Blender on PATH, or set BLENDER_EXE for the Python runners.

```sh
python build.py
python tests/run_tests.py
python tests/run_portrait26.py --window
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/bench_studio27.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/bench_game27.py
```

## Limits

- No artist scene or game project was used. No in-engine animation or large production-file cleanup was tested. Scene Tidy tests verified duplicate handling, stale selections, a recovery copy containing orphan data, and preservation of unselected items.
- Version snapshots keep guides and material references. Preserve texture pixels in a separate project copy before repainting. The comparison is a shaded shape preview.
- Profile fitting uses a geometric fallback for hidden or ambiguous regions. Colour filtering is heuristic. Review close matches between skin, ornaments, background and hair.
- The optional game export uses a diffuse fallback on unpainted materials. Adjust available bones and the triangle budget per target. See [the workflow guide](skills/paintdrop/hair27.md).
