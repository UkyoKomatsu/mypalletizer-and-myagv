# #03 Offline LEGO upper-face stud-grid diagnostic

No motion, capture, or hardware connection. The script reads existing frame JSON/RGB and pose metadata only. Baseline **A** is the saved outer-contour estimator (XYZ and edge rays); candidate **B** is the stud-grid estimator, unrelated to the A0/B movement labels.

## Method and limitations

- Rectify grayscale image onto a plane normal to the saved camera gravity and passing through the saved A point, using recorded intrinsics. Color/depth coordinate compatibility inherited from the saved target and camera profile; nonzero recorded distortion is rejected rather than ignored. This does not estimate a new height.
- Search full orientation and bounded center shifts around A, for a nominal 16 mm stud pitch and a 2×4 or 2×2 layout selected by A's size ratio. Check each site for multi-sector rim evidence within A's eroded contour. Reject missing support, a similarly scoring distinct alternative, or a boundary fit. Support thresholds and 16 mm are pilot settings, not validated for other blocks or viewpoints.
- A and B share ROI, shape class, plane/height, and gravity; B cannot rescue failed A localization. Difference in the common plane and angular disagreement are not absolute accuracy. No independent geometric ground truth or manually validated stud annotations were available. Repeated images are not independent runs.
- 2×4 yields a long **axis**, not a directed heading (mod 180°). Unmarked 2×2 yields only the edge family (mod 90°); no unique long side or 90° physical heading. No real 2×2 among A-valid frames; 2×2 behavior is synthetic-only.

## Final results (OpenCV remap; all saved frames)

| Saved set | A present | B accepted | Other B outcomes |
| --- | ---: | ---: | --- |
| 20261214_camera_geometry_03 | 116/299 | 1/299 (1/116 A-conditional) | 183 no A ROI, 115 incomplete rim support |
| dots_aba_y_20261215_145030 A0 | 7/7 | 6/7 | 1 incomplete rim support |
| dots_aba_y_20261215_145030 B_stopped_diagnostic | 7/7 | 2/7 | 4 ambiguous, 1 incomplete |

Accepted pairwise differences (B−A): view_03 frame_0005, 1.667 mm and −4.017°; A0 frame_0002–0007, 3.801 mm and +0.258° to +0.582°; stopped diagnostic frame_0002–0003, 0.333 mm and +1.123°/+1.620°. The stopped set tripped the real tip-height guard and has no valid B/return; use its saved RGB/IMU for within-frame vision comparison only. Counts exclude preflight captures. Low coverage, especially for the older poses, rules out deploying this candidate as an unconditional replacement.

## Reproduce

From the mecharm directory, run: python -B offline_stud_compare_03.py <outputs/20261214_camera_geometry_03> <outputs/dots_aba_y_20261215_145030>

The CLI writes machine-readable per-frame JSON to stdout; it does not write dataset files. Use shell redirection if a JSON file is desired. Dependencies are NumPy and OpenCV only. Run python -B -m unittest test_offline_stud_compare_03. All four synthetic tests passed on Windows Python 3.10.11 (3.8-compatible syntax, Docker 3.8 not exercised here): eight studs, four-stud symmetry, missing stud, blank. For accuracy/coverage claims, use independently measured jig coordinates, actual 2×2 and 2×4 frames, and label each visible stud to separate clipping, appearance, and model mismatch.
