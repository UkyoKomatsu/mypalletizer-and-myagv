# Fixed A4 ArUco board (offline)

Print `offline_reference_board.pdf` on A4 in portrait using **Actual size / 100%**
with Fit, Shrink, borderless enlargement and duplex off. Tape to a rigid, flat,
matte surface; do not cover the tags or their white margins with glossy tape.
The PDF is vector and actual size, not a screenshot. No printer or robot has
been used in this task.

- Dictionary: `DICT_4X4_50`; IDs 0 top-left, 1 top-right, 2 bottom-right,
  3 bottom-left. Each nominal black-border edge is 24 mm. All tags upright.
- Origin is the central cross at the plane of the page, centered among the
  four marker centers. +X right, +Y toward page top, +Z out of page.
  Center coordinates in mm: 0 (-65,+40), 1 (+65,+40), 2 (+65,-40),
  3 (-65,-40). Corners in model order are TL, TR, BR, BL.
- Put the block in the dashed 80 × 44 mm zone with the 2×4 long edge parallel
  to +X. Between the nearest tag edges the clear interior is 106 × 56 mm.
  Under oblique views the block can still occlude an individual marker;
  verify marker visibility in each image, and do not move the print or block
  between A/B/A captures. Keep all four tags visible when possible.
- At 300 mm optical depth and focal length 600 px, a 24 mm edge spans roughly
  48 px when front-facing (only a design estimate); verify tag detection at the
  actual standoff and angle. In the saved 640x480 captures, f was about 609 px
  and LEGO Z was about 207-233 mm (A0: 221.4 mm). With the added near-normal
  table standoff, a 24 mm tag is estimated at about 57-65 px and the full tag
  footprint (154 x 104 mm) at roughly 371-413 x 250-279 px in a front-facing
  capture. These are size estimates, not guarantees of detection or fit.
  Do not treat a single tag as interchangeable with
  the full board.
- Measure both 100 mm ruler runs, tick-center to tick-center. If measurements
  differ materially from nominal, reprint at actual size; if residual print
  scale remains, enter both values in mm to update only the board model.
  A ruler cannot correct sheet buckling or non-uniform local distortion.
  The JSON corners already incorporate the print correction: **do not
  multiply by print_scale_xy again**. Archive a copy with the actual captures.
- The default JSON describes an unmeasured nominal print; do not label it as
  measured calibration. Use output filenames specific to the printed sheet.

```powershell
python -B generate_offline_reference_board.py
python -B generate_offline_reference_board.py --model-only --measured-x-mm 99.8 --measured-y-mm 100.1 --model board_sheet_01.json
python -B -m unittest -v test_generate_offline_reference_board
```

Requires Python and OpenCV with ArUco (`cv2.aruco`; tested with 4.9). The test
checks A4 PDF dimensions, vector tag cells by rasterizing and reading them
back with OpenCV, ID and corner ordering, and the scale-correction CLI.
