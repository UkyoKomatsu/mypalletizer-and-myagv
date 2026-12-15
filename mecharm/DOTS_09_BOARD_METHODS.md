# D/E offline board pose comparison

D and E reuse **one 3-D LEGO measurement per saved frame** in the color optical camera frame (x right, y down, z forward, mm). This tests pose transformation, not whether one estimator sees a better LEGO center. The shared dimension estimate is invariant under rigid change of frame; only its heading is transformed. A/B/C results can each be replayed in separate manifests with their original ROI/shape provenance.

## One fixed alignment

Use independently measured printed dimensions and a fixed, planar marker board. Keep the robot base in place; D assumes the same base coordinate system throughout. Pick one good, non-ambiguous reference image with a saved actual flange readback. The program computes board-from-base = board-from-camera(reference) × inverse(base-from-flange(reference) × flange-from-camera). This is fixed for every other frame. The reference is labeled and excluded from the validation plots, because D equals E there by construction. Different tilts/headings and independent measurement are needed to expose mounting errors; translation-only changes at constant orientation can cancel a fixed offset in this comparison.

E estimates camera pose from at least three noncollinear board markers using IPPE and all detected ordered corners. It excludes invalid cheirality/face direction, rejects RMS >1.5 px or max >3 px, and rejects distinct hypotheses within 0.15 px RMS of one another if pose difference is >1 mm or >1°. These are offline diagnostic criteria, not controller limits. Record failures as such; do not substitute a per-view D alignment or treat missing estimates as zeros.

## Manifest shape

```json
{
  "brick": "2x4",
  "reference_frame_id": "extra_reference",
  "camera_to_flange": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
  "frames": [
    {
      "id": "extra_reference",
      "rgb": "reference_rgb.png",
      "intrinsics": {"fx": 600, "fy": 600, "ppx": 320, "ppy": 240, "width": 640, "height": 480, "coeffs": [0,0,0,0,0]},
      "base_from_flange": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
      "center_camera_mm": null
    }
  ]
}
```

Identity matrices above illustrate the schema only. Save actual readbacks and the mount matrix used, never fill absent measurements with identities. Include additional recorded views in frames, not just the reference. Set center_camera_mm to the shared estimated center, or null on failure. Optional fields: dimensions_mm [short,long], gravity_camera (down vector), ransac_normal_camera (sign-insensitive), long_axis_camera (unit direction, yaw modulo 180° for 2×4 or 90° for 2×2), lego_source (A/B/C/version/frame), independent_truth_board_mm (only if separately surveyed in the board frame; never use the E estimate as "truth"). Ensure pixel geometry is for the same saved RGB and color optical frame; with nonzero coefficients use OpenCV Brown-Conrady model explicitly or provide separately rectified inputs. Board model stores measured corners already; do not apply print scale a second time. OpenCV with the ArUco module is required.

```text
python -B dots_compare_board_09.py --manifest path/to/manifest.json --board offline_reference_board.json --output NEW_OUTPUT
python -B -m unittest -v test_dots_compare_board_09
```

JSON embeds the supplied model, manifest, their hashes, image hashes, the one fixed alignment, pose hypotheses, marker residuals, camera/tip-independent geometry differences, IMU and RANSAC normal comparisons. CSV and graphs summarize the differences; annotated images show detection and the shared camera-space LEGO estimate. Agreement is not proof of absolute accuracy. Synthetic tests demonstrate correct operation, not physical validation.

For a standalone synthetic demo, generate a new fixture directory with `python -B -c "from pathlib import Path; from test_dots_compare_board_09 import fixture; fixture(Path('NEW_FIXTURE'))"` and run the command on its manifest with the project board. The fixture plants a 9 mm mount-X translation error and includes an explicit reference plus two held-out views.
