# Boundary-Induced Covariance Mismatch in Object Detection

Reproducibility assets for a study of finite-grid boundary conditions and Gaussian covariance calibration under synthetic Gaussian displacement fields. The work compares reflective, periodic, variance-matched and cropped controls using RT-DETR-L and YOLO11n on COCO. This is a synthetic geometric distortion study, not a physics-based atmospheric simulator.

## Repository layout

| Path | Contents |
| --- | --- |
| `experiments/scene_validation/` | Original scene selection, inference, covariance analysis and prior sensitivity code |
| `experiments/distortion_controls/` | Cropped-domain, uniform post-warp blur and kernel-scale controls; exact source versions |
| `experiments/covariance_calibration/` | Archive audit, shrinkage sweeps, OAS, scene-disjoint calibration and warped-mask oracle |
| `protocols/` | Frozen 200-scene and 100-scene IDs, inference metadata and checksums |
| `results/` | Verified numerical summaries, uncertainty intervals and diagnostic tables |
| `data/archives/` | Exact archived baseline, extension and historical results needed for replay |
| `scripts/` | Integrity checks and reproduction entry points |

## Reproduce numerical analyses without detector inference

Use Python with NumPy, SciPy and pandas (versions recorded in the archived protocol). For example:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/reproduce.sh quick
bash scripts/reproduce.sh archive
bash scripts/reproduce.sh controls
```

The quick command checks bundle hashes and executes synthetic tests; the archive and controls commands recompute numerical scores from archived raw observations/checkpoints, not new detector predictions. Outputs are written under ignored `reproduced/`. Replays may take time. For exact floating-point reproducibility, use the original environment versions recorded in the protocol.

## Warped-mask reference

Obtain COCO 2017 instance annotations separately from https://cocodataset.org/ and use the same annotation file as the frozen protocol:

```bash
COCO_ANNOTATIONS=/path/to/instances_val2017.json bash scripts/reproduce.sh masks
```

Actual mask replay was completed for 200 scenes. This analysis reconstructs predictions already associated with clean boxes; it does not perform fresh detector association or recover unmatched detections. Historic mask sample-correlation outputs may be numerically unstable for degenerate constant shifts: consult the corrected diagnostic in `results/warped_mask_reference/oracle_geo_corrected_summary.csv`. It is a separate diagnostic, not a replacement for the main geometric/population or residual-correlation results.

## Original inference

Original source is provided for transparency. Inference requires the original COCO image files, annotations, detector weights, historic exclusion manifests and recorded software versions. These assets are not bundled. The original inference launchers may expect the author's existing local research directory and cached images; inspect the experiment READMEs before running. The archive and controls entry points avoid those dependencies.

## Interpretation

- The original geometric selection gate and its additional evaluation did not satisfy the predefined criterion.
- Fixed half-shrinkage lowered mean NLL by 0.098 and 0.138 nats/pair for RT-DETR-L and YOLO11n under same-object calibration. The corresponding pooled scene-disjoint improvements were not clearly established.
- Main scores are conditional on commonly matched detections. The boundaries differ in uncertainty induced by the simulated forward operator; this is not a claim of improved detector accuracy.
- Bootstrap intervals are scene-level and descriptive. Control and follow-up evaluations reuse the 200-scene cohort.
- Code and result archives are provided for private author review first; confirm rights, licenses, collaborator consent and repository visibility before public release. COCO images, model weights, unpublished manuscript, review documents and local authentication data are not included. No license is assigned automatically.
