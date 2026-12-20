SPL final experimental extension (Batch 3)
=========================================
Run from Mac Terminal after extracting into Downloads:
  cd ~/Downloads/spl_final_experiments && bash run_all.sh && open -R spl_final_experiment_results.zip

Requirements: the same working ~/Documents/turbulence_research/.venv, detector
weights, COCO annotations, and original completed ~/Downloads/spl_revision_batch
folder with its downloaded_images and fresh_checkpoints (or original result ZIP).
The package never changes the original repository or preceding batch. No new
image downloads are attempted. Missing or altered inputs cause a clear error.
All 200 prior checkpoint hashes and image hashes are verified before inference.
The previously used software versions, weight hashes and annotation hash are
required. Keep the previous batch and its images available until completion.

Design fixed before this new run:
A. Crop: all 200 previously selected scenes, 32 realizations, both detectors.
   Generate a 140-pixel independent white-Gaussian halo around the original
   640x640 central noise. Smooth with sigma=35 and truncate=4; crop the central
   region. This ensures no finite-domain extension enters the retained field,
   while using the original central noise and the original periodic marginal
   displacement standard deviation A=6. Compare reflect/wrap/crop on three-way
   common matches and also report pair-specific comparisons.
B. Blur: first 100 scenes in the original randomized order, fixed before this
   extension; same sigma=35 and A=6. Apply uniform Gaussian blur (sigma=2 px,
   17x17 kernel, REFLECT_101, after remapping) to the reflective and periodic
   images. This is a controlled blur surrogate, not a spatially varying PSF or
   a complete atmospheric turbulence model.
C. Scale: same fixed 100-scene subset, sigma=15 and 60, A=6, reflect and wrap.
   Reuse sigma=35 baseline. Report absolute boundary/interior thresholds
   (<=35, >=105 px) and normalized thresholds (<=sigma, >=3*sigma).
   Four-way common-match comparisons hold the original absolute strata fixed
   when estimating changes from the baseline. Normalized strata can change
   the object population and are not a causal comparison.

Total 51,200 new detector predictions: 12,800 crop, 12,800 blur, 25,600 scale.
Original baseline predictions are read from checksum-verified checkpoints;
there is no repeat baseline inference. Matching, even/odd cross-fitting,
correlation clipping, SD floor and minimum calibration counts are unchanged.
The output includes raw observations, fold scores, scene scores, retention,
paired changes, and 97.5% descriptive scene-bootstrap intervals. Not simultaneous
inference. Follow-up experiments reuse the previous validation scenes and are
not another independent validation. No promised direction of effect.

If interrupted, repeat the same command. Verified completed scenes are reused.
Keep the resulting ZIP and upload it for analysis. No manual Python edits.
Synthetic tests cover field equivalence, stationary crop variance, matching
and scoring, and output integrity. Actual detector inference has not been run
in the package-development environment; it runs on your Mac.
