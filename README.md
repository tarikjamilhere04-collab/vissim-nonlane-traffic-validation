# Validating PTV Vissim Against Observed Non-Lane-Based Traffic

Trajectory extraction, cleaning and behaviour measurement pipeline for comparing a PTV Vissim microsimulation with observed traffic that does not use lanes (Dhaka, Bangladesh).

Undergraduate thesis, Department of Civil and Environmental Engineering, Islamic University of Technology (IUT), Bangladesh. Supervisor: Dr. Nazmus Sakib, PhD, PE.

**Who did what.** The thesis was done with Md. Arman Ali Soscho. The video recording, frame annotation, detector training, tracking, homography, scale correction and the accuracy checks against hand-marked positions were done together. The scale-correction script is included here because every later step reads its output. The rest of this repository is the work of Md. Tarik Jamil: path cleaning (Hampel filter, gap filling, Kalman filter with RTS smoother), the synthetic reference generator, the leader and manoeuvre rules, the six behaviour measures, the Wiedemann-99 fits, the Vissim model inputs and the field-versus-model comparison.

## What the study asked

Microsimulation studies of South Asian traffic routinely apply lane-based car-following models to traffic that does not use lanes. This repository tests that assumption: vehicle trajectories are extracted from video of an urban arterial, behaviours are defined as computable quantities, and the same quantities are measured on the field data and on the output of a Vissim model whose inputs were taken from that data.

**Study site:** Sonargaon Janapath, in front of Zamzam Tower, Uttara, Dhaka. One carriageway of a four-lane divided road, 10.0 m wide (9.99 m measured). Recording: 16.0 minutes, 4K, 30 frames per second, elevated oblique camera.

**The simulation is not a model of the site.** The filmed section has no signal and no downstream control in view, so vehicles never queue and the behaviours of interest hardly occur. The comparison therefore uses a four-leg signalised test intersection (3 lanes of 5.0 m, 180 s cycle, 600 s run with a 60 s warm-up). The result is one run with one random seed, so no run-to-run variation is quantified.

## Results

| Behaviour | Measure | Observed | Simulated |
|---|---|---|---|
| Lateral spreading | Normalised entropy of lateral position (20 strips) | 0.974 | 0.950 |
| Lateral packing | Vehicles abreast per 3 m (median) | 1.48 | 0.60 |
| Creeping, definition A | Share of all time spent at 1 to 5 km/h | 12.5% | 16.3% |
| Creeping, definition B | Share of boxed-in samples (leader gap < 2 m) in which the vehicle is still moving | 63.3% | 28.1% |
| Boxed in at all | Share of samples with a leader less than 2 m ahead | 19.8% | 4.5% |
| Tailgating | Share of following time at time headway < 0.5 s | 13.3% | 1.9% |
| Weaving | Deliberate sideways manoeuvres per vehicle-minute | about 18 motorcycle, 10 battery auto-rickshaw, 7.5 car | 0.12 to 0.24 times the observed rate, class ordering lost |

How to read this:

- Lateral spreading is reproduced, but the spread index is close to its maximum on both sides and the two carriageways have different widths, so this shows that nothing is badly wrong, not that the two agree closely.
- Creeping gives two different answers depending on the definition. Measured as time spent crawling (A) the model is close to the road. Measured as whether a boxed-in vehicle keeps moving (B) the model rarely reaches that situation at all (4.5% of samples against 19.8%), so most of the gap is the model not producing the situation, not a different response to it.
- Tailgating is under-produced about sevenfold at the 0.5 s threshold. Two things contribute. Fitted standstill distances (CC0) came out negative for five of six classes, which fails the physical admissibility check, so those classes use Vissim defaults. And each class has a single CC0 and CC1, which describes a median driver; with the battery auto-rickshaw values (CC0 = 2.13 m, CC1 = 0.26 s) a headway under 0.5 s needs a speed above about 32 km/h, which that vehicle does not reach. Tailgating is a tail behaviour, and reproducing it probably needs a distribution of headway parameters across drivers. That was not tried here, so this repository does not show that the shortfall is a property of the Wiedemann model itself.
- The observed tailgating share rests on the same gap measurements that gave some negative standstill distances, so part of the 13.3% may be measurement bias and not driver behaviour. The direction of the shortfall is reliable. Its size is less certain.
- These are qualitative readings. No match tolerance was fixed before the run. This is a first comparison, not a validation.

## Pipeline

Scripts are numbered in run order. Paths inside the scripts point to the author's drive (`S:\soscho`) and need editing.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 0 | `phase0_scale_correction.py` | `trajectories.csv` | `trajectories_scaled.csv`, `phase0_scale_correction.txt` |
| 1 | `phase1b_FOR_REAL.py` | `trajectories_scaled.csv` | `trajectories_filtered.csv`, `trajectories_filtered_quarantined.csv`, `phase1_diagnostics.txt` |
| 2 | `phase2_behavior_extraction.py` | `trajectories_filtered.csv` | `phase2_pairs.csv`, `phase2_lateral.csv`, `phase2_report.txt` |
| 2b | `phase2b_scale_check.py` | `trajectories.csv` (raw, has pixel columns), `trajectories_filtered.csv` | vehicle-width scale check report |
| 2c | `phase2c_lateral_behaviour.py` | `trajectories_filtered.csv` | `phase2c_manoeuvres.csv` |
| 2d | `phase2d_vehicle_dimensions.py` | `trajectories_filtered.csv`, `phase2_pairs.csv` | length versus clearance trade-off report |
| 3a, 3b | `phase3a_figures.py`, `phase3b_report.py` | `trajectories_filtered.csv`, `phase2_pairs.csv`, `phase2_lateral.csv`, `phase2c_manoeuvres.csv` | figures, report |
| 3c | `phase3c_desired_speed.py` | filtered trajectories, pairs | `phase3c_desired_speed.csv` |
| 3d | `phase3d_vissim_sheet.py` | filtered trajectories, phase 2 and 2c outputs, `phase3c_desired_speed.csv` | Vissim input sheet |
| 3e | `phase3e_weaving_distribution.py` | `trajectories_filtered.csv`, `phase2_pairs.csv` | weaving distribution report |
| 4 | `phase4_compare.py` | Vissim `.fzp` and `.fhz`, phase 2 outputs | `phase4_comparison.txt`, figures |
| 5 | `phase5_defence_brief.py` | Vissim `.fzp` and `.fhz`, filtered trajectories, pairs, manoeuvres | `Defence_Brief.html`, the four-behaviour comparison in the table above |

Synthetic reference trajectories (used to tune the cleaning and to validate the leader and manoeuvre rules, not used in the field-versus-model comparison):

| Script | Purpose |
|---|---|
| `synth_generator.py` | Intelligent Driver Model (longitudinal) and MOBIL (lateral) trajectories with known truth and realistic detector noise |
| `phase1b_FOR_SYNTHETIC.py`, `phase1b_trajectory_filter.py`, `phase1_trajectory_filter.py` | The cleaning chain pointed at synthetic data, and earlier versions of it |
| `phase1d_filter_optimizer.py` | Sweeps filter settings against known truth |
| `phase2_VALIDATION.py` | Checks leader pairing and gaps against synthetic truth |

Earlier exploratory scripts that work from the unfiltered file and are not part of the pipeline above: `wiedemann_params.py`, `speed_percentiles.py`, `vissim_params_by_class.py`, `vissim_class_overrides.py`.

## Method

1. **Scale correction.** The homography compresses the lateral axis. `phase0_scale_correction.py` computes a lateral factor as carriageway width divided by the observed lateral span of detections (10.00 m / 6.72 m) and leaves the longitudinal axis unchanged. It was checked against vehicle widths measured through the homography, an independent quantity (median ratio 0.95 across classes). See Known issues for how this relates to the factors quoted in the thesis.
2. **Outlier removal.** Single-frame detection jumps are removed with a Hampel filter (window 0.33 s, threshold 3 scaled MAD, scale 1.4826). Tracks are split where position jumps by more than 1.5 m, which is how identity switches show up.
3. **Smoothing.** Short gaps (up to 5 frames) are filled and each track is passed through a constant-acceleration Kalman filter with a Rauch-Tung-Striebel smoother, with measurement noise set per class from the data. The process-noise setting (jerk standard deviation 0.05 m/s^3) was chosen by sweeping filter settings on synthetic trajectories with known truth. On 933 synthetic tracks (116,680 matched rows) this gave speed RMSE 0.29 m/s and acceleration correlation 0.70, against 0.35 m/s and 0.57 for Savitzky-Golay (2.4 s window) and 0.32 m/s and 0.47 for a symmetric exponential average (0.5 s). Tracks that still show implausible dynamics after smoothing are written to the quarantine file and excluded.
4. **Lane-free leader identification.** Lane-index methods cannot work without lanes. A vehicle is a leader if it is less than 30 m ahead and its lateral overlap with the follower exceeds 35% of the mean half-width. On synthetic trajectories the rule picks the true leader in 80.3% of cases, and when it does the gap error is 0.46 m RMSE with +0.004 m bias.
5. **Parameter fitting.** Wiedemann CC0 and CC1 are fitted jointly by Theil-Sen regression of gap on speed over steady-following samples (relative speed under 0.5 m/s, speed above 1.5 m/s). A fit is accepted only if CC0 lies in 0 to 5 m and CC1 in 0.20 to 3.00 s. Only the battery auto-rickshaw passed.
6. **Comparison.** Each behaviour is recomputed from the Vissim `.fzp` output with the same definitions used on the field data. Sideways position in the model is rebuilt from the within-lane coordinate (POSLAT), because counting changes of lane index misses most sideways movement in this model.

## Accuracy of the extracted trajectories

- Detector (YOLO11s, 6 classes): mAP at IoU 0.50 of 0.767 and 0.607 averaged over 0.50 to 0.95.
- Position noise floor, estimated on raw positions as MAD of the second difference divided by the square root of 6: 0.80 cm sideways and 3.61 cm along the road. This only sees frame-to-frame jitter. Anything smooth over three frames, such as a fixed offset or slow drift, is invisible to it, so it is a lower bound on the error.
- Against 470 hand-marked ground points the tracked position carries a class-specific offset (median +0.57 m for cars, +0.19 m for battery auto-rickshaws) that is nearly constant within a vehicle. After removing click noise the sideways tracking error is about 3.5 to 6 cm. A constant offset shifts absolute position and gap but cancels out of measures based on change in position.
- Only about 27% of true following pairs have both vehicles inside the 24 m camera window. Short-gap quantities such as CC0 and CC1 are little affected. Mean gaps are biased low and the free-flowing share is biased high.

## Data availability

The full trajectory dataset and the source video are not included. The video shows identifiable vehicles and people, and the processed files exceed GitHub's size limits. The dataset is available on request.

## Requirements

Python 3.10 or later, with numpy, pandas, scipy and matplotlib.

    pip install -r requirements.txt

Running the Vissim comparison steps needs PTV Vissim output files (`.fzp` and `.fhz`).

## Known issues and open items

- **Scale factors.** The thesis (Section 4.5) reports the applied correction as 1.546 across the road and 1.087 along it, set by hand. `phase0_scale_correction.py` derives its lateral factor from carriageway width and does not change the longitudinal axis, so it does not reproduce those values. The two have not been reconciled. Results that compare classes or describe the shape of a distribution do not depend on the size of the factors. Absolute distances and speeds do.
- **Lateral extent.** The filtered tracks used in the comparison span 6.06 m between the lowest and highest lateral position. The simulated approach is wider (3 lanes of 5.0 m), so width-sensitive comparisons are normalised and not compared directly.
- **Vehicle dimensions are assumed**, not measured. 2.8% of vehicle pairs give a negative gap, which means the assumed lengths are slightly too long. The data fixes length plus lateral clearance only as a sum and cannot separate them.
- **Five of six classes use Vissim default car-following values**, because the fitted standstill distance was negative. The CNG class has too few usable tracks (9 with-flow tracks, median speed under 1 km/h) and is excluded from all behavioural comparison. CNG and battery auto-rickshaw are visually similar and may be partly merged by the detector.
- **One run, one seed**, on a test network that is not the study site.

## Repository contents

Scripts as listed above, eleven figures (`fig01` to `fig11`), `requirements.txt` and `LICENSE`.

## Author

Md. Tarik Jamil
[LinkedIn](https://www.linkedin.com/in/md-tarik-jamil-8b739b315/) | [ORCID](https://orcid.org/0009-0005-3659-4941)

## License

MIT (see LICENSE). Figures and thesis text are the authors' own work.
