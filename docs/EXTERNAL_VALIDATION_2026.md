# TRACK DNA — External Generalisation Experiment on 2026 Data: NOT RUN

**Date:** 2026-12-07 · **Status:** protocol frozen; experiment **not run**; **no 2026 telemetry was downloaded or used**.
**Original 2025 evaluation:** unchanged and separate (`results/final_metrics.json`, `results/test_predictions.csv`).

## 1. Why it was not run
The precondition was that authentic 2026 telemetry exists **and** that its use is permitted.

| Condition | Finding |
|---|---|
| Data exists | **Yes.** `github.com/TracingInsights/2026` contains a `Qualifying` folder with 22 driver folders for each of the six supported events: Bahrain, Monaco, Italian (Monza), British (Silverstone, plus Sprint Qualifying), Belgian (Spa) and Japanese (Suzuka) GP. Only GitHub directory listings were read; no telemetry file was opened. |
| Use is permitted | **Not established.** The archive is Apache-2.0-licensed and welcomes academic use, but it states that it does not own the data. Formula 1's Guidelines reserve text and data mining and use "in or with any artificial intelligence technology" without an express licence (`docs/DATASET_PROVENANCE.md` §6). |

**Team decision (2026-12-07):** do not run; document the limitation. **No replacement data was generated or simulated.**

**Consequence:** how the model behaves on the 2026 cars is **unknown**. All performance claims stay limited to the 2022–2025 seasons.

## 2. Frozen model and criteria (`results/frozen/frozen_model_manifest.json`)
Recorded before any 2026 step, at commit `0dcaf0c`:
- model file SHA-256 `1e18d245802cb5af7bd008f2674e701fe7c52fccc81396adf3a1a64b8e4c88cc` (Random Forest, default, refit on 2022–2024);
- schema: 273 features (`feature_names` SHA-256 in the manifest);
- pipeline: SimpleImputer (median) → RandomForestClassifier;
- SHA-256 of the code files (`features.py`, `predict.py`, `dataset.py`), the eligibility rules and the validation constants;
- evaluation criteria;
- SHA-256 of the five original 2025 result files.

`tests/test_provenance.py::test_frozen_model_manifest_still_matches` fails if any of these change.

## 3. Pre-registered protocol (to be used only if permission is obtained)
1. **Data:** all 2026 `Qualifying` and `Sprint Qualifying` sessions of the six events, downloaded with the existing collector logic into a separate, git-ignored folder (`data/external_2026/`). Not mixed with `data/raw/`; no change to `collection_log.csv`.
2. **Sample definition:** exactly the frozen eligibility rules (`src/dataset.py`: lap time, no pit lap, accurate, not deleted, green flag, slick tyres, no rain, ≤ 107 % of the session's fastest clean lap) and `validate_lap`. **Every** eligible lap is evaluated: no sampling, no exclusion after seeing results.
3. **Model:** the frozen artifact, loaded and checked against the manifest hash before and after the run. No retraining, tuning, threshold or recalibration.
4. **Report, whatever the result:**
   - accuracy, macro precision/recall/F1, macro ROC-AUC (if all classes are present), confusion matrix;
   - per-circuit recall, per-session accuracy, top-score distribution;
   - the number of eligible and rejected laps with reasons;
   - comparison with the 2025 results as a separate column (never merged into them).
5. **Separation:** outputs go to `results/external_2026/` only. App and README numbers stay the 2025 results unless a clearly labelled "external 2026" section is added.
6. **Publication:** only aggregate metrics and LapIds; no 2026 telemetry in git.

## 4. 2026 regulation changes and their possible effect (hypotheses, not results)
Main changes in the 2026 FIA rules, summarised here and **not re-checked against the regulation text in this session**:
- new, smaller and lighter chassis;
- **active aerodynamics** (movable front and rear wing modes) replace DRS;
- power units with a much larger electrical share (about half the power from the electric motor, MGU-H removed);
- sustainable fuel.

Possible effects on the 273 features (**untested**):
- **Speed, throttle and RPM along straights** may change because of energy deployment and harvesting ("clipping" near the end of long straights, lift-and-coast) and active aero. This would affect segment speed, RPM and throttle features at power circuits (Monza, Spa).
- **The layout-driven parts of the fingerprint** may stay similar: where the braking zones are, gear choice in slow corners, the slowest corner speed. They depend on the track, not the car. These features carry much of the SHAP importance (gear ≈ 28 %, braking zones, `speed_min`).
- **Possible outcomes:** anything from near-perfect recognition to systematic confusion between circuits with similar speed profiles. The 2022–2025 results cannot predict which; only the experiment can.
- Channels: the model does not use DRS, so a missing or renamed DRS channel would not matter. A change in the meaning of `Throttle`/`RPM` would.

## 5. What would be needed to run it
- Written permission or a licence from Formula 1 (brandprotection@f1.com), or the instructor's confirmation that a recognised research/educational exception covers the use.
- Then follow §3 exactly and record the result in this file and in `docs/PROJECT_PROGRESS.md`.
