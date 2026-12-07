# TRACK DNA — Likely Discussion Questions (with answers from our results)

## Problem and data

**1. Why is this a useful problem if the circuit is usually known?**
Telemetry exports often lose or mix up metadata (renamed files, merged archives, simulator data). The project also tests a general idea: can a model recognise a *place* only from *how* the car was driven? The XAI part shows which parts of a lap make each circuit unique.

**2. Why did you not use FastF1 directly?**
Since FastF1 3.10 the official live-timing archive needs an F1 account (anonymous requests got HTTP 401). The TracingInsights GitHub archive stores the same FastF1-processed data publicly. The download is scripted and logged (`src/collect_data.py`, `data/raw/collection_log.csv`).

**3. Why only qualifying laps?**
They are full-attack laps with free air, so they are comparable. Race laps depend on traffic, fuel load and tyre management. Practice laps were added only by the rule fixed in advance (wet qualifying at Silverstone 2022 and Spa 2024).

**4. Isn't adding practice laps for two events a bias?**
They pass exactly the same rules (dry, green flag, ≤ 107 %). Without them, a model trained on 2022 never sees Silverstone and the 2024 validation has no Spa. The rule depends only on lap counts, not on model results, and was not needed for the 2025 test season.

**5. How much data did you remove and why?**
9,917 → 2,519 laps. The biggest filters: pit in/out laps (5,188), no lap time (3,013), and the 107 % rule (cool-down laps). Two laps were lost because their telemetry file was missing.

## Features and leakage

**6. How do you make sure the model cannot just read the circuit name?**
X contains only the 273 features from `extract_features()`. A schema check asserts that no metadata column is in X. Absolute distance is removed by converting to relative distance (0–1), so lap length (Spa 7 km vs Monaco 3.3 km) is not available.

**7. Couldn't speed indirectly reveal the lap length?**
Partly: a slow average speed points to Monaco. That is real driving behaviour, not leakage. The EDA shows that whole-lap statistics alone are not enough (depth-3 tree on statistics: 0.689 test accuracy).

**8. Why 50 segments? Why also compare 20?**
More segments keep more detail about corner positions; fewer are more robust to small alignment shifts. We compared both: 2024 average macro F1 0.9988 (20) vs 0.9992 (50), and combined (stats + 50) had the best season-CV (0.9926), so it was selected.

**9. Your features are highly correlated (VIF up to 607). Is that a problem?**
Not for prediction with KNN or trees, because they do not estimate coefficients. It matters for interpretation: correlated features share importance, so we read SHAP by signal or segment group rather than over-interpreting one feature.

## Validation

**10. Why not a random train/test split?**
Laps from the same session are near copies of each other. A random split would put them in both train and test and overestimate performance. We split by season; no session is in two partitions (checked).

**11. Why only 2 CV folds?**
Groups are seasons, and only 2022 and 2023 are in the training period, so leave-one-season-out gives 2 folds. Each fold is a much harder and more honest test than 5 random folds. We measured this on the same laps: 5 random folds give the Decision Tree 0.9992 accuracy, while season folds give 0.9794 (Academic Appendix §4.2). Before testing, we also ran 3-fold season CV on 2022–2024 (1.0 in all folds). The drawback is that a mean ± SD from 2 folds is very rough (Appendix §8).

**12. When did you look at the 2025 data?**
The 2025 laps were excluded from the EDA, feature selection and tuning. We first saw test results after the model was locked (first official run). A second run, after adding diagnostic checks, gave identical results. Honest note: earlier, one automated development run executed the test cell by accident. The guard that should stop development runs before Section 3.6 had not been installed, because the shell command that should have added it had aborted. The cell computed predictions in memory, the run crashed in the next cell (ROC plot), and the command printed only error lines. Nothing was saved or seen, and the grids, features and selection rule are identical before and after. Full timeline: `docs/FINAL_AUDIT.md` §3.

## Models and tuning

**13. Why these three models?**
They are required by the course, and they represent three different ideas: distance-based (KNN), a single interpretable rule set (Decision Tree) and an ensemble (Random Forest).

**14. Why did you choose the *default* Random Forest if tuning was done?**
All 32 RF grid candidates reached 1.000 CV macro F1, and tuned KNN also reached 1.000. The rule fixed in advance prefers the default version in a tie (fewer choices fitted to the data). Tuning cannot improve a score that is already at the ceiling of our validation.

**15. Which model was weakest and why?**
The single Decision Tree: season-CV 0.979 (default) / 0.992 (tuned), 2024 macro F1 0.998 / 0.994. One tree uses only a few features (depth 5, 6 leaves), so one unusual segment value can send a lap down the wrong branch. The forest averages 100 trees and is more stable.

**16. Why does KNN need scaling and the trees do not?**
KNN uses distances; RPM (≈ 10,000) would dominate gear (1–8). Trees compare one feature with a threshold, which does not depend on the scale.

**17. Is training accuracy 1.0 overfitting?**
Training accuracy alone cannot tell. Fully grown trees memorise training laps. Overfitting means the score on *new* data drops. Ours stays at 1.0 on new seasons (CV, 2024, 2025), so the learned patterns generalise.

## Evaluation

**18. 100 % accuracy — isn't that suspicious?**
Yes, so we checked: 0 shared sessions, 0 identical feature rows, test laps are further from their nearest training lap than training laps are from each other, and training on shuffled labels gives chance accuracy (0.166). Baselines are far lower (0.142 most-frequent, 0.689 depth-3 tree on statistics). The task is easy for a good representation because each circuit has a fixed, unique corner sequence, and our six circuits are very different.

**19. Does 620/620 mean the model is never wrong?**
No. The lap-level 95 % Clopper-Pearson interval is [0.994, 1.000], but it assumes 620 independent laps. They are not independent: a driver's laps in one session are near-identical, and all test laps come from 7 sessions. Counting 140 driver-sessions gives a lower bound of 0.974, counting 7 sessions only 0.59. So we observed no error on a whole new season, but we cannot claim an error rate below 0.6 %. And the result only applies to these six circuits and to dry, qualifying-style laps.

**20. Why macro F1 and not only accuracy?**
Classes are mildly imbalanced (ratio 1.99). Macro F1 gives every circuit equal weight, so a weak small class would show up.

**21. What would make it fail?**
A seventh circuit (it would be forced into one of the six; there is no "unknown" class), a part-lap that passes the checks, a track layout change, very different car types, or a lap that is not a push lap (safety car). Telemetry alone cannot prove that a lap is complete. The app checks the length (3.0–7.5 km), that `Distance` starts at the line, and that speed/gear at the end match the start. This catches many part-laps, but a part-lap that starts and ends on similar straights can pass.

**22. How confident is the model?**
619 of 620 test laps have a top score > 0.9; the lowest is 0.90 (Suzuka lap, runner-up Silverstone). The least confident laps are Spa/Suzuka vs Silverstone — fast, flowing circuits with similar speed profiles.

**23. Are the scores probabilities?**
No. They are the share of the 100 trees voting for each circuit. They are not calibrated, and the app says so.

## Explainability

**24. What does SHAP tell you?**
Global: speed (≈ 36 %) and gear (≈ 28 %) per segment matter most, then throttle (≈ 15 %). The most important features are speeds and gears at specific places, e.g. segment 10 mean speed and the lap's minimum speed (Monaco's hairpin is very slow). Local: for a Monaco lap, the small share of the lap above 250 km/h and very slow, heavy-braking segments near the end of the lap (41–45) push the Monaco score up.

**25. Does it match F1 knowledge?**
Largely yes. The on-track SHAP maps point at well-known places: for Spa the La Source hairpin right after the start line (segment 3, the only lap that starts with heavy braking) and the final chicane (segment 49); for Suzuka the slow final chicane (segment 47); for Monaco the hairpin (segments 17–19, ≈ 50 km/h, the slowest corner of all six circuits) and segment 41; for Monza the long full-throttle straights (segments 3, 9, 22). So the model uses a handful of positions where layouts differ, not the whole lap. These are associations used by the model, not causes.

**26. Limitations of SHAP here?**
It explains the model, not cause and effect. With correlated features the credit is split between them, so "segment 10 speed" vs "segment 10 gear" should be read together. TreeExplainer is exact for our forest, and we verified additivity.

**27. Did impurity importance agree?**
13 of the top 15 features are the same for the built-in impurity importance and SHAP.

## App and engineering

**28. How do you guarantee the app computes the same features as training?**
Both call `features.extract_features()` with the configuration stored in the saved artifact, and `predict_lap()` checks that the feature names and order match. A test checks that the saved sample laps give the notebook's predictions.

**29. What happens if a user uploads a bad file?**
`validate_lap` and `check_lap_completeness` raise `LapValidationError` with a clear message (missing columns, text values, out-of-range values, too short/long lap, gaps, distance not starting at the line, end not matching the start). This was tested in pytest and in a real browser (missing columns, half lap, binary file, two kinds of part-lap).

**30. What would you do next?**
Add more circuits and an "unknown circuit" option (e.g. a distance threshold to the nearest known lap), test on race laps and on simulator data, add a minimum-coverage check that does not depend on the lap length, and calibrate the scores if they are to be read as probabilities.

**31. The wet laps were all recognised. Does that prove the model works in the rain?**
No. The 431 wet laps come from only two circuits (Silverstone, Spa) and from 2022–2024 events whose dry laps are in the final model's training data: same weekends, drivers and cars. It shows that braking points and corners stay at the same positions in the rain, but it is not an independent test of wet-weather performance.

**32. Why didn't you change the new completeness thresholds when one real 2025 lap failed them?**
The thresholds were set on 2022–2024 laps only. Adjusting them after seeing a 2025 lap would mean tuning on test data. We report the false rejection (1 of 620 laps) instead. The check runs only in the app and is not part of the evaluated pipeline.

**33. Logistic Regression is also perfect on your development data. Why didn't you use it?**
Three reasons. (1) The course requires KNN, Decision Tree and Random Forest. (2) Logistic Regression and the Random Forest are tied at 1.000 on development data, so the data cannot say which is better. (3) The final model was locked before the 2025 test, and switching now would be choosing after seeing the test. The finding is still useful: LR is perfect only with the Circuit DNA segments. With the 23 whole-lap statistics it makes 6 errors on 2024. So the representation makes the circuits almost linearly separable (Academic Appendix §9).

**34. Why is the Decision Tree the weakest model?**
Its out-of-fold errors show it (Appendix §6). 18 of its 21 errors are 2023 Spa laps called Suzuka. The tree trained on 2022 separated the two circuits with one threshold (`segment_30_mean_speed ≤ 285.25 km/h`) that had a margin of only 0.08 km/h in 2022. In 2023, 35 % of Spa laps fell below it. This is variance, not too much depth: the tree already has only 6 leaves. A Random Forest averages many trees with different thresholds and makes 0 errors.

**35. Did tuning help?**
Hardly, because most candidates tie at the ceiling (14/24 KNN, 16/32 DT, 32/32 RF). For the Decision Tree, the CV-best setting (entropy) was even worse on 2024 (4 errors vs 1). With only 2 folds, tuning results are noisy, so our selection rule prefers the default when scores tie.

## Data integrity (added 2026-12-07)

**36. Did you use any dummy, synthetic or fake data?**
Not in the ML system. Every training, validation and test lap, every demo lap and every chart comes from real F1 telemetry or is calculated from it. A repository-wide audit (`docs/REAL_DATA_AUDIT.md`) found one artificial item: a generated sine-wave lap used only by the unit tests. We replaced it with two real recorded laps. The "Dummy" rows in our results are scikit-learn's `DummyClassifier` baselines, evaluated on the real test laps; the app now calls them "Majority-class" and "Random-guess" baselines.

**37. How can you prove your data is real?**
We downloaded all 2,519 laps used by the model again from the original TracingInsights archive. Every one matches our raw files, and we store the SHA-256 checksum of each original file. Recomputing the features from that raw telemetry reproduces our processed table exactly. The manifest (`results/provenance/dataset_manifest.csv.gz`) gives the source URL of each of the 9,917 raw laps. Limit: this proves our files equal the archive, not that the unofficial archive equals the official F1 feed.

**38. What does your model do with a lap from another circuit?**
It still answers with one of the six. We tried a real 2024 Austrian GP qualifying lap: the answer was "Silverstone" with score 0.46. That is far below the lowest score on the 620 test laps (0.90), but we did not build or test a threshold, so we do not claim the score can detect unknown circuits. The app says this on the demo page and the Limitations page.

**39. Was the 2025 test set really used only once?**
Not strictly, and we disclose it. The test cell ran once by accident, with no output seen; then came the official run, and one re-run after adding text gave identical results (FINAL_AUDIT §3). On 2026-12-07 we re-ran the saved model on the same laps to reproduce the numbers. All model choices were locked before any test result was seen, and nothing was changed afterwards. Our requirements checklist marks this item PARTIAL instead of PASS.

**40. Is 100 % too good to be true?**
We checked it: no shared sessions or duplicate laps between development and test; test laps are not near-copies of training laps; shuffled labels give chance accuracy (0.166); the result reproduces from the saved model. It is plausible because each circuit has a fixed sequence of corners, and the 250 segment features capture where on the lap the car brakes and accelerates. With only whole-lap statistics, a depth-3 tree reaches 0.689. But 100 % on 620 laps from 7 sessions does not mean the model is never wrong. It covers six circuits, 2022–2025 cars and dry qualifying-type laps.

**41. Which course requirements are not fully met?**
Our checklist (71 rows) has 64 PASS, 2 PARTIAL and 1 UNVERIFIED; the other 4 rows do not apply. The PARTIAL items are: the test was evaluated more than once (Q39), and input validation cannot detect an unknown circuit (Q38). The UNVERIFIED item is the short demo video, which we must record ourselves.

**42. Are you allowed to use and publish this data?**
Not clearly, and we say so. The TracingInsights archive is MIT/Apache-2.0-licensed and says academic use is welcome, but it states that it does not own the data. Formula 1, the rights holder, says its timing data is protected by copyright and database rights, reserves text and data mining and use with AI technology without an express licence, and excludes public postings from educational use. We have no F1 licence, yet our public repository and app contain a few recorded laps and derived features. We documented this with sources (`docs/DATASET_PROVENANCE.md` §6) and left the decision to our instructor and the rights holder (brandprotection@f1.com). For the same reason we did not download 2026 data for an external test.

**43. Why did you not test on the 2026 season?**
2026 qualifying data for all six circuits exists in the archive, and we prepared and froze a protocol for it. We did not download it because Formula 1's terms reserve data mining and AI use, and our own rule was to run it only if its use was permitted. So generalisation to the 2026 cars (new chassis, active aerodynamics, about 50/50 combustion/electric power) is untested and remains a limitation (`docs/EXTERNAL_VALIDATION_2026.md`).
