# Study tracker

Merging a PR means the work was built, tested and independently reviewed. It does not mean you have studied it. Tick each item when you can explain it without notes; write down anything you question and it becomes a fix PR.

| Part | Material | Studied | Questions or doubts |
|---|---|---|---|
| Phase 1, session 1 | Concepts and medical basics (guide 5.1, 5.4, 6.1 to 6.5, 8.1, 8.2, 8.6, 9.3, 12.1) | [ ] | |
| Phase 1, session 2 | The five tables (`docs/data_dictionary.md`) | [ ] | |
| Phase 1, session 3 | `validate()` in `schema.py`, with hands-on breaking | [ ] | |
| Phase 1, session 4 | The tests (`tests/test_schema.py` and others) | [ ] | |
| Phase 1, session 5 | DECISIONS.md | [ ] | |
| Step 2a | Disease model design (`docs/design/phase2_disease_model.md`), lock file and CI | [ ] | |
| Step 2b | Members (`phase2b_members.md`) | [ ] | |
| Step 2c | Body model and calibration (`phase2c_body.md`, `calibration_check_2c.txt`) | [ ] | |
| Step 2d | Care layer (`phase2d_care.md`, `care_check_2d.txt`) | [ ] | |
| Step 2e | Raw export, answer key and truth files (`phase2e_export.md`) | [ ] | |
| Step 2f | Realism report, the Phase 2 check (`phase2f_realism.md`, `realism_report_2f.md`) | [ ] | |
| Step 3a | Adapter design: every cleaning rule and drop reason (`docs/design/phase3_adapter.md`) | [ ] | |
| Step 3b | Members, row log, reference tables (`phase3b_members.md`) | [ ] | |
| Step 3c | Lab results: units, duplicates, versions (`phase3c_labs.md`) | [ ] | |
| Step 3d | Kiosk and home BP (`phase3d_vitals.md`) | [ ] | |
| Step 3e | Pharmacy orders (`phase3e_pharmacy.md`) | [ ] | |
| Step 3f | Teleconsults and ICD inference (`phase3f_teleconsults.md`) | [ ] | |
| Step 3g | Full run, the Phase 3 check (`phase3g_full_run.md`, `adapter_run_3g.txt`) | [ ] | |
| Step 4a | Label rules, signed off 14 Oct 2026 (`docs/design/phase4_labels.md`; evidence in `docs/study/label_options_4a.md`) | [ ] | |
| Step 4b | Diabetes labels (`docs/study/phase4b_diabetes_labels.md`; truth report `docs/study/diabetes_labels_4b.md`) | [ ] | |
| Step 4c | Hypertension labels (`docs/study/phase4c_hypertension_labels.md`; truth report `docs/study/hypertension_labels_4c.md`) | [ ] | |
| Step 4d | Final cohorts and flow tables (`docs/study/phase4d_cohorts.md`; report `docs/study/cohorts_4d.md`) | [ ] | |
| Step 4e | Leakage tests, the Phase 4 check (`docs/study/phase4e_leakage_tests.md`) | [ ] | |
| Fix | Label text rules after outside review 3 (`docs/study/fix_label_texts.md`) | [ ] | |
| Step 5a | Feature design, signed off 15 Oct 2026 (`docs/design/phase5_features.md`, section 12 has the questions) | [ ] | |
| Step 5b | The as-of engine (`docs/study/phase5b_asof_engine.md`) | [ ] | |
| Step 5c | The lab features (`docs/study/phase5c_lab_features.md`, `docs/study/features_report.md`) | [ ] | |
| Step 5d | The vitals features (`docs/study/phase5d_vitals_features.md`) | [ ] | |
| Fix | Generator changes after outside review 2 (`docs/study/fix_generator_review_2.md`) | [ ] | |
| Fix | Missing sex in the contract (`docs/study/fix_missing_sex.md`) | [ ] | |
| Fix | Outside review 4 of the Phase 5 features (`docs/study/fix_outside_review_4.md`) | [ ] | |
| Fix | Kiosk readings within 10 minutes are one visit (`docs/study/fix_kiosk_visits.md`) | [ ] | |
| Step 5e | The medication features (`docs/study/phase5e_medication_features.md`) | [ ] | |
| Step 5f | Demographics, diagnosis history and the Phase 5 check (`docs/study/phase5f_history_and_check.md`) | [ ] | |
| Fix | How far a negation reaches (`docs/study/fix_negation_reach.md`) | [ ] | |
| Step 6a | Phase 6 design: the split and the models (`docs/design/phase6_models.md`, section 9 has the questions; evidence in `docs/study/split_options_6a.md`) | [ ] | |
| Step 6a | The member-and-time split, the Phase 6 check (`docs/study/phase6a_split.md`; report `docs/study/splits_6a.md`) | [ ] | |
| Step 6b | Rule baselines on the development folds (`docs/study/phase6b_baselines.md`; report `docs/study/baselines_6b.md`) | [ ] | |
| Step 6c | Logistic regression on the development folds (`docs/study/phase6c_logistic.md`; report `docs/study/logistic_6c.md`) | [ ] | |
| Step 6d | LightGBM and the margin over logistic regression (`docs/study/phase6d_lightgbm.md`; report `docs/study/lightgbm_6d.md`; design note `docs/design/phase6d_lightgbm.md`) | [ ] | |
| Phase 7 design | Evaluation and the one look at the test set (`docs/design/phase7_evaluation.md`, section 10 has the questions; evidence in `docs/study/evaluation_options_7.md`) | [ ] | |
| Step 7a | The evaluation module (`docs/study/phase7a_metrics.md`; report `docs/study/evaluation_dev_7a.md`) | [ ] | |
| Step 7b | The development-side checks and the freeze (`docs/study/phase7b_freeze.md`; reports `docs/study/too_good_dev_7b.md`, `docs/study/freeze_7b.md`; the plan `docs/validation_plan_7.md`) | [ ] | |
| Step 7c | The single look at the test set (`docs/study/phase7c_unlock.md`; report `docs/study/test_report_7c.md`; record `configs/unlock_7c.yaml`) | [ ] | |
| Step 7d | The Phase 7 check on the test side (`docs/study/phase7d_check.md`; report `docs/study/test_check_7d.md`; review samples `docs/study/error_samples_7d.md`) | [ ] | |
| Phase 8 design | Explanations and the model cards (`docs/design/phase8_explanations.md`, section 10 has the questions; evidence in `docs/study/explanation_options_8.md`) | [ ] | |
| Step 8b | Explanations and the Phase 8 check (`docs/study/phase8b_explanations.md`; reports `docs/study/explanations_8b.md`, `docs/study/mismatch_causes_8b.md`) | [ ] | |
| Step 8c | The model cards (`docs/study/phase8c_model_cards.md`; cards `docs/model_card_diabetes.md`, `docs/model_card_hypertension.md`) | [ ] | |

Each study note ends with questions to test yourself.

**Decisions still waiting for you** (design section 12): member count; whether short steroid courses temporarily raise glucose; the low-confidence assumptions.
