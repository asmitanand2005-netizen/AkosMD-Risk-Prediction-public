# Feature report (seed 42, 20,000 members, gap 0 days)

Written by `scripts/make_features.py`; every number comes from code. No label is read (design rule 10).
Catalogue version 1, hash `0d2aecd3646c`.

## Diabetes

25,725 index dates; 32 features and 17 missing indicators, 49 candidate predictors in all.

| Feature | Share missing | Min | Median | Max |
|---|---|---|---|---|
| lab_hba1c_last | 0.0266 | 3.90 | 5.40 | 6.45 |
| lab_hba1c_slope_year | 0.5679 | -1.11 | 0.00 | 1.08 |
| lab_hba1c_max | 0.0266 | 3.90 | 5.50 | 6.70 |
| lab_fpg_last | 0.0179 | 55.00 | 97.00 | 125.00 |
| lab_fpg_slope_year | 0.5513 | -32.31 | 0.50 | 40.21 |
| lab_fpg_max | 0.0179 | 55.00 | 99.00 | 139.00 |
| lab_fpg_sd | 0.9053 | 0.00 | 5.56 | 19.40 |
| lab_prediabetic_last | 0.0000 | 0.00 | 0.00 | 1.00 |
| lab_diabetic_ever | 0.0000 | 0.00 | 0.00 | 1.00 |
| lab_glucose_tests_n | 0.0000 | 0.00 | 0.00 | 9.00 |
| lab_days_between_glucose_tests | 0.4761 | 157.00 | 368.00 | 1,161.00 |
| lab_egfr_last | 0.1541 | 51.84 | 109.09 | 146.49 |
| lab_chol_last | 0.0862 | 51.00 | 185.00 | 343.00 |
| kiosk_sbp_last | 0.0042 | 70.00 | 123.00 | 183.00 |
| kiosk_dbp_last | 0.0042 | 41.00 | 79.00 | 122.00 |
| kiosk_visits_n | 0.0000 | 0.00 | 2.00 | 13.00 |
| kiosk_bmi_last | 0.0523 | 12.50 | 24.25 | 39.80 |
| kiosk_weight_change_365 | 0.5203 | -4.80 | 0.50 | 6.40 |
| rx_bp_treated | 0.0000 | 0.00 | 0.00 | 1.00 |
| rx_statin | 0.0000 | 0.00 | 0.00 | 1.00 |
| rx_glucose_raising_n | 0.0000 | 0.00 | 0.00 | 11.00 |
| rx_classes_n | 0.0000 | 0.00 | 1.00 | 7.00 |
| demo_age | 0.0000 | 21.00 | 30.00 | 62.00 |
| demo_male | 0.0049 | 0.00 | 1.00 | 1.00 |
| demo_fam_hx_diabetes | 0.0811 | 0.00 | 0.00 | 1.00 |
| demo_observable_days | 0.0000 | 21.55 | 518.17 | 1,336.28 |
| dx_prediabetes | 0.0000 | 0.00 | 0.00 | 1.00 |
| dx_hypertension | 0.0000 | 0.00 | 0.00 | 1.00 |
| dx_pcos | 0.0000 | 0.00 | 0.00 | 1.00 |
| dx_gdm_history | 0.0000 | 0.00 | 0.00 | 0.00 |
| dx_steroid_dm_history | 0.0000 | 0.00 | 0.00 | 0.00 |
| dx_consults_n | 0.0000 | 0.00 | 1.00 | 14.00 |

## Hypertension

5,556 index dates; 39 features and 25 missing indicators, 64 candidate predictors in all.

| Feature | Share missing | Min | Median | Max |
|---|---|---|---|---|
| lab_hba1c_last | 0.2167 | 4.10 | 5.50 | 12.90 |
| lab_egfr_last | 0.3668 | 57.53 | 105.72 | 139.97 |
| lab_chol_last | 0.2882 | 52.00 | 188.00 | 329.00 |
| kiosk_visits_n | 0.0000 | 1.00 | 7.00 | 15.00 |
| kiosk_bmi_last | 0.0022 | 12.74 | 26.22 | 40.33 |
| kiosk_weight_change_365 | 0.0922 | -4.20 | 0.50 | 6.00 |
| kiosk_sbp_index | 0.0000 | 90.00 | 125.00 | 139.00 |
| kiosk_dbp_index | 0.0000 | 54.00 | 82.00 | 89.00 |
| kiosk_sbp_mean_90 | 0.0000 | 95.50 | 127.00 | 139.67 |
| kiosk_dbp_mean_90 | 0.0000 | 54.00 | 82.50 | 89.80 |
| kiosk_sbp_max_365 | 0.0000 | 104.00 | 143.00 | 178.00 |
| kiosk_sbp_sd_365 | 0.0302 | 1.00 | 8.76 | 26.16 |
| kiosk_sbp_slope_year | 0.0419 | -133.18 | -9.16 | 72.29 |
| kiosk_days_since_prev | 0.0086 | 0.01 | 55.87 | 439.76 |
| kiosk_pulse_last | 0.0000 | 45.00 | 77.00 | 105.00 |
| home_has_data_90 | 0.0000 | 0.00 | 1.00 | 1.00 |
| home_sessions_n_30 | 0.0000 | 0.00 | 1.00 | 63.00 |
| home_days_measured_30 | 0.0000 | 0.00 | 1.00 | 27.00 |
| home_sbp_mean_30 | 0.5693 | 94.29 | 119.17 | 146.67 |
| home_dbp_mean_30 | 0.5693 | 58.44 | 78.00 | 94.75 |
| home_sbp_sd_30 | 0.5693 | 0.00 | 7.23 | 22.34 |
| home_share_high_30 | 0.5693 | 0.00 | 0.14 | 1.00 |
| home_morning_evening_sbp_90 | 0.5180 | -17.67 | 4.04 | 25.10 |
| home_days_since_last | 0.4725 | 0.01 | 3.17 | 305.61 |
| home_manual_share_90 | 0.4129 | 0.00 | 0.00 | 1.00 |
| rx_statin | 0.0000 | 0.00 | 0.00 | 1.00 |
| rx_bp_classes_180 | 0.0000 | 1.00 | 1.00 | 2.00 |
| rx_bp_days_since_last | 0.0000 | 0.02 | 29.02 | 179.82 |
| rx_bp_blocks_dispensed_180 | 0.0000 | 1.00 | 2.00 | 6.00 |
| rx_bp_new_start_180 | 0.0000 | 0.00 | 0.00 | 1.00 |
| rx_bp_class_added_180 | 0.3531 | 0.00 | 0.00 | 1.00 |
| rx_nsaid_n | 0.0000 | 0.00 | 0.00 | 3.00 |
| rx_glucose_lowering | 0.0000 | 0.00 | 0.00 | 1.00 |
| demo_age | 0.0000 | 22.00 | 34.00 | 63.00 |
| demo_male | 0.0018 | 0.00 | 1.00 | 1.00 |
| demo_fam_hx_hypertension | 0.0711 | 0.00 | 0.00 | 1.00 |
| demo_observable_days | 0.0000 | 10.54 | 858.66 | 1,548.65 |
| dx_diabetes | 0.0000 | 0.00 | 0.00 | 1.00 |
| dx_consults_n | 0.0000 | 0.00 | 2.00 | 12.00 |
