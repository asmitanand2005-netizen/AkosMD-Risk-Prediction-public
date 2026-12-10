# Phase 2 design: the hidden disease model

**Step 2a. Status: draft for review, revision 2. No generator code is written until this is approved.**

This document decides how the synthetic generator creates members, how their blood sugar and blood pressure change over time, and how the wellness programme "sees" them. Every number has a source and a confidence rating, or is marked **assumption** so it is clear which numbers rest on judgement. Numbers derived by calculation come from `scripts/estimate_sample_size.py`, not from hand arithmetic. Step 2f (the realism report) checks that the generated data lands inside the targets in section 10.

**What changed in revision 2.** An independent review found that the first draft's "onset first" diabetes model leaked the future (the HbA1c path was drawn to fit a pre-chosen onset date, so two check-ups almost revealed the answer), contradicted how members were classed at joining, set two incidence targets that could not both be met, and under-sized the data. This revision replaces it with a forward model (section 5), derives the targets and the member count in code, defines the hypertension task's observation, and adds the missing decisions. Earlier wording is not kept; the review is summarised in DECISIONS.md.

## 1. Why the generator exists and what "good" means

Real AkosMD data is not here yet. The generator lets us build and test the whole pipeline now, on data that:

1. **looks like AkosMD's raw exports** (same files, same mess), so the adapter is real practice;
2. **behaves like Indian corporate employees** (rates and value ranges match published Indian figures);
3. **has a known truth.** We know every member's real blood sugar, blood pressure and onset dates, so later we can measure how good our labels and models really are. With real data, that truth is never available.

Point 3 also gives us an **oracle**. At any prediction date we know each member's full hidden state, so we can compute the true probability of the outcome within the horizon by simulating many possible futures from that state. Ranking members by that true probability gives the **oracle AUROC**: the best any model could possibly do. Our models see only noisy, partial measurements, so they must score below it. A model at or above the oracle is leaking (rule 5).

## 2. The three layers

```
1. BODY (hidden truth)      each member's blood sugar, BP and BMI over time,
                            onset dates, true medicine-taking
        │                   → written only to _truth.csv, never a model input
        ▼
2. CARE (what happens)      check-ups, kiosk visits, home BP, teleconsults,
                            diagnoses, prescriptions, refills, leaving the job
        │
        ▼
3. EXPORT (how it's written)  file formats, test-name variants, units,
                              duplicates, cuff errors, delays   (step 2e)
```

The body layer changes only through biology and treatment. The care layer sees the body only through noisy measurements. Models only ever get layer 3.

**Every random draw has its own named stream**, identified by layer and purpose (for example "population, age" or "body, glycaemia") and derived from the one seed in the config (`synth/rng.py`). Changing how messy the export is cannot change anyone's body or care; adding a new attribute cannot re-roll existing ones; and changing the number of members leaves existing members unchanged. The care layer is the one exception: each member's care comes from one stream of their own, drawn in the order events happen, so an added, removed or reordered care draw re-rolls that member's later care draws (never another member's, and never the body or the export). Same seed and config always give identical files (rule 4), and golden-value tests catch any accidental change, such as a numpy upgrade altering the random numbers (`tests/synth/test_golden.py` pins checksums of the body, care and export for 300 members, compared when the installed versions are the locked ones, and checks that no two stream names share a CRC32).

## 3. Time window and size

- **Window:** 00:00 on 1 Jan 2022 to 23:59:59 on 30 Sep 2026, **Indian time** (in `configs/synthetic.yaml`), stored in UTC like every timestamp. 70% of members join in the first 60 days; the rest join spread over the next two years (staggered enrolment).
- **History before joining:** every member's body is simulated from age 18 (section 5.1), so their state on joining reflects real past years we do not observe.
- **Size: needs your decision (section 12).** `scripts/estimate_sample_size.py` simulates joining, leaving, check-up attendance and the 12-month horizon. With the HbA1c-based incidence targets in section 10 (4.5 to 11.8 per 1000 person-years for members without diabetes), 20,000 members give only about 43 to 130 diabetes events. Reaching 500 development events needs about **194,000 members** at the middle of the range (129,000 at the high end, 388,000 at the low end). Hypertension needs far fewer. The config uses 20,000 while building; the real counts are recomputed from the generated data in step 2f.
- **Why so many?** With annual check-ups and a 12-month horizon, the next check-up falls just outside the window about half the time, and 30% of check-ups are skipped. So most new cases are not caught inside the window that would label them. Real AkosMD data will behave the same way; this matters for Phase 4 (section 12).

## 4. Population (who the members are)

Employees only in version 1. Family members are left for later because they have different age ranges and less data.

| Parameter | Value | Source | Confidence |
|---|---|---|---|
| Share of women | 35% | NASSCOM via Tamil Nadu SDG indicators (IT/ITeS 2019 to 2020) | medium; other sectors likely fewer women |
| Age at joining | 21 + Gamma(shape 2.5, scale 4): mean 31.0, median 29.7, 51.9% aged 30 or under; values above 60 are redrawn | Infosys 50.7% and TCS 47.7% of staff aged 30 or under (company filings, press) | low; IT only, single firms |
| Height | men 165 cm (SD 7), women 152.5 cm (SD 6) | **assumption**, close to NCD-RisC figures seen only in press coverage | low; only affects weight in kg, not risk |
| BMI at joining | mean 24.0, SD 4.0, values outside 13 to 50 redrawn | mean: ICMR-INDIAB-17 urban adults. SD: **assumption**, chosen because mean 24 with SD 4 puts 40.1% at BMI 25 or more, matching INDIAB's urban 39.6%. Floor 13: **assumption**; a floor of 15 would cut off enough of the low tail to raise the mean to 24.13 | high (mean), medium (SD) |
| BMI change after joining | each member's own +0.25 kg/m² per year on average, SD 0.35 | **assumption** (from draft) | low |
| BMI before joining | an average rise of 0.2 kg/m² per year, the same for everyone, back to age 20 | **assumption**. Needed because the body layer starts at age 20; projecting each member's own slope backwards gave impossible values (13.6% below BMI 15, down to minus 28.7, found in the step 2b review) | low |
| Family history of diabetes | 30% | **assumption**; no urban or workplace figure found | low |
| Family history of hypertension | 35% | **assumption** | low |
| Leaving the company | 15% per year, recorded in `members.left_at` | Aon all-India 17.7% (2024); TCS 12 to 13%, Infosys 13 to 14% (FY25) | medium |
| Client and city | as in `configs/synthetic.yaml` | design choice | not applicable |

**Leaving is unrelated to health in version 1** (non-informative censoring), so it is drawn with the other fixed facts in the population step rather than in the care layer. A later version can make sicker members more likely to leave, to test the correction methods in guide 3.6. **One membership spell per member**: someone who leaves never rejoins (a known limitation).

## 5. Diabetes model: a forward process

### 5.1 How it works

Each member has a hidden **glycaemia** value G (on the HbA1c scale, in %) that moves through time:

```
G(age) = personal trend(age) + slow fluctuation(age)
```

- **Personal level and slow drift:** the trend starts at a personal level at age 18 (drawn with mean 5.325% and SD 0.39, redrawn if outside 4.2% to 5.9% so no teenager starts near diabetes) and drifts up slowly for everyone (0.008 points a year). Some people sit stably in the prediabetes range for years, which on its own carries little risk.
- **Decline:** at a random moment a "decline" may start, standing for falling insulin secretion. Each month there is a small chance it starts; family history, BMI, age and sex raise that chance, and it varies between people. While a decline runs, the trend climbs at a personal speed (median about 0.31 points a year, widely spread). A decline can also stop at a random moment (a stopping rate of 0.29 a year, about a 25% chance in any year), leaving the person stuck at a higher level. This matches the best-known picture of what happens before type 2 diabetes: glucose flat for years, then a sharp rise before diagnosis (Whitehall II, Tabak 2009). Nothing chooses an onset date in advance.
- **Fluctuation, two parts:** a slow wander pulled back over about 1.5 years, and a fast month-to-month wander pulled back over about 4 months (diet, weight, illness, stress). Both are Ornstein-Uhlenbeck processes.
- **Fasting glucose** follows from glycaemia with a personal offset (section 5.3).
- **Onset of diabetes:** the first month the 3-month average HbA1c reaches 6.5% **or** the 3-month average fasting glucose reaches 126 mg/dL, the either-or rule doctors use. Onset dates are the start of that month.

**Why a decline and not a steady speed-up.** Revision 2 first used a personal trend that sped up once it entered the prediabetes range. Calibration showed it could not work: almost nobody with normal blood sugar could reach diabetes within a few years (0.9 per 1000 a year, against about 4 in Indian data), while prediabetes progressed far too fast. Real people with normal HbA1c do develop diabetes within a few years, because declines can start from any level.

The body is simulated **from age 18 for every member** (burn-in). Everyone is at least 21 when joining and joins at most two years into the window, so this covers every month of the window. The member's state on joining (normal, prediabetes or diabetes) uses the same 3-month yardstick as onset, including months before the window. Each calendar month's random shocks have their own named stream, so no member's path depends on any other member.

**Measured like the studies (step 2c).** Every realism target comes from studies that measured people with one test per visit at a central lab. So `synth/body_metrics.py` runs a "simulated study" on the hidden bodies: a baseline HbA1c, fasting glucose and blood pressure in the joining month, a follow-up HbA1c and fasting glucose every 12 months while enrolled, diabetes when a measured HbA1c reaches 6.5% or a measured FPG reaches 126, groups by the measured baseline HbA1c. The study uses single-lab test variation (`measurement.study` in the config): 2% for HbA1c, 5.7% for fasting glucose, 5.5 mmHg for blood pressure. AkosMD's own lab results in step 2d will add real-world lab-to-lab variation separately. The hidden-truth numbers are reported alongside for information.

**Calibration (step 2c).** `scripts/calibrate_body.py` tunes the starting level and spread, the decline chance, speed and stopping, both wanders, the fasting-glucose offset, the family history effect and the blood pressure trend towards all of section 10's targets at once, with a small pull towards the middle of each range. The BMI effect (0.5) and age effect (0.34, about x 1.4 per decade as assumed) are set by hand (section 12). `scripts/check_body_calibration.py` re-checks the result on four seeds; its saved output, `docs/study/calibration_check_2c.txt`, is the source of every number below.

**Risk factor strengths on the hidden truth** (true onsets, 40,000 members, four seeds):

| Effect on the yearly diabetes rate | Achieved | Evidence | Confidence |
|---|---|---|---|
| Prediabetes vs normal, measured study-style | x 8.4 to x 10.0 | Cochrane review HR 5.55 for HbA1c 5.7% to 6.4% (Richter 2018); Toranomon HR 6.0 (Heianza 2011); steeper in the upper half of the band (Kawahara 2015) | medium |
| Family history | x 2.2 to x 2.7 | LASI odds ratio 2.47 for prevalence (adults 45+) | low |
| BMI 28 or more vs below 23 | x 1.9 to x 2.6 | **assumption** (about x 1.5 per 5 kg/m²) | low |
| Age 40 or more vs below 30 | x 1.8 to x 2.0 | **assumption** (about x 1.4 per decade) | low |

### 5.2 Values over time

- **Starting level:** calibrated (section 5.1). The measured mean HbA1c of members without diabetes is about 5.39%, between ICMR-INDIAB-12's 5.16% at ages 20 to 29 and CURES's 5.5% in older adults. **Known gap:** among members who stay normal, HbA1c rises about 0.04 to 0.05 points per decade with age, against 0.08 in INDIAB-12 (high confidence). Small, not a target, recorded rather than hidden.
- **After onset without treatment:** keeps rising along the trend, **capped at 14%** (**assumption**: untreated HbA1c above that is rare and comes with symptoms that lead to diagnosis).
- **Treatment:** metformin lowers G by 1.12 points, ramping in over about 90 days (Hirst 2012 meta-analysis, high confidence). Adding a sulfonylurea lowers it by up to 1.62 points more (Hirst 2013). Effects scale with how much medicine is actually taken.
- **Measured HbA1c** = true G times (1 + random variation). In the simulated study (one central lab, like the cohorts): 2%, from biological variation 1.2% (EFLM, Ricos 2020) to 1.7% (Gough 2023) plus within-lab variation under 1.5% (NGSP goal). AkosMD's members use several partner labs, so step 2d adds lab-to-lab variation (2.6% to 3.0% across labs, CAP 2024 survey; about 3.4% in total). Larger published CVs in diabetes (8.3%) include real change over time, which our trend already models, so they are not added on top.

### 5.3 Fasting glucose from glycaemia

No Indian equation turning HbA1c into fasting plasma glucose was found. We use:

```
true FPG = max(65, 126 + 28.7 × (G − 6.4) + personal offset (SD 4.45 mg/dL, fixed per member))
measured FPG = true FPG × (1 + 5.7% random variation)
```

- **Anchor:** in CURES, HbA1c 6.4% best matched FPG 126 mg/dL (Mohan 2010, medium confidence).
- **Slope:** 28.7 mg/dL per point, from the international ADAG study (for average glucose, used here as an **assumption** for fasting glucose).
- **Personal offset (calibrated, 4.45 mg/dL):** some people run high on fasting glucose and others high on HbA1c, so the two tests sometimes disagree, as they do in real life. This keeps FPG from being a copy of HbA1c.
- **Floor (assumption):** true fasting glucose never below 65 mg/dL; the straight line would otherwise give implausibly low values for people with very low HbA1c.
- **Test variation:** 5.7% for one test in one lab, the measured test-retest variation in NHANES (Selvin 2007); EFLM biological variation 5.0% plus lab variation up to 2.4% (Sacks 2023 guideline) agree.
- **Both formulas are shared code** (`fpg_from_glycaemia` and `dbp_from_sbp` in `synth/body.py`), so the care layer applies exactly the same rules to treated values.
- **Sanity check:** at INDIAB's urban mean HbA1c of 5.8%, the formula gives 108.8 mg/dL, close to INDIAB's urban mean FPG of 105.

### 5.4 How diabetes gets diagnosed

Nobody "knows" about onset until data shows it:

- **At a check-up**, HbA1c 6.5% or more, or FPG 126 or more, leads a doctor to follow up in a teleconsult with 72% probability, within 2 to 40 days (draft, **assumption**). Otherwise it waits for the next abnormal test.
- **Other testing routes:**
  - prediabetes found at a check-up prompts a repeat test in 3 to 6 months with 30% probability (**assumption**);
  - very high glucose (G above 9%) causes symptoms that lead to a teleconsult and test with 10% probability per month (**assumption**).
- **At diagnosis**, metformin starts with 85% probability (draft, **assumption**). A later HbA1c of 7.5% or more adds a second drug with 50% probability.
- **Known diabetes at joining** appears as an early teleconsult with text such as "k/c/o T2DM on OHA" and an ongoing metformin refill. One in four teleconsults lacks an ICD code, so some prevalent cases will look new unless Phase 4 looks back for earlier evidence. This is deliberate realism, and the truth file marks every prevalent case.
- **Metformin without diabetes:** a small share of members with prediabetes (5%, and women more often, standing in for PCOS) receive metformin (**assumption**). This tests the guide's label rule, which must not count metformin alone as diabetes.

The observed diagnosis date is always later than the true onset date, sometimes by more than a year. Phase 4's labels are measured against the truth through this gap.

## 6. Hypertension model

### 6.1 Blood pressure over time

Built the same way as glycaemia: a forward process from age 18.

```
true SBP(age) = personal trend(age) + slow fluctuation(age) − medicine effect × medicine currently taken
true DBP      = 0.6 × SBP + personal offset
```

| Parameter | Value | Source | Confidence |
|---|---|---|---|
| Mean SBP and DBP | calibrated to the hypertension target; gives about 122/78 at joining. That is below ICMR-INDIAB-17's urban 129/82 because our members are much younger than INDIAB's adults aged 20 and over | INDIAB-17 urban means as an upper reference | high for the reference; age pattern is an **assumption** |
| Effects on the trend | age, male sex, BMI and family history raise it; strengths tuned to the targets | INDIAB: men 38.7% vs women 32.6% hypertensive; the strengths themselves are **assumptions** | low |
| One drug, standard dose | −9.1 mmHg SBP, plus 1 mmHg more per 10 mmHg higher starting SBP | Law 2003 meta-analysis, 354 trials | high |
| Second drug | effect adds to the first | Law 2003 | high |

**Hypertension** means the 3-month average reaches 140/90, or the member is on treatment.

### 6.2 Awareness, treatment and control at joining

From NFHS-5 (Varghese 2023, high confidence): 36.9% of people with hypertension know they have it, 44.7% of those are treated, and 52.5% of those treated are controlled. These shares are applied to members who are hypertensive on joining. The programme then finds more cases through kiosk and home readings.

### 6.3 Taking the medicine: on and off

The hypertension task predicts **loss of control within 6 months**, and missed medicines are the main realistic cause.

- Each treated member has a personal adherence level. About **52%** are mostly adherent (Indian pooled non-adherence 48% in hypertension, Sandeep 2025, medium confidence; based mainly on self-report scales in hospital samples).
- Month by month, a member switches between **taking** and **lapsed**. Their adherence level sets how often they lapse and how long a lapse lasts, so that over the long run the share of months taking equals the adherence level (**assumption** on the exact switching rates; exact rules in section 7a).
- During a lapse, BP drifts back to the untreated level over about 2 to 4 weeks (**assumption**).
- **One standard-dose drug lowers SBP by about 9 mmHg** (Law 2003). A member who starts at 150 stays above 140 on one drug even when fully adherent, so control relies on adding a second drug or raising the dose. Raised readings on treatment add a second drug with 50% probability (**assumption**). Section 7a reports how close the simulated control comes to the 44% to 56% target.
- **Refills follow real behaviour:** lapsed members stop ordering.
- **Not every refill reaches AkosMD.** Each member buys a share of their chronic medicines elsewhere (mean 40% elsewhere, 60% through AkosMD, varying by member). **Assumption**: the only figure found is that e-pharmacy is about 11.5% of all Indian retail pharma sales (Ken Research 2025, low confidence), but members with an employer e-pharmacy benefit likely use it much more. So a missing refill does not always mean a missed dose, as the guide warns (8.4).

### 6.4 Diagnosis, home monitoring and how loss of control is seen

- **Diagnosis** (draft, **assumptions**): two raised kiosk readings, one reading of 160 or more, or a high home average leads to a teleconsult and diagnosis with 60% probability. Treatment starts in 80% of diagnoses.
- **Home monitoring:** among members diagnosed with hypertension, 50% are enrolled in remote monitoring with a home cuff (**assumption**; AkosMD's platform offers integrated device care, and its US affiliate runs remote patient monitoring). Among everyone else, 10% own a cuff (**assumption**). Together this is about the 30% cuff ownership in the config, but concentrated in diagnosed members, the selection the guide warns about in 9.7.
- **Reading frequency:** each cuff owner has an engagement level that sets readings per week (none to daily), and **engagement drops during medicine lapses** (**assumption**: people who stop their medicine often stop measuring too).
- **Kiosk follow-up:** diagnosed members visit a kiosk about every 3 months on top of other visits (**assumption**).

**What this means for the task (to be finalised in Phase 4).**
- **Who is at risk:** members on treatment at the prediction date.
- **Outcome:** the guide's rule (3.4) within 6 months. Either 8 or more home readings in 14 days averaging 135/85 or more, or two kiosk readings of 140/90 or more at least 7 days apart.

Because seeing the outcome needs readings, and readings drop during lapses, **some true losses of control will go unseen**, and members with cuffs will be over-represented among the positives. That is realistic and is the main bias to watch in Phase 4. The truth file records every true episode, so Phase 4 can measure how many the label misses and whether the model is learning "has a cuff" rather than "losing control".

## 7. What the programme sees (observation model)

| Event | Rule | Source |
|---|---|---|
| Annual check-up | first 20 to 300 days after joining, then every 365 days ± 30 days; attended with probability 70% each time | attendance: **assumption**; a vendor survey (CII and MediBuddy 2026) found 25% of employees skipped every check-up |
| Lab panel at check-up | HbA1c 92%, FPG 95%, creatinine 70%, cholesterol 80% | **assumption** (draft) |
| Lab report delay | 20 to 96 hours after collection | **assumption** (draft) |
| Extra kiosk visits | 1.5 per year on average, plus follow-ups for diagnosed hypertension (6.4) | **assumption** |
| Kiosk BP | true BP + 2 mmHg (white-coat effect) + reading noise SD about 7 mmHg | noise approximate, from Muntner 2011's visit-to-visit SD of 7.7 mmHg (US; a mean of 2 readings that also includes true change; medium) |
| Home BP reading | true BP − 3 mmHg (morning) to − 7 mmHg (evening), + reading noise | Miao 2022 meta-analysis, Asia 2.7 and 7.1 mmHg (medium) |
| Teleconsults for minor illness | 1.2 per year | **assumption** (config) |
| Teleconsult note closing | 15 minutes to 4 hours (85%) or 1 to 5 days | **assumption** (draft) |
| Leaving | 15% per year | section 4 |
| Records after leaving | no event happens after `left_at`, but a lab report for a sample taken before leaving can still be released after it; the generator produces some of these on purpose | matches the schema's `event_after_leaving` rule |

## 7a. Step 2d: the care layer in detail

Written before the code, as the step's design. It turns sections 5.4, 6.3, 6.4 and 7 into exact rules, and adds the confirmation step that step 2c showed is necessary (only about 45% of single diabetic test results are diabetic again a year later).

**What it produces** (`synth/care.py`). Clean, truth-level event tables, one row per event, all timestamps in UTC. Step 2e later writes them out in AkosMD's messy export formats.
- lab results;
- kiosk readings;
- home BP readings;
- teleconsults;
- pharmacy order lines;
- a care truth table (diagnosis dates, treatment starts, lapses, cuff ownership, engagement, e-pharmacy share);
- a table of every treated member-month with the true treated BP and whether the member was taking their medicine (uncontrolled months are those at 140/90 or more).

**How it runs.** Month by month for each member, from joining to leaving or the end of the window. Each member has their own random stream, so changing one member's care never changes another's. All of a member's care draws come from that one stream in the order events happen, so adding or removing a care draw re-rolls that member's later care draws. Treatment changes the body: the measured world sees untreated values minus the medicine actually taken (shared formulas from `synth/body.py`).

**At joining**
- **Diabetes already present:** diagnosed before joining with probability 0.65 (target 50% to 80% diagnosed, section 10). Known cases are on metformin from before joining and appear in an early teleconsult ("k/c/o T2DM on OHA").
- **Hypertension already present:**
  - 36.9% already aware;
  - 44.7% of the aware are treated (NFHS-5).

  Treated members are on one drug.

**Taking the medicine** (members on any chronic treatment)
- Each member has an adherence level `a`, drawn from Beta(2, 2), so on average members take their medicine in about half of months. Indian studies find about 52% adherent by self-report scales (Sandeep 2025). The distribution is an **assumption**; a first choice of Beta(2.6, 1.4), mean 0.65, gave too much control.
- Each month a member who is taking starts a lapse with probability `p_start`, and a lapsed member restarts with probability `p_end`. Over the long run the share of months taking is `p_end / (p_start + p_end)`, set equal to `a`: normally `p_end = 0.3` and `p_start = 0.3(1 - a)/a`; for adherence below about 0.23, where that would exceed 1, `p_start = 1` and `p_end = a/(1 - a)`.
- Members already treated when they join start with the full medicine effect (they have taken it for years); new treatment builds up gradually.
- Each month they are either taking or lapsed. A lapse ends with probability 0.3 a month (about 3 months on average). A new lapse starts with probability `0.3 x (1 - a) / a`, so the long-run share of months taking equals `a` (**assumption**).
- **Medicine effects:**
  - metformin lowers glycaemia by 1.12 and a second diabetes drug by up to 1.62 more (Hirst);
  - one BP drug lowers SBP by 9.1 mmHg plus 1 per 10 mmHg of untreated SBP above 150, and a second drug adds the same (Law 2003).

  Each effect builds up over about 1 month (BP) or 3 months (HbA1c) after taking starts, and fades over the same time in a lapse (**assumption**). Treatment never pushes true systolic below 100 mmHg (doctors reduce the dose instead; **assumption**).

**Annual check-up**
- The first check-up comes 20 to 300 days after joining; after that, every 365 days plus or minus 30. Each is attended with probability 0.7.
- **The lab panel:**
  - HbA1c 92% of the time;
  - fasting glucose 95%;
  - creatinine 70%;
  - total cholesterol 80%.

  Results are released 20 to 96 hours after collection. One of three partner labs is chosen at random.
- A kiosk reading is taken at the same visit.

**Lab test variation in the care layer** (`measurement.care`):
- HbA1c 3.4% (biological plus lab-to-lab, CAP 2024);
- fasting glucose 6%;
- creatinine and cholesterol 6% (**assumption**).

Each partner lab also has a small fixed offset: up to plus or minus 1% for HbA1c and 2% for glucose (**assumption**; guide 6.9 asks us to keep lab ID because of such offsets).

**Diagnosing diabetes, with confirmation**
1. A check-up result of HbA1c 6.5% or more, or fasting glucose 126 or more, leads with probability 0.72 to a teleconsult 2 to 40 days later. The doctor orders a repeat test 2 to 6 weeks after that.
2. If the repeat is also diabetic, the member is diagnosed in a second teleconsult ("T2DM, newly detected", E11.9) and metformin starts with probability 0.85.
3. If the repeat is not diabetic, the note says "borderline sugars, repeat at next check-up" and nothing is diagnosed.
4. Otherwise the member is checked again at the next abnormal check-up.

- **Other routes:**
  - prediabetes at a check-up leads to a repeat HbA1c in 3 to 6 months with probability 0.3;
  - true glycaemia above 9% gives symptoms and a teleconsult with a test with probability 0.10 a month.
- **Intensification:** on metformin, a check-up HbA1c of 7.5% or more leads with probability 0.5 to a teleconsult 3 to 20 days later where a second drug is added.
- **Metformin without diabetes:** 5% of women aged 40 or under with prediabetes at a check-up receive metformin at a "PCOS / prediabetes" teleconsult (**assumption**). Without diabetes it lowers HbA1c by only about 0.2 points (**assumption**; the 1.12 above is for people with diabetes).
- **Glucometer strips:** 30% of diagnosed members order strips every 3 months, each on their own 3-month cycle (**assumption**).
- **Times of day (Indian time):** check-up samples 07:00 to 11:00 (fasting); kiosk visits 09:00 to 19:00; planned teleconsults 09:00 to 20:00; acute teleconsults at any hour. Events in a member's first or last month are drawn in proportion to the part of the month they were enrolled.

**Diagnosing and treating hypertension, with confirmation**
- A kiosk reading of 140/90 or more counts as a flag. A flag counts for 180 days (**assumption**).
- Two flags at least 7 days apart, or one reading of 160 or more, or a home average of 135/85 or more over the last 4 readings, leads with probability 0.6 to a teleconsult 2 to 30 days later ("BP raised, repeat readings advised").
- A confirmation visit 7 to 30 days after that takes two kiosk readings. Only if their average is 140/90 or more is the member diagnosed (treatment then starts with probability 0.8); otherwise the note says "BP borderline, lifestyle advice". Without this step, the first version diagnosed 20% of members within the window, mostly from single noisy readings.
- On treatment, a kiosk reading of 145 or more adds a second drug with probability 0.5. The second drug is one draw from the add-on brands that repeat no molecule the member already takes (Telma-AM 40 holds the telmisartan of Telma 40) and add no second RAAS blocker: never two ARBs (losartan then telmisartan) and never an ARB with an ACE inhibitor (revised 21 Oct 2026 after outside review 2; `bp_add_options` in `synth/care.py`).
- **Remote monitoring:**
  - diagnosed members are enrolled with probability 0.5 and get a cuff;
  - 10% of everyone else owns a cuff from joining.
- **Kiosk follow-up:** diagnosed members get a kiosk visit about every 3 months.

**Readings**
- **Kiosk:** extra visits 1.5 a year on average (plus follow-ups).
  - Reading equals true BP plus 2 mmHg (white coat) plus noise with SD 7 (systolic) and 5 (diastolic). The systolic and diastolic errors are correlated (0.6), as in real cuff readings.
  - Each member's resting pulse is around 77 (SD 7 between members).
  - Weight is BMI at that age times height squared, plus noise of 0.8 kg; height has noise of 1 cm.
  - Sync is within 5 minutes 90% of the time, otherwise 2 to 72 hours.
- **Home cuff:** each owner has an engagement level, readings per week drawn from a Gamma with mean 3. During a medicine lapse, engagement falls to 30%.
  - Reading equals true BP minus 3 mmHg (morning) or 7 mmHg (evening), plus correlated noise with SD 7 and 5.
  - Readings are at least a minute apart. Upload is within 30 minutes 80% of the time, otherwise 1 to 5 days later.
- **Clean readings stay physiological.** Diastolic stays at least 10 below systolic in a reading, and readings are kept within systolic 70 to 260, diastolic 35 to 170 and pulse 35 to 200, a tiny clip of the noise's far tail. Implausible readings are added deliberately in step 2e. In the body, true diastolic always stays at least 25 below systolic and at least 40 mmHg (**assumptions**).

**Teleconsults for minor illness:** 1.2 a year. A random common condition (URTI, gastritis, viral fever, rhinitis, back pain, pharyngitis, vitamin D deficiency) leads to over-the-counter orders 70% of the time. Notes close within 15 minutes to 4 hours (85%) or 1 to 5 days.

**Pharmacy refills**
- While taking a chronic medicine, the member orders a month's supply each month, through AkosMD with probability equal to their e-pharmacy share. The share is drawn from Beta(3, 2), mean 0.6 (**assumption**).
- Lapsed members order nothing.
- Orders are delivered 6 to 72 hours later.

**Statins:** 10% of members aged 40 or more start a statin at a random time (**assumption**; no effect on the body in version 1).

**Leaving:** all care stops at `left_at`. A lab report for a sample taken before leaving may still be released after it.

**Targets for this step** (`synth/care_metrics.py`; checked in tests and in step 2f):
- diagnosed share of diabetes at joining: 50% to 80%;
- controlled among treated hypertensives, measured like a survey (one visit, mean of two readings): 44% to 56% (NFHS-5 52.5%, IHCI facility average 44%). "Treated" means prescribed medicine, whether or not it was taken that month, because surveys count treatment by self-report and about half of self-reported patients are not adherent;
- no event before joining or after leaving (a lab release may be later);
- every output converts to valid Phase 1 canonical tables (integration test).

**Results** (`docs/study/care_check_2d.txt`, 8,000 members, seeds 42 and 2):
- diagnosed share of diabetes at joining: 0.597 and 0.689;
- controlled among treated: 0.597 and 0.604, **above the target: a named near-miss** (accepted up to 0.65). Among members actually taking their medicine that month it is 0.838 and 0.826, so the simulated treated group is milder than India's. Two likely reasons: confirmation still lets some mild members be diagnosed and treated, and AkosMD members are younger than the NFHS population. Step 2f revisits this with the full realism report;
- medicine taken in 51% of treated months (0.514 and 0.513);
- new hypertension diagnoses: 91 and 94 per 1000 members over the window;
- new diabetes diagnoses: 24 per 1000 members on both seeds.
- **Speed:** about 50 seconds per 8,000 members on one core. Because each member has their own random stream, the work can later be split across cores without changing any result.

**Notes for step 2e (export) and Phase 4 (labels).** The care tables are truth-level and hold fields a model must never see. Found by the step 2d review:
- **Drop at export:** `labs.reason` and `consults.reason` (they name why an event happened, for example "repeat_confirm"), the `truth`, `lapses` and `treated_bp` tables, `cuff_reason`, each member's engagement and adherence.
- **Re-key at export** (done in step 2e, section 7b): IDs such as `R0000661-00012` contain the member number and an event counter; real exports would use opaque IDs. Kiosk IDs are random per reading now; real kiosks sit at fixed sites, so a member should mostly use one or two.
- **Real signals that come before a diagnosis** and are fair to use, as long as they are visible before the prediction time: a "Raised sugars, repeat test advised" or "BP raised, repeat readings advised" teleconsult, a repeat test, PCOS metformin. Phase 4 must make sure labels are not just these signals restated.

## 7b. Step 2e: the raw export in detail

Written before the code, as the step's design. The export turns the clean care tables into the files AkosMD's systems would hand us, with the mess real exports have. Phase 3's adapter must undo all of it.

**Principles**
- **Mess is deliberate, logged and countable.** Every kind of mess has a rate in the config (`export:` section), and every raw row is listed in an answer key saying where it came from and what was done to it. Phase 3 can then prove "rows in = rows out + rows dropped, each with a reason" against the key, one test per kind of mess.
- **The export never changes the care layer.** It only reads the clean tables, and its random numbers come from their own source.
- **Random numbers tied to each row, not to the order of rows.** Each random number is a hash of (seed, purpose, member, row number within that member's table). So adding members, or adding a new kind of mess, never changes the mess already given to other rows. This is the export's version of the per-member streams in the care layer, and it is fast because it is a few arithmetic operations on whole columns (`synth/hashrand.py`).
- **Nothing that leaks reaches the raw files** (section 7a notes): no `reason` columns, no adherence, lapses, engagement or cuff reasons, no member numbers inside IDs. Every ID is opaque: 12 hexadecimal characters (48 bits) from the row's hash, so collisions are very unlikely even at 200,000 members, and the code checks for them.
- **The hidden truth is written separately** to `data/raw/_truth/`, clearly named, never a model input (section 11).

**Files** (times are Indian time unless marked; the formats differ on purpose, as they would between real systems):

| File | Columns | Time format |
|---|---|---|
| `members.csv` | mem_ref, dob, gender, corporate_client, city, fam_hx_dm, fam_hx_htn, joined, exit_date | dob and exit_date `dd/mm/yyyy`; joined `yyyy-mm-dd` |
| `lab_reports.csv` | report_id, mem_ref, lab_partner, test_name, result, unit, ref_range, collected_at, reported_at, report_status | `dd-mm-yyyy HH:MM` |
| `vitals_kiosk.csv` | kiosk_id, mem_ref, sys, dia, pulse, weight, height, measured_at, synced_at | ISO 8601 with `+05:30` |
| `vitals_home_bp.csv` | device_id, device_model, mem_ref, systolic, diastolic, pulse, entry_mode, reading_ts, uploaded_ts | epoch milliseconds (UTC) |
| `teleconsults.csv` | consult_id, mem_ref, consult_at, doctor_specialty, provisional_dx, icd_code, note_closed_at | `yyyy-mm-dd HH:MM` |
| `pharmacy_orders.csv` | order_id, mem_ref, product_name, qty, order_status, ordered_at, delivered_at | `yyyy/mm/dd HH:MM:SS` |

`joined` and `exit_date` are dates only. A member joined at some time on `joined` and left at the end of `exit_date` (their last working day). Phase 3 must read `exit_date` as the end of that day, or valid events on the last day would look like events after leaving.

**The mess, file by file.** Rates are **assumptions** unless a source is given; the guide (6.1, 6.4, 6.7, 9.2, 9.3, 11.6) says which kinds to expect, not how often.

*members.csv*
- gender written as Male, M, Female or F, chosen per row; for 0.5% of members (`gender_not_recorded`, an assumption until AkosMD gives the real rate) blank, "Other", "Not specified" or "Prefer not to say", which the adapter keeps with a null sex (added 21 Oct 2026; the truth file keeps the true sex);
- family history Y, N or blank (8% blank);
- city spelt differently in about 10% of rows (Bangalore for Bengaluru, Gurugram, Noida or New Delhi for Delhi NCR, Bombay for Mumbai, and so on);
- test and demo accounts (0.1% of members, at least one; guide 11.6) with references like `TEST0007` and a few kiosk readings. Phase 3 drops them and their readings.

*lab_reports.csv*
- **test names:** each partner lab has its own usual name for each test (for example "HbA1c", "GLYCOSYLATED HB", "FBS"), and 10% of rows use another variant;
- **result as text,** rounded as a lab prints it (HbA1c 1 decimal, glucose whole numbers, creatinine 2 decimals, cholesterol whole numbers). A result outside the lab's reference range gets an " H" or " L" suffix half the time;
- **glucose in mmol/L** with the unit stated: 5% of fasting glucose rows, 1 decimal;
- **glucose in mmol/L with the unit still saying mg/dL:** one partner lab for a 2-month stretch (guide 11.6). Phase 3 must catch this from the values (a fasting glucose of 5.6 "mg/dL" is impossible);
- **HbA1c in mmol/mol** (IFCC units, guide 6.1): 3% of HbA1c rows, converted with IFCC = 10.929 x (NGSP - 2.15);
- **rejected specimens:** 0.3% of rows say "Hemolysed", "QNS" or "Clotted" instead of a number (guide 6.4);
- **duplicates:** 2% of rows sent twice, identical, with the same report_id (guide 6.7: the lab interface resends). The key keeps the first line of identical rows and drops the later ones, so an adapter keeping the first copy agrees with it line by line;
- **amended reports:** 0.5% of rows are first released with a wrong value (two digits swapped) and corrected 1 to 10 days later in a second row marked `amended` (guide 6.7). A prediction made between the two must see the wrong value; the answer key marks the first as `superseded`, which means **keep it as the earlier version**: both rows go into `lab_results`, told apart by `available_time` (part of the table's key since step 2e; see DECISIONS.md). A superseded row needs the same fixes as any other row (for example a unit conversion). A swap can also make an impossible value (HbA1c 5.1% printed as 1.5%); such a first version is marked to be dropped as implausible (guide 6.5), and only its correction is kept;

*vitals_kiosk.csv*
- **kiosk IDs belong to sites:** each employer has 1 to 3 kiosks in each city; a member uses their usual kiosk 85% of the time, another in the same city otherwise;
- **cuff errors** (1%): 0/0, systolic and diastolic swapped, or a systolic of 281 to 320 (guide 9.3 rejects above 280). Phase 3's rule (guide 9.3) finds exactly these rows, which is tested;
- **height left blank** in 20% of readings (people skip re-measuring), weight in 2%.

*vitals_home_bp.csv*
- **device ID** is a hashed serial, one per member's cuff;
- **manual entries:** 10% of cuff owners type readings into the app instead of syncing. Manual readings show digit preference (rounded to the nearest 5) and 3% of them have systolic and diastolic swapped (guide 9.2);
- **repeated sync:** 1% of readings appear twice, identical (guide 9.3);
- **clock reset:** 3% of devices lose their clock once (battery change, guide 11.6). For 3 to 20 days their readings carry a timestamp counting from 1 January 2000, while upload times stay correct. **Rule for Phase 3:** a reading is timed wrongly if it is after its upload or before the member joined; those are dropped. Readings uploaded more than 24 hours late are flagged, not dropped (guide 9.2 says flag): 20% of real readings are uploaded 1 to 5 days late, and `available_time` (the upload time) already handles them. The step 2e review showed that dropping everything over 24 hours would have thrown away about 245,000 genuine readings out of 1.2 million.

*teleconsults.csv*
- **ICD code missing** in 25% of notes; Phase 3 infers it from the text and sets `icd_inferred`;
- **ICD written without the dot** (`E119` for `E11.9`) in 10% of the rest;
- the free-text diagnoses already vary in the care layer ("k/c/o T2DM on OHA", "Stage 1 HTN").

*pharmacy_orders.csv*
- **product names** in five free-text forms, as e-pharmacies print them ("TELMA 40 MG TABLET", "Glycomet 500mg Tablet 10's");
- **order IDs** shared by lines a member ordered at the same moment (rare: the care layer times almost every line separately);
- **pending orders:** an order not delivered by the window's end is exported as `pending` with no delivery time (the extract cannot know it will arrive); Phase 3 drops it as `not_dispensed`. An order delivered after the member's last working day is keyed `drop:after_leaving`, because orders are timed at delivery (decision 2026-10-14);
- **cancelled orders:** 3% extra lines marked `cancelled`, with no delivery time, 1 to 3 days before a real order of the same product (the member reordered). Phase 3 drops them.

**Rows are shuffled** in every file: real exports are not sorted for you.

**The hidden truth** (`data/raw/_truth/`, never a model input):
- `members.csv`: the link from `mem_ref` to the generator's member number, and every hidden fact from the body and care layers (onset, diagnosis and treatment dates, adherence, cuff ownership and reason, engagement);
- `lapses.csv`: every medicine lapse;
- `monthly.parquet`: for every member and month enrolled, true glycaemia (HbA1c scale), fasting glucose and BP after treatment, and whether the member was taking their medicine. Phase 4 uses it to measure how well labels find true onsets and true uncontrolled BP;
- `export_key.csv`: the answer key, one row per raw row: file, line number, the clean row it came from (blank for test accounts and cancelled orders), the kinds of mess applied, and what the adapter should do (keep, drop with a reason, or fix).

To build `monthly.parquet`, the care layer also records, for each treated member-month, how much medicine was lowering HbA1c and BP. One shared formula turns untreated values into treated ones in both the care layer and the truth file, so they cannot disagree.

**Check for this step**
- the answer key accounts for every raw row, and every clean care row appears in the raw files;
- each kind of mess occurs at its config rate, within sampling error;
- for rows marked clean, a small test-only reader recovers the clean value (to the printed rounding) and the time (to the minute, or the second for home readings). This is not the adapter, only proof that the export loses nothing it should keep;
- none of the leaking fields appear in any raw file;
- adding members does not change existing members' raw rows;
- `scripts/make_synthetic.py` writes everything, and the same seed gives byte-identical files.

## 7c. Step 2f: the realism report (Phase 2 check)

Written before the code, as the step's design. The Phase 2 check in CLAUDE.md is: "Generated report shows prevalence, yearly incidence and value spreads in believable ranges". This step produces that report, entirely from code.

**What it is.** `scripts/realism_report.py` generates the data exactly as `make_synthetic.py` does (the config's 20,000 members), for seed 42 and a second seed (2), and writes `docs/study/realism_report_2f.md`. Nothing in the report is typed by hand: every number, target and verdict is printed by the script (rule: every number in a report comes from code). Targets come from `synth/targets.py`, `synth/body_metrics.py` and `synth/care_metrics.py`, so they are defined once.

**Verdicts.** Each target gets one of: **ok** (inside the range), **accepted near-miss** (outside, but named in `ACCEPTED_NEAR_MISSES` and within its accepted slack), or **outside** (a failure). The report ends with a summary line counting each verdict.

**Sections**
1. **Population** (section 10): women, aged 30 or under at joining, mean BMI, BMI 25 or more, yearly leaving rate. These targets move into `synth/targets.py` (`POPULATION_TARGETS`) so the report and the tests share them.
2. **Body, measured study-style** (sections 5 and 10): diabetes, prediabetes and hypertension at joining, mean HbA1c, yearly incidence (overall, normal, prediabetes), predictability (rule 5), and the rough checks. These reuse `body_metrics()`.
3. **Care** (section 7a): diagnosed share of diabetes at joining, BP control among treated, diagnosis rates, medicine taken.
4. **Outcomes available for modelling:** true new diabetes onsets in the window, and true episodes of uncontrolled BP among members with hypertension, both from the truth files. Section 10 asks for 500 or more events per task. At 20,000 members this is expected to fall short (section 3: about 194,000 members needed for diabetes). The report shows the count and marks it **below: member count decision pending** rather than ok or outside, because the decision is the user's (section 12, item 3).
5. **What the data shows** (value spreads): percentiles (5th, 25th, 50th, 75th, 95th) of measured HbA1c, fasting glucose, kiosk and home BP, and BMI from kiosk weight and height; tests, kiosk visits, home readings and teleconsults per member-year; share of members with a home cuff. Each value is also checked against the guide's plausibility limits (6.5 and 9.3): clean values must all be inside them.
6. **Mess:** for every kind of mess, the count and rate in the raw files against the config's rate.
7. **Known limitations** carried to later phases, listed from the design (not measured).

**Check for this step**
- the report is generated and committed; it contains no **outside** verdict;
- a test generates the report on a small population and checks that every target from `targets.py`, `body_metrics.py` and `care_metrics.py` appears in it with a verdict, and that the numbers it prints equal the metric functions' values (so nothing is typed by hand);
- the population targets are defined once (`POPULATION_TARGETS`) and tested on 20,000 members in `test_realism.py`; `test_population.py` keeps its tighter checks against the config's own values.

### 7c, revised 14 Oct 2026: a check that allows for sampling error (written before rerunning)

**Why.** The first version judged single runs against limits set as "the worst of four calibration seeds plus 0.05 of the range width". An independent review showed those limits sit only about one run-to-run standard deviation above the generator's average rate, so any single run fails often at any size: at 40,000 members the check failed on 3 of 4 fresh seeds, and the 40,000-member pass used seeds that had set the limits. The flaw was in the check, not the size. Decided by the user on 14 Oct 2026; nothing below was run before this rule was committed.

**The rule.**
- **Body targets** (prevalence at joining, mean HbA1c, incidence, predictability, rough checks) are measured on **four fresh seeds, 101, 102, 103 and 104** (never used before), each a body-only run of **40,000 members**, and pooled:
  - incidence rates are pooled as total events over total person-years, with an approximate 95% interval (rate x (1 +/- 1.96 / square root of events));
  - every other body measure is the mean of the four seeds.
- **Verdicts for incidence rates:** **ok** if the pooled rate is inside the target range; **accepted near-miss** if it is outside but its 95% interval reaches the accepted limit (`ACCEPTED_NEAR_MISSES`, unchanged); **outside** only if the whole interval lies beyond the accepted limit.
- **Verdicts for every other target:** as before (inside, named near-miss within its slack, or outside), applied to the pooled value.
- **Population, care, value spreads and mess** are measured on the full pipeline at the config's 20,000 members, seeds 42 and 2, as before (they do not drive the failures).
- **Outcome counts** are shown for information only: true onsets are not label events, which step 4 will count.
- No recalibration; the targets and accepted near-misses are unchanged.

## 8. Glucose-raising medicines

Decided by the user: **no effect on diabetes risk in version 1.** Thiazides and beta-blockers appear in pharmacy orders as BP add-ons, and since step 5e (F12) a short steroid course (Wysolone, Omnacortil or Dexona) follows an acute allergic rhinitis or back pain consult with probability `acute_steroid_order` (0.2, **assumption**). None of them change the body layer, so any feature built on them learns nothing. Olanzapine is in the drug dictionary but never ordered. The steroid orders draw from their own row hashes and are appended after the other orders, so nothing else is re-rolled.

Further research (summary; full table with sources in `research_medicines_and_diabetes.md`):

| Medicine | Effect on new type 2 diabetes | Evidence |
|---|---|---|
| Statins | relative risk 1.10 (low or moderate intensity), 1.36 (high intensity); mostly tips people already near the threshold | high: randomised trials (Sattar 2010; CTT 2024) |
| Long-term oral steroids | hazard ratio about 1.9 even below 5 mg prednisolone a day, rising with dose | medium-high: UK cohort of 100,722 (Wu 2020) |
| Beta-blockers | relative risk about 1.2 to 1.3 | medium (Bangalore 2007) |
| Thiazides | small, dose-dependent (fasting glucose +0.15 mmol/L at low dose) | medium; trials and cohorts disagree |
| Olanzapine, clozapine | hazard ratio about 1.5 to 2, imprecise | low to medium; compared with other antipsychotics |
| Short steroid courses | no evidence of lasting diabetes; glucose rises temporarily during the course | Indian hospital studies found 42% hyperglycaemia on day 3 of steroids (Bolanthakodi 2022) |

If a later version switches effects on, statins, long-term steroids and beta-blockers are the ones with solid enough evidence.

## 9. Things deliberately left out of version 1

- Type 1 diabetes, gestational diabetes and pregnancy.
- Kidney disease progression (a later target in the guide).
- Binah camera vitals and home glucometer readings. Glucometer **strip purchases** are included, because they signal diagnosis.
- Family members, and members appearing under two IDs.
- Rejoining after leaving.
- Seasonal patterns and check-up camps.
- Any effect of glucose-raising medicines (section 8).

## 10. Realism targets for step 2f

Step 2f computes every one of these from the generated data. Body targets are measured study-style (section 5.1). The diabetes incidence targets are for **HbA1c-defined** groups, because that is how our members are grouped. `scripts/estimate_sample_size.py` derives the overall rate from the two group rates so they cannot contradict each other.

- **Normal, 2 to 5 per 1000 person-years.** CARRS Chennai (median age 36) found 0.41% to 0.45% a year going from normal to diabetes (Narayan 2024). The range is shaded down for younger employees (research judgement).
- **Prediabetes, 15 to 40.** Morris 2013 meta-analysis: 35.6 for HbA1c 6.0% to 6.4%. Toranomon HbA1c-only group: about 15. Kawahara 2015: about 28 at 5.8% to 5.9%. The range is research judgement.

An earlier version took OGTT-based rates from CUPS-19 and CURES. OGTT sorts different people into "normal" and "prediabetes" than HbA1c does (agreement kappa about 0.3, Shimodaira 2015), so those targets did not fit our groups.

| Measure | Target range | Based on |
|---|---|---|
| Women | 30% to 40% | 35% (NASSCOM) |
| Aged 30 or under at joining | 45% to 55% | Infosys 50.7%, TCS 47.7% |
| Mean BMI | 23.5 to 24.5 | INDIAB urban 24.0 |
| BMI 25 or more | 35% to 45% | INDIAB urban 39.6% |
| Diabetes at joining (diagnosed plus undiagnosed) | 6% to 10% | INDIAB urban 16.4% (all adults 20+), scaled down for our younger members (**assumption**) |
| Share of diabetes already diagnosed at joining | 50% to 80% | NFHS-5 74.2%, which likely overstates it because NFHS-5 relied partly on self-report and one capillary glucose; LASI found about half undiagnosed by HbA1c (preprint) |
| Prediabetes at joining | 15% to 21% | INDIAB 15.4% (OGTT) to 21.0% (HbA1c) |
| Yearly diabetes incidence, HbA1c below 5.7% at start | 2 to 5 per 1000 person-years | CARRS, research judgement |
| Yearly incidence, HbA1c 5.7% to 6.4% at start | 15 to 40 per 1000 person-years | Morris 2013, Toranomon, Kawahara 2015 |
| Yearly incidence, everyone without diabetes | 4.5 to 11.8 per 1000 person-years | script output from the two rows above |
| Prediabetes back below 5.7% after 4 years (rough) | 8% to 25% | Whitehall II: 17% after 5 years (Vistisen 2019) |
| Mean HbA1c, members without diabetes | 5.1% to 5.6% | INDIAB-12, CURES |
| Hypertension at joining | 15% to 25% | INDIAB urban 40.7% (all ages) and 12.1% at ages 18 to 25 (Geldsetzer 2018); **assumption** in between |
| Controlled among treated hypertensives | 44% to 56% | NFHS-5 52.5%; IHCI 44% |
| Yearly leaving rate | 12% to 18% | Aon, TCS, Infosys |
| Events per task in the development data | 500 or more | guide 3.2 |
| Baseline HbA1c predicting a diabetic test 12 months later (AUROC, rule 5) | 0.80 to 0.90; above 0.92 suspicious | Japanese employee check-up cohorts about 0.82 to 0.84 over about 6 years (Nomura 2012; NAGALA, Wang 2025); a 12-month horizon pushes it up (research judgement) |
| Model AUROC below oracle AUROC | always | section 1 |

**Accepted near-misses (user decisions, 13 Oct 2026).** Measured study-style, the calibrated body cannot hit every target at once. One round of model rework (a fast wander, separate single-lab study noise, predictability against confirmed cases) was tried and improved things, but did not converge. Values on four seeds (40,000 members each; `docs/study/calibration_check_2c.txt`):

| Measure | Target | Achieved | Miss, share of range width |
|---|---|---|---|
| Diabetes at joining | 6% to 10% | 5.6% to 5.7% | below by up to 0.11 |
| Incidence, everyone without diabetes | 4.5 to 11.8 | 12.5 to 12.9 | above by up to 0.15 |
| Incidence, normal HbA1c | 2 to 5 | 4.6 to 5.0 | on the upper edge |
| Incidence, prediabetes | 15 to 40 | 42.1 to 45.8 | above by up to 0.23 |
| Baseline HbA1c AUROC, next visit | 0.80 to 0.90 | 0.902 to 0.908 | above by up to 0.08 |
| Baseline HbA1c AUROC, confirmed cases | 0.80 to 0.92 | 0.919 to 0.939 | above by up to 0.16 |
| Prediabetes back below 5.7% after 4 years (rough) | 8% to 25% | 31% to 32% | above by up to 0.40 |
| Cases triggered by fasting glucose alone (rough) | 30% to 60% | 72% to 75% | above by up to 0.49 |
| BMI 28 or more vs below 23, measured (rough) | x 1.8 to x 3.5 | x 1.44 to x 1.97 | below on one seed by up to 0.21 |

Every other target is inside its range on all four seeds: prediabetes and hypertension at joining, mean HbA1c, the measured family history and age ratios, and the men to women hypertension ratio. Teenage diabetes onset is 0.10% to 0.13% of members against a limit of 0.1%.

**How the tests treat the misses.** Only the named targets may miss, only on their side, and only by up to the worst value seen plus 0.05 of the width (`ACCEPTED_NEAR_MISSES` in `synth/targets.py`). Every other target must stay inside its range, so a drift in a target that is met today still fails a test.

**Known limitations to carry forward.**
- **Phase 4 (labels):** single measured cases are mostly not confirmed at the next visit (42% to 48% are), and about three quarters are triggered by fasting glucose alone. Labels must require confirmation, and the care layer's diagnosis process (step 2d) must include a confirmation step.
- **Phases 6 and 7 (models, too-good review):** against confirmed cases, the baseline HbA1c alone reaches an AUROC of 0.92 to 0.94 in this synthetic population, at or just above the 0.92 "suspicious" line. A model on synthetic data may therefore look slightly too good for reasons that are a property of the simulator, not a leak. Phase 7 must compare against these simulator figures and the oracle before concluding there is leakage.

## 11. The truth file

`data/raw/_truth.csv` (one row per member) and `data/raw/_truth_events.csv` (one row per true event), for checking only, never a model input:

- member ID, joining and leaving dates, state at joining (normal, prediabetes, undiagnosed diabetes, known diabetes; hypertension status, awareness and treatment);
- true diabetes onset date (may be before joining), diagnosis date, and the gap between them;
- true hypertension onset date, diagnosis date, treatment start;
- personal trend parameters, adherence level, every medicine lapse (start and end), share of medicine bought outside AkosMD, cuff ownership and its reason (remote monitoring or own purchase), engagement level;
- every true episode of uncontrolled BP (start and end);
- for the oracle: a way to compute the true probability of each outcome at any prediction date (stored as the hidden state, recomputed by simulation in Phase 7).

## 12. Decisions and open questions

Decided by the user (13 Oct 2026):

1. **`members.left_at` added** (Phase 1 schema, PR #1), with `left_before_joining` and `event_after_leaving` checks.
2. **No effect for glucose-raising medicines in version 1** (section 8).

Needs your confirmation:

3. **How many members.** With realistic diabetes rates for young employees, 500 development events need about 194,000 members (section 3). Options:
   - (a) generate about 200,000 (slower; large files);
   - (b) accept fewer diabetes events in the synthetic data, since its job is testing the pipeline, not final model performance;
   - (c) a mix: 20,000 for everyday development, a large run for the final Phase 6 and 7 checks.

   The same limit applies to AkosMD's real data: ask how many members the programme has. **Decided 14 Oct 2026:** set the size after step 4a, from real label counts at 20,000 scaled up (see DECISIONS.md).
4. **A finding for Phase 4:** with annual check-ups, a 12-month horizon catches only about 4 in 10 new diabetes cases. Real AkosMD data will show the same. Phase 4 should consider this when defining labels, for example by measuring label sensitivity against the truth and considering a horizon tied to the next check-up. Nothing to decide now; noted so it is not forgotten.
5. **Temporary glucose rises during steroid courses** (section 8): should they show up in measured values? That is not a diabetes risk effect, so it does not contradict decision 2, and it would create realistic false-positive lab results that test the label rules. Proposal: yes, as a small measured-value effect during courses. **Decided 14 Oct 2026: deferred**; tested with a hand-built member in step 4b instead (see DECISIONS.md).
6. **Low-confidence assumptions to look at closely:** the HbA1c-based incidence ranges (research judgement), the decline speed, the risk factor effects, the medicine on/off switching rates, the home monitoring enrolment (50%), the e-pharmacy share (60%), and the extra testing routes in 5.4. Each is checked indirectly by section 10's targets, but you may want to change any of them.

7. **Accepted near-misses** (decided 13 Oct 2026): see section 10, including the known limitations for Phases 4, 6 and 7. One bounded rework was tried first (decided the same day). It made the body somewhat less predictable (measured HbA1c against true onset within 12 months: 0.960 to 0.971 on four seeds before, 0.949 to 0.954 after) and brought hypertension and prediabetes inside their ranges, but did not converge.
8. **Hand-set risk factors:** BMI effect 0.5 (the calibration's 0.29 gave BMI almost no true effect on some seeds) and age effect 0.34, about x 1.4 per decade as the design assumes (the calibration's -0.3 made older members no more likely to get diabetes, and a first hand-set 0.05 was still too weak).

9. **Hypertension control target** (step 2d): kept at 44% to 56%. The simulated figure sits just above it and is a named near-miss (section 7a); a proposal to widen the target was withdrawn after the independent review.

Steps 2b, 2c and 2d are built; their decisions are logged in DECISIONS.md.

## 13. Study notes

- **Simulation is for testing, not for discovering medicine.** Every effect in the generator was put there by us. Models trained on it can only rediscover our assumptions. Its value is checking that the pipeline works and that we can recover known effects.
- **Forward process vs onset first.** Revision 1 chose each person's onset date and then drew an HbA1c line to it. That leaked the future: anyone heading for diabetes rose in a clean straight line, which two check-ups would reveal. A forward process with noise and calibration is how real disease simulators work, and the truth still stays known.
- **Decline model.** Glucose stays fairly flat for years, then a decline can start at any time and drives it up to diabetes within a few years. That is what real trajectories look like (Whitehall II), and it is why people with normal HbA1c can still develop diabetes soon.
- **Compare like with like.** Studies group people by one measured HbA1c, which is noisy; grouping by the true hidden value exaggerates the difference between groups. The calibration measures the way the studies do.
- **Burn-in.** Simulating from age 18 means the state on joining (prediabetes, undiagnosed diabetes) comes from the same process as later onsets, so the numbers cannot contradict each other.
- **Oracle AUROC.** The best possible model knows the hidden state exactly. Ours does not, so it must score lower. A model that scores at or above the oracle is leaking.
- **Derive numbers in code.** The first draft's targets contradicted each other and its size estimate was five times too small, both from hand arithmetic. The script now produces them.
- **Observation creates bias.** Who has a cuff, who attends check-ups and who keeps measuring during a lapse all shape which outcomes we see. The truth file lets us measure that bias instead of guessing.

## 14. Questions to test yourself

1. Why simulate at all, if the real data is coming in a few weeks?
2. Why did "onset first" leak the future, and how does the forward process avoid it?
3. What is burn-in, and which contradiction does it remove?
4. What is the oracle AUROC, why must every model score below it, and why did revision 1's version not work as a ceiling?
5. Why does a 12-month horizon with annual check-ups catch only about 4 in 10 new diabetes cases, and what does that mean for the number of members we need?
6. In the hypertension model, why do refills depend on actual medicine-taking, and why can a refill be missing even when the member took the medicine?
7. Why could a model trained on the hypertension labels learn "owns a cuff" instead of "losing control", and how would we detect it?
8. Why must each layer have its own random stream?
9. Why could the "steady speed-up" model not produce realistic diabetes in people with normal HbA1c, and how does the decline model fix it?
10. Why were the OGTT-based incidence targets wrong for our HbA1c-defined groups?

## Sources

- ICMR-INDIAB-17: Anjana RM et al. Lancet Diabetes Endocrinol 2023;11:474-89. doi:10.1016/S2213-8587(23)00119-5
- ICMR-INDIAB-12: Deepa M et al. Acta Diabetol 2022;59:225-32. doi:10.1007/s00592-021-01798-4
- CURES incidence: Anjana RM et al. Diabetes Care 2015;38:1441-8. doi:10.2337/dc14-2814
- CURES HbA1c cut-points: Mohan V et al. Diabetes Care 2010;33:515
- CUPS-19: Mohan V et al. JAPI 2008;56:152-7
- NFHS-5 diabetes cascade: Varghese JS et al. JAMA Intern Med 2023. doi:10.1001/jamainternmed.2023.3070
- NFHS-5 hypertension cascade: Varghese JS et al. JAMA Netw Open 2023;6:e2339098. doi:10.1001/jamanetworkopen.2023.39098
- IHCI 15 states: Kaur P et al. BMJ Open 2025;15:e106372. doi:10.1136/bmjopen-2025-106372
- Young adults: Geldsetzer P et al. JAMA Intern Med 2018
- LASI family history: Ahmed, BMC Public Health 2024;24:999
- Law MR et al. BMJ 2003;326:1427. doi:10.1136/bmj.326.7404.1427
- Hirst JA et al. Diabetes Care 2012;35:446. doi:10.2337/dc11-1465 ; Diabetologia 2013;56:973
- Miao H et al. J Clin Hypertens 2022;24:677. doi:10.1111/jch.14487
- Muntner P et al. Hypertension 2011;57:160
- HbA1c-category incidence: Zhang X et al. Diabetes Care 2010;33:1665-73. doi:10.2337/dc09-1939 ; Morris DH et al. Diabetologia 2013;56:1489-93. doi:10.1007/s00125-013-2902-4 ; Richter B et al. Cochrane 2018. doi:10.1002/14651858.CD012661.pub2 ; Selvin E et al. NEJM 2010;362:800-11 ; Heianza Y et al. Lancet 2011;378:147-55 ; Kawahara T et al. PLoS One 2015. doi:10.1371/journal.pone.0122698
- CARRS Chennai transitions: Narayan KMV et al. Diabetes Care 2024;47:858-63. doi:10.2337/dc23-1514
- Prediabetes reversion: Vistisen D et al. Diabetologia 2019;62:1385-90. doi:10.1007/s00125-019-4895-0
- OGTT vs HbA1c agreement: Shimodaira M et al. J Diabetes Res 2015. doi:10.1155/2015/932057
- Test variation: Ricos C et al. Adv Lab Med 2020. doi:10.1515/almed-2020-0029 (EFLM biological variation) ; Sacks DB et al. Diabetes Care 2023. doi:10.2337/dci23-0036 ; Selvin E et al. Arch Intern Med 2007;167:1545. doi:10.1001/archinte.167.14.1545 ; CAP GH5 survey 2024 (NGSP commentary)
- HbA1c predictive AUROC: Nomura K et al. PLoS One 2012. doi:10.1371/journal.pone.0036309 ; Wang et al. Front Endocrinol 2025. doi:10.3389/fendo.2025.1465032 ; Schottker B et al. Eur J Epidemiol 2011. doi:10.1007/s10654-011-9619-9 ; Song et al. Diabet Med 2015. doi:10.1111/dme.12794
- Gough A et al. PLoS One 2023 (HbA1c within-subject variation; PMC10395823)
- Sandeep et al. Curr Hypertens Rev 2025;21:231. doi:10.2174/0115734021377630250903105143
- Medicines: Sattar N et al. Lancet 2010;375:735-42; CTT Collaboration, Lancet Diabetes Endocrinol 2024;12:306-19; Wu J et al. BMJ Open Diabetes Res Care 2020;8:e001220; Bangalore S et al. Am J Cardiol 2007;100:1254-62; Yood MU et al. Pharmacoepidemiol Drug Saf 2009;18:791-9; Bolanthakodi C et al. Int J Diabetes Dev Ctries 2022;42:254-60
- Aon India salary increase and attrition survey 2024; TCS, Infosys annual reports FY25 (press summaries)
- CII and MediBuddy 2026 employee health report; Ken Research 2025 (e-pharmacy share); NASSCOM via Tamil Nadu SDG indicators
