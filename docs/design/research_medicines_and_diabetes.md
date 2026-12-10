# Research: medicines that may raise the risk of type 2 diabetes

Background for decision 2 in `phase2_disease_model.md` (no effect in version 1). Collected on 13 Oct 2026 by a research agent. Each figure was checked against the source's abstract; anything not checkable is marked "not verified".

| # | Medicine | Effect on new type 2 diabetes | Population and exposure | Source | Confidence |
|---|---|---|---|---|---|
| 1 | Long-term oral steroids | HR 1.90 (1.44 to 2.50) below 5 mg prednisolone a day vs none; 1-year risk 0.9% off steroids vs 5.0% at 25 mg a day or more | 100,722 UK adults with inflammatory diseases, mean age 58.6 | Wu, Mackie, Pujades-Rodriguez. BMJ Open Diabetes Res Care 2020;8:e001220. doi:10.1136/bmjdrc-2020-001220 | medium-high; older, ill population |
| 1 | Any oral or IV steroid | 12.5 vs 6.7 per 1000 person-years, rate ratio 1.85 (1.74 to 1.97) | matched cohort | Ambery et al. Diabetes Obes Metab 2022;24:2222-31. doi:10.1111/dom.14808 | medium; possible reverse causality |
| 1 | Short steroid courses (under 30 days) | no study of lasting diabetes found; glucose rises during the course | | not verified | |
| 2 | Second-generation antipsychotics vs first-generation | RR 1.32 (1.15 to 1.51) | people with schizophrenia | Smith et al. Br J Psychiatry 2008;192:406-11. doi:10.1192/bjp.bp.107.037184 | medium; "tentative" per authors |
| 2 | Olanzapine; clozapine | aHR 1.71 (1.12 to 2.61); 2.58 (0.76 to 8.80, not significant) vs typical antipsychotics | 55,287 new US users | Yood et al. Pharmacoepidemiol Drug Saf 2009;18:791-9. doi:10.1002/pds.1781 | medium; comparator is another antipsychotic |
| 3 | Thiazide diuretics | other drug classes had lower odds than diuretics (ARB 0.57, placebo 0.77); about 1.3 vs placebo by inversion (derived, not reported) | 22 trials, 143,153 people | Elliott and Meyer. Lancet 2007;369:201-7. doi:10.1016/S0140-6736(07)60108-1 | medium |
| 3 | Thiazides, dose | fasting glucose +0.15 mmol/L at 25 mg a day or less, +0.60 above | trials | Zhang and Zhao. J Clin Hypertens 2016. doi:10.1111/jch.12679 | medium |
| 3 | Thiazides, cohort | relative hazard 0.91 (0.73 to 1.13): no excess | ARIC, ages 45 to 64 | Gress et al. NEJM 2000;342:905. doi:10.1056/NEJM200003303421301 | medium; disagrees with trials |
| 4 | Beta-blockers | RR 1.22 (1.12 to 1.33) vs non-diuretic drugs | 12 trials, 94,492 hypertensive patients | Bangalore et al. Am J Cardiol 2007;100:1254-62. doi:10.1016/j.amjcard.2007.05.057 | medium |
| 4 | Carvedilol vs metoprolol | HR 0.78 (0.61 to 0.997) | heart failure trial | Torp-Pedersen et al. Heart 2007;93:968-73. doi:10.1136/hrt.2006.092379 | low for this population |
| 5 | Statins | OR 1.09 (1.02 to 1.17); 1 extra case per 255 treated for 4 years | 13 trials, 91,140 people | Sattar et al. Lancet 2010;375:735-42. doi:10.1016/S0140-6736(09)61965-6 | high |
| 5 | Statins by intensity | RR 1.10 (low or moderate), 1.36 (high); about 62% of new cases among people already in the top quarter of glycaemia | individual-participant meta-analysis | CTT Collaboration. Lancet Diabetes Endocrinol 2024;12:306-19. doi:10.1016/S2213-8587(24)00040-8 | high |
| 6 | Tacrolimus vs ciclosporin | RR 1.86 (1.11 to 3.09) | kidney transplant | Webster et al. BMJ 2005;331:810 | high, but transplant only |
| 7 | Steroids, India | 42% hyperglycaemia on day 3 of steroids; more with high Indian Diabetes Risk Score | 317 adults starting steroids, Manipal | Bolanthakodi et al. Int J Diabetes Dev Ctries 2022;42:254-60. doi:10.1007/s13410-021-00976-y | low; short-term hyperglycaemia, not lasting diabetes |

**How common these exposures are:** 21.1% of US privately insured adults aged 18 to 64 had at least one short oral steroid course over 3 years (Waljee et al. BMJ 2017;357:j1415); about 0.75% of the UK population is on long-term oral steroids at any time (Fardet et al. Rheumatology 2011;50:1982). No Indian population figure was found.

**Recommendation from the research.**
- **Solid enough for a later version:** statins, long-term steroids and beta-blockers.
- **Include with caution:** thiazides (small, dose-dependent), and olanzapine and clozapine (imprecise and rare in this population).
- **Do not model as raising lasting diabetes risk:** short steroid courses (a temporary glucose rise only) and calcineurin inhibitors (transplant only).
