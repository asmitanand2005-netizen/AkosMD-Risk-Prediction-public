"""The diagnosis-text groups of design 2.1 on the texts the design lists (and the adapter's adversarial ones)."""
import time

import pytest

from akosmd_risk.labels.lists import text_groups

DIABETES = {"dm_known", "dm_mention"}


@pytest.mark.parametrize("text", ["Known case of DM II, no complications", "Raised sugars in k/c/o T2DM",
                                  "k/c/o T2DM on OHA", "T2DM - follow up", "Type 2 diabetes", "Uncontrolled sugars",
                                  "DM II - newly detected", "Sugars uncontrolled - second drug added", "Type 2 DM", "T2DM"])
def test_these_texts_mean_diabetes(text):
    assert text_groups(text) & DIABETES


@pytest.mark.parametrize("text", ["Father - T2DM", "F/h/o T2DM", "T2DM ruled out", "Rule out T2DM", "Suspected T2DM",
                                  "Not a k/c/o DM/HTN", "Weight uncontrolled, no DM", "Prediabetes",
                                  "Diabetes insipidus", "?T2DM", "Gestational diabetes", "Type 1 DM", "URTI",
                                  # the adapter's adversarial texts (tests/adapters/test_teleconsults.py)
                                  "Uncontrolled BP, non-diabetic", "Uncontrolled asthma; non diabetic",
                                  "Raised sugars - repeat test advised", "Sugars borderline - repeat at next check-up",
                                  "PCOS / prediabetes - metformin advised", "Impaired fasting glucose"])
def test_these_texts_do_not_mean_type_2_diabetes(text):
    assert not text_groups(text) & DIABETES


@pytest.mark.parametrize("text", ["k/c/o T2DM on OHA", "Known case of DM II, no complications", "T2DM - follow up",
                                  "Known diabetic", "on insulin"])
def test_known_case_wording(text):
    assert "dm_known" in text_groups(text)


@pytest.mark.parametrize("text", ["Type 2 diabetes", "Raised sugars, repeat test advised", "Uncontrolled sugars",
                                  "Not on insulin", "T2DM newly detected, not on insulin"])
def test_a_plain_mention_is_not_a_known_case(text):
    assert "dm_known" not in text_groups(text)


@pytest.mark.parametrize("text, group", [("Type 1 DM", "dm_type1"), ("T1DM", "dm_type1"), ("GDM in last pregnancy", "dm_gestational"),
                                         ("Steroid-induced hyperglycaemia", "dm_steroid"), ("Pregnant, 20 weeks", "pregnancy")])
def test_other_diabetes_types_and_pregnancy(text, group):
    assert group in text_groups(text)


@pytest.mark.parametrize("text", ["HTN not controlled", "k/c/o HTN, not on regular meds", "Known hypertensive on meds",
                                  "Stage 1 HTN", "BP still raised - treatment started", "BP uncontrolled - second drug added"])
def test_these_texts_mean_hypertension(text):
    assert "htn_known" in text_groups(text)


@pytest.mark.parametrize("text", ["No HTN", "?HTN", "Family history of hypertension", "Pulmonary hypertension",
                                  "White coat hypertension", "Pre-hypertension", "Pregnancy induced hypertension", "PIH",
                                  "Secondary hypertension", "Renovascular hypertension", "r/o HTN", "Ocular hypertension",
                                  "Renal HTN", "Renal parenchymal hypertension", "HTN due to renal artery stenosis",
                                  "BP raised - repeat readings advised", "BP borderline - lifestyle advice, recheck later"])
def test_these_texts_do_not_mean_hypertension(text):
    assert "htn_known" not in text_groups(text)


def test_a_missing_text_has_no_group():
    assert text_groups(None) == set()


def test_a_new_case_not_on_insulin_is_still_a_mention():
    assert "dm_mention" in text_groups("T2DM newly detected, not on insulin")


@pytest.mark.parametrize("text", ["k/c/o T2DM, mother also diabetic", "k/c/o T2DM. ?HTN", "T2DM, father HTN",
                                  "T2DM on OHA, possible neuropathy", "k/c/o T2DM, h/o GDM"])
def test_family_doubt_and_look_alikes_block_only_their_own_clause(text):
    """Decided 15 Oct 2026: a family member, a doubt or a look-alike in another clause does not hide the
    member's own diabetes."""
    assert "dm_known" in text_groups(text) or "dm_mention" in text_groups(text)


@pytest.mark.parametrize("text", ["No DM, HTN", "No DM,HTN", "No DM , HTN", "No D.M. H.T.N."])
def test_a_negation_stops_at_the_comma(text):
    """The user's option B (21 Oct 2026, kept 22 Oct): a bare two-item negation with no history marker. "No DM,
    HTN" negates diabetes and counts hypertension."""
    groups = text_groups(text)
    assert "htn_known" in groups and not groups & {"dm_known", "dm_mention"}


def test_a_gestational_history_beside_a_known_case_is_both():
    assert {"dm_known", "dm_gestational"} <= text_groups("k/c/o T2DM, h/o GDM")


@pytest.mark.parametrize("text, gestational", [("H/o gestational hypertension", False), ("gestational HTN", False),
                                               ("gestational age 32 weeks", False), ("Gestational HTN - sugars normal", False),
                                               ("GDM in last pregnancy", True), ("Gestational diabetes", True),
                                               ("gestational sugars", True), ("gestational diabetes and hypertension", True),
                                               ("Gestational DM, on insulin", True)])
def test_gestational_hypertension_is_not_gestational_diabetes(text, gestational):
    """F14 (15 Oct 2026): "gestational" alone does not mean diabetes."""
    assert ("dm_gestational" in text_groups(text)) == gestational


def test_gestational_hypertension_is_not_a_diabetes_exclusion():
    from akosmd_risk.labels.diabetes import EXCLUSIONS
    from label_builders import consult, member
    from test_diabetes import at_day, checkups, run
    res = run(checkups(), members=[member(sex="F")], diagnoses=[consult("2023-08-01 10:00", None, "H/o gestational hypertension")])
    row = at_day(res, "2024-02-01")
    assert row["status"] == "labelled" and not row[list(EXCLUSIONS)].any()


@pytest.mark.parametrize("text", ["k/c/o DM2 with h/o gestational hypertension",
                                  "Gestational HTN in 2019 now k/c/o T2DM on OHA"])
def test_a_known_diabetic_mentioning_gestational_hypertension_is_still_a_known_case(text):
    """Decided 15 Oct 2026: only "gestational diabetes / DM / sugars" is a look-alike, so a known case beside
    gestational hypertension stays a known case."""
    assert "dm_known" in text_groups(text) and "dm_gestational" not in text_groups(text)


def test_gestational_diabetes_is_not_a_known_case_of_type_2():
    """Known limit (DECISIONS.md, 15 Oct 2026): with a comma, "Gestational DM, on insulin" puts "on insulin" in its
    own item, which reads as a known case (over-cautious: it only excludes)."""
    assert "dm_known" not in text_groups("GDM on insulin") and "dm_known" not in text_groups("Gestational DM on insulin")


def test_a_known_diabetic_mentioning_gestational_hypertension_is_excluded():
    from akosmd_risk.labels.diabetes import EXCLUSIONS
    from label_builders import consult, member
    from test_diabetes import at_day, checkups, run
    res = run(checkups(), members=[member(sex="F")],
              diagnoses=[consult("2023-08-01 10:00", "E11.9", "k/c/o DM2 with h/o gestational hypertension")])
    assert at_day(res, "2024-02-01")["reason"] == EXCLUSIONS["excl_known_diabetes"]


def test_gestational_hypertension_alone_is_not_a_diabetes_mention():
    """dm_any (D13's first mention, the metformin report's consult-first guard) ignores it too."""
    from akosmd_risk.labels.lists import diagnosis_flags
    from label_builders import consult, tables
    dx = diagnosis_flags(tables(diagnoses=[consult("2023-08-01 10:00", None, "H/o gestational hypertension")])["diagnoses"])
    assert not dx[["dm_any", "dm_exclude", "dm_recent_other"]].any(axis=None)



NOT_GDM = ['No GDM', 'GDM -ve', 'GDM: negative', 'No h/o gestational diabetes mellitus', 'Denies GDM in previous pregnancies', 'Gestational diabetes - ve', 'GDM - negative', 'GDM: No', 'GDM - Nil', 'H/o GDM: nil', 'GDM: none', 'GDM (-)', 'GDM -', 'GDM screening negative', 'GDM screen -ve', 'DM: No, HTN: No, GDM: No', 'GDM (neg)', 'GDM neg', 'GDM: absent', 'Gestational DM negative', 'OGTT negative for GDM', 'Denied h/o gestational diabetes mellitus', 'Neg for GDM', 'Non-GDM pregnancy', 'non GDM', 'Not known GDM', 'Not a case of GDM', 'No history of gestational diabetes', 'No previous h/o GDM', 'Nil h/o GDM', 'no PIH or GDM', 'No h/o PIH or GDM', 'G2P2, no GDM, no PIH', 'No gestational HTN', 'GDM ruled out', 'R/O GDM', 'Never pregnant']
IS_GDM = ['No HTN, GDM in 2019', 'GDM in 2019, not on insulin now', 'h/o GDM', 'No complications. GDM in last pregnancy', 'GDM in 2019. No GDM in 2022 pregnancy', 'h/o GDM in 1st pregnancy. no h/o GDM in 2nd', 'No gestational hypertension but GDM in 2019', 'GDM in G2. No gestational complications in G1', 'No complications - GDM 2019', 'Without medication: GDM diet controlled', 'No HTN but GDM in 2019', 'Not on insulin GDM 2019', 'No meds GDM diet controlled', 'No known allergies GDM 2018', 'Not insulin requiring GDM', 'Non insulin requiring GDM', 'GDM no insulin required', 'GDM without insulin', 'GDM (not on insulin)', 'GDM - not on treatment', 'GDM in 2019 not on any medication', 'GDM, no insulin', 'not on insulin; GDM', 'Nil significant. GDM 2019', 'Gestational DM on insulin', 'Gestational sugars high', 'Negative OGTT, GDM in 2019 managed with diet', 'No HTN and GDM in 2019', 'h/o GDM, no DM now', 'No DM. GDM in 2019']


@pytest.mark.parametrize("text", NOT_GDM)
def test_a_negated_or_doubted_gdm_mention_is_not_gdm(text):
    """Decided 15 Oct 2026 (a separate PR after F14): negations of GDM are read per clause."""
    assert "dm_gestational" not in text_groups(text)


@pytest.mark.parametrize("text", IS_GDM)
def test_a_real_gdm_history_is_kept(text):
    """A negation about something else, in another sentence or clause, or after an unlisted word, keeps GDM
    (the cautious side); "No HTN and GDM" keeps GDM (the user's choice); a "no DM now" does not cancel GDM history."""
    assert "dm_gestational" in text_groups(text)


@pytest.mark.parametrize("text, group", [("No GDM. k/c/o T2DM", "dm_known"), ("GDM -ve; known diabetic", "dm_known"),
                                         ("No GDM. Diabetes mellitus type 2", "dm_mention"), ("No h/o GDM. HTN", "htn_known")])
def test_gdm_negation_leaves_other_groups_alone(text, group):
    assert group in text_groups(text)


def test_a_negated_gdm_note_does_not_exclude():
    from akosmd_risk.labels.diabetes import EXCLUSIONS
    from label_builders import consult, member
    from test_diabetes import at_day, checkups, run
    res = run(checkups(), members=[member(sex="F")], diagnoses=[consult("2023-08-01 10:00", None, "No h/o GDM")])
    row = at_day(res, "2024-02-01")
    assert row["status"] == "labelled" and not row[list(EXCLUSIONS)].any()


@pytest.mark.parametrize("text, group", [("No HTN, k/c/o T2DM on OHA", "dm_known"), ("Nil else, k/c/o DM", "dm_known"),
                                         ("No GDM, k/c/o T2DM on OHA", "dm_known"), ("No DM, k/c/o HTN on meds", "htn_known"),
                                         ("Nil significant, Stage 1 HTN", "htn_known"),
                                         ("No HTN, T2DM on OHA", "dm_known"), ("No HTN, DM on OHA", "dm_known"),
                                         ("No DM, HTN on meds", "htn_known"), ("Not diabetic, HTN on Telma 40", "htn_known"),
                                         ("No thyroid, HTN on amlodipine", "htn_known"),
                                         ("No addiction, DM since 10 yrs", "dm_mention"), ("No HTN, DM x 5 yrs", "dm_mention"),
                                         ("No HTN, T2DM newly detected", "dm_mention"), ("No DM, Stage 1 HTN", "htn_known"),
                                         ("No DM, HTN - follow up", "htn_known"), ("No DM, BP uncontrolled", "htn_known"),
                                         ("No DM, BP still raised", "htn_known"), ("No DM, HTN 150/90", "htn_known")])
def test_a_negation_does_not_reach_past_a_comma_into_another_finding(text, group):
    """Decided 15 Oct 2026: before this fix, "No HTN, k/c/o T2DM on OHA" matched no diabetes group, so a known
    diabetic was not excluded and could have become a new case."""
    assert group in text_groups(text)


DISEASE_GROUPS = {"dm_known", "dm_mention", "htn_known"}


@pytest.mark.parametrize("text", ["No h/o DM, HTN", "Nil DM, HTN", "Denies DM, HTN", "No DM, HTN, CAD", "No h/o DM, CAD, HTN",
                                  "No history of DM, HTN", "No past history of DM, HTN", "No k/c/o DM, HTN",
                                  "Not a k/c/o DM, HTN", "Not a known case of DM, HTN", "Nil h/o DM, HTN",
                                  "Denies h/o DM, HTN", "No DM, CAD, HTN", "No T2DM, HTN, asthma",
                                  "No h/o BA, TB, DM, HTN", "No h/o CAD, CVA, DM", "Denies any h/o DM, HTN",
                                  "No known h/o DM, HTN", "Nil k/c/o DM, HTN", "No DM, HTN or CAD", "No DM, HTN and CAD",
                                  "No DM, HTN, CAD etc", "No h/o CAD or CVA, DM", "No h/o CAD, DM or HTN"])
def test_a_negative_history_list_negates_every_disease_in_it(text):
    """The user's decision of 22 Oct 2026: in Indian notes these mean "none of these", so a list after a history
    marker ("No h/o", "No history of", "No k/c/o", "Not a k/c/o", "Nil", "Denies"), or a "No" list of three or
    more disease words, negates every disease in it. "any" or "known" may stand before the history word, and a
    "No" list may join its last items with "or" or "and" or end with "etc"."""
    assert not text_groups(text) & DISEASE_GROUPS


@pytest.mark.parametrize("text, found", [("No HTN, T2DM", {"dm_mention"}), ("No DM, HTN", {"htn_known"}),
                                         ("No HTN, DM", {"dm_mention"}),
                                         ("No h/o DM, HTN on Telma", {"htn_known"}), ("Nil DM, HTN on meds", {"htn_known"}),
                                         ("No h/o DM, HTN, k/c/o hypothyroid", set()),
                                         ("No h/o HTN, k/c/o T2DM", {"dm_known", "dm_mention"}),
                                         ("Denies DM, T2DM on OHA", {"dm_known", "dm_mention"}),
                                         ("No DM, HTN, smoking", {"htn_known"}),
                                         ("Not a known case of anything, DM", {"dm_mention"}),
                                         ("No h/o surgery, T2DM", {"dm_mention"}), ("Nil else, DM", {"dm_mention"}),
                                         ("Denies chest pain, T2DM", {"dm_mention"}),
                                         ("No DM,\nHTN, CAD", {"htn_known"}), ("No\nDM, HTN, CAD", {"dm_mention", "htn_known"}),
                                         ("No history of\nDM, HTN, CAD", {"dm_mention", "htn_known"})])
def test_what_a_negative_history_list_leaves_as_findings(text, found):
    """Option B stands for a bare two-item negation without a history marker. An item with an affirming word
    ("on Telma", "k/c/o") still counts. A list continues past a comma only when its first item names a disease
    ("Not a known case of anything, DM"), and a two-item "No" list or one with a non-disease item is not a pure
    list. No list crosses a new line."""
    assert {g for g in text_groups(text) if g in DISEASE_GROUPS} == found


@pytest.mark.parametrize("text, found", [("No h/o HTN, Dx: T2DM", {"dm_mention"}), ("No h/o HTN, URTI, T2DM", {"dm_mention"}),
                                         ("No h/o HTN, fever, cough, T2DM", {"dm_mention"}),
                                         ("No h/o HTN, Advice: metformin for DM", {"dm_mention"}),
                                         ("No h/o DM, surgery, HTN", {"htn_known"}),
                                         ("No h/o HTN, but DM", {"dm_mention"}), ("No h/o HTN, however DM", {"dm_mention"}),
                                         ("No h/o HTN, only DM", {"dm_mention"}),
                                         ("No h/o any illness except DM", {"dm_mention"}),
                                         ("No h/o any illness other than DM", {"dm_mention"}),
                                         ("No h/o any illness apart from DM", {"dm_mention"}),
                                         ("No history of any illness besides DM", {"dm_mention"}),
                                         ("No h/o HTN, DM (HbA1c 8.2)", {"dm_mention"}),
                                         ("No h/o HTN, DM taking metformin", {"dm_mention"}),
                                         ("No h/o HTN, DM present", {"dm_mention"}), ("No h/o HTN, DM: yes", {"dm_mention"}),
                                         ("No h/o HTN, T2DM 6 mo", {"dm_mention"}), ("No h/o HTN, T2DM (2018)", {"dm_mention"}),
                                         ("No h/o HTN, new onset DM", {"dm_mention"}), ("No h/o HTN, has DM", {"dm_mention"}),
                                         ("No h/o HTN, DM with neuropathy", {"dm_mention"}),
                                         ("No h/o HTN, DM, on Glycomet", {"dm_mention"}), ("No h/o HTN, DM, FBS 180", {"dm_mention"}),
                                         ("No h/o DM, HTN, on Telma", {"htn_known"}),
                                         ("No CAD, HTN, DM, on Glycomet", {"dm_mention", "htn_known"})])
def test_a_history_list_continues_only_into_items_that_are_disease_words(text, found):
    """Review of #50: after its first item a list continues only into items made of disease words alone ("HTN",
    "CAD or CVA"), so "Dx: T2DM", "URTI, T2DM" or "DM (HbA1c 8.2)" end it and the diabetes counts (hiding a
    diabetic is the costly error). Inside the first item it stops at "but", "for", "except", "other than",
    "apart from", "besides", "however", "only" or an affirming word. A disease item followed by an item that
    describes it (an affirming word or a number and no disease word: "DM, on Glycomet", "DM, FBS 180") is not
    negated."""
    assert {g for g in text_groups(text) if g in DISEASE_GROUPS} == found


@pytest.mark.parametrize("text, found", [("No h/o HTN, T2DM, insulin", set()), ("No PMH of DM, HTN", {"htn_known"}),
                                         ("No comorbidities like DM, HTN", {"dm_mention", "htn_known"})])
def test_known_limits_of_negative_history_lists(text, found):
    """Known limits, recorded so a change shows: a drug name with no affirming word ("insulin") does not describe
    the disease before it, so that disease stays negated; "PMH" and "comorbidities" are not history markers (the
    cheap error: a disease is read)."""
    assert {g for g in text_groups(text) if g in DISEASE_GROUPS} == found


def test_a_long_run_of_history_words_is_read_quickly():
    """Review of #50: the first item of a list is read for at most 60 characters, so a pathological text does not
    take seconds (8,000 characters of "No h/o " took 16 seconds before)."""
    start = time.perf_counter()
    text_groups("No h/o " * 1150)
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize("text", ["No DM/HTN", "No DM or HTN", "No DM and HTN", "No h/o DM/HTN"])
def test_a_negation_still_covers_both_diseases_in_one_item(text):
    """Without a comma the negation still reaches the second disease of its item."""
    assert not text_groups(text) & DISEASE_GROUPS


@pytest.mark.parametrize("text, group", [("Not on any treatment for HTN", "htn_known"),
                                         ("Not taking medicines for diabetes", "dm_mention")])
def test_the_comma_rule_does_not_widen_a_negation_without_a_comma(text, group):
    assert group in text_groups(text)


@pytest.mark.parametrize("text", ["No HTN, T2DM", "No HTN, type 2 DM"])
def test_a_bare_disease_after_a_comma_is_a_finding(text):
    """The user's option B (21 Oct 2026): "No HTN, T2DM" is diabetic, the safer exclusion for the diabetes task."""
    groups = text_groups(text)
    assert "dm_mention" in groups and "htn_known" not in groups


# The negation-reach PR (22 Oct 2026): the cases left out of the label-text PR (DECISIONS, 16 Oct 2026).

@pytest.mark.parametrize("text", ["K/C/O T2DM with no diabetic retinopathy", "Known diabetic, no diabetic foot",
                                  "k/c/o DM - no diabetic complications", "Known case of DM II without diabetic nephropathy"])
def test_a_negation_in_the_same_item_hides_only_the_words_it_reaches(text):
    """Before, a negation blocked its whole item, so a known diabetic with "no diabetic retinopathy" in the same
    item was not a known case (the costly error: a prevalent diabetic becomes a new case)."""
    assert "dm_known" in text_groups(text)


@pytest.mark.parametrize("text, found", [("Non smoker, T2DM, HTN", {"dm_mention", "htn_known"}),
                                         ("No allergy, T2DM", {"dm_mention"}), ("Not on insulin, T2DM", {"dm_mention"}),
                                         ("No addictions, HTN", {"htn_known"}), ("Nil else, DM", {"dm_mention"})])
def test_a_negation_does_not_cross_out_of_a_non_disease_item(text, found):
    assert {g for g in text_groups(text) if g in DISEASE_GROUPS} == found


@pytest.mark.parametrize("text", ["No past history of DM/HTN", "No previous history of DM or HTN",
                                  "No known history of DM, no HTN", "Nil significant past history of DM",
                                  "No significant evidence of any DM"])
def test_history_words_do_not_count_against_the_15_characters(text):
    """Before, "No past history of DM/HTN" (16 characters before DM) read as both diseases."""
    assert not text_groups(text) & DISEASE_GROUPS


@pytest.mark.parametrize("text, found", [("HTN: No DM: Yes", {"dm_mention"}), ("DM: No HTN: Yes", {"htn_known"}),
                                         ("DM: Yes HTN: No", {"dm_mention"}), ("DM: No HTN: No", set()),
                                         ("DM: No complications", {"dm_mention"}), ("HTN: No meds", {"htn_known"})])
def test_comma_less_template_answers_are_split(text, found):
    """Before, "HTN: No DM: Yes" read as hypertension only. A comma goes after an answer only when the next
    label follows, so "DM: No complications" stays diabetes."""
    assert {g for g in text_groups(text) if g in DISEASE_GROUPS} == found


@pytest.mark.parametrize("text", ["K/C/O HTN on Amlo 2.5, DM", "k/c/o HTN on Telma 40 and Amlo 2.5, T2DM"])
def test_a_decimal_point_does_not_end_the_sentence(text):
    """Before, "2.5" ended the sentence, so the known-case word never reached DM."""
    assert "dm_known" in text_groups(text)


def test_the_carry_stops_at_a_negated_item():
    """"no diabetes" stops the known-case word, so the later mention is only a mention, as before this PR."""
    groups = text_groups("Known case of HTN, no diabetes, DM screening due")
    assert "dm_mention" in groups and "dm_known" not in groups


def test_a_full_stop_after_a_number_still_ends_the_sentence():
    assert "dm_known" not in text_groups("K/C/O HTN on Amlo 5. DM")


def test_a_known_diabetic_after_a_negated_finding_is_excluded():
    from akosmd_risk.labels.diabetes import EXCLUSIONS
    from label_builders import consult
    from test_diabetes import at_day, checkups, run
    res = run(checkups(), diagnoses=[consult("2023-08-01 10:00", None, "No HTN, k/c/o T2DM on OHA")])
    assert at_day(res, "2024-02-01")["reason"] == EXCLUSIONS["excl_known_diabetes"]


# The label-text PR after outside review 3 (decided 16 Oct 2026). No synthetic text changes group.

@pytest.mark.parametrize("text", ["K/C/O HTN, DM", "Known case of HTN, T2DM, on medication", "K/C/O HTN, CAD, DM",
                                  "k/c/o HTN, T2DM since 5 yrs", "kco HTN, DM", "k/c/o NIDDM", "NIDDM on OHA",
                                  "Known HTN, DM", "K/C/O HTN, DM. No retinopathy"])
def test_a_known_case_word_reaches_across_commas(text):
    """"K/C/O HTN, DM" is the commonest comorbidity wording; before, it was only a mention, so D13 could not
    date the onset at joining and a prevalent diabetic became a new case."""
    assert "dm_known" in text_groups(text)


@pytest.mark.parametrize("text", ["K/C/O HTN, mother DM", "K/C/O HTN, ?DM", "K/C/O HTN, no DM", "K/C/O HTN, DM: No",
                                  "K/C/O HTN, prediabetes", "K/C/O HTN, h/o GDM", "K/C/O HTN, F/H DM, T2DM",
                                  "K/C/O HTN. DM", "K/C/O HTN; DM", "No known allergies, DM",
                                  "Not k/c/o anything, DM", "K/C/O HTN, steroid induced diabetes"])
def test_the_carry_stops_at_a_blocked_item_and_at_the_sentence_end(text):
    assert "dm_known" not in text_groups(text)


def test_a_carry_to_a_bare_mention_after_a_stop_is_still_a_mention():
    assert text_groups("K/C/O HTN, F/H DM, T2DM") & {"dm_mention"}


@pytest.mark.parametrize("text", ["DM: No", "DM - nil", "h/o DM - no", "DM -ve", "Diabetes: none", "DM (no)",
                                  "DM screening negative", "T2DM: absent", "DM/HTN - nil", "HTN/DM: No",
                                  "DM: No, HTN: No, GDM: No", "DM and HTN: nil"])
def test_a_trailing_negation_negates_diabetes(text):
    assert not text_groups(text) & {"dm_known", "dm_mention"}


@pytest.mark.parametrize("text", ["HTN: No", "HTN - nil", "Hypertension: none", "HTN -ve", "DM/HTN - nil",
                                  "HTN or DM: No", "DM: No, HTN: No, GDM: No"])
def test_a_trailing_negation_negates_hypertension(text):
    assert "htn_known" not in text_groups(text)


@pytest.mark.parametrize("text, group", [("DM no complications", "dm_mention"), ("T2DM - no complications", "dm_mention"),
                                         ("DM: no, HTN: yes", "htn_known"), ("HTN: no, DM: yes", "dm_mention"),
                                         ("T2DM -", "dm_mention"), ("HTN -", "htn_known"),
                                         ("DM - negative for retinopathy", "dm_mention"), ("HTN: no meds", "htn_known")])
def test_a_trailing_word_that_is_not_the_end_of_the_item_keeps_the_disease(text, group):
    """Only a negation at the end of an item counts; a bare trailing "-" is not one (the cautious side)."""
    assert group in text_groups(text)


@pytest.mark.parametrize("text, group", [("k/c/o T2DM. No diabetic retinopathy", "dm_known"),
                                         ("Known diabetic, no diabetic foot", "dm_known"),
                                         ("T2DM on OHA, no diabetic neuropathy", "dm_known"),
                                         ("No DM. k/c/o HTN", "htn_known"), ("k/c/o T2DM. No HTN", "dm_known"),
                                         ("No HTN; T2DM on OHA", "dm_known"), ("No HTN\nT2DM", "dm_mention"),
                                         ("HTN, no hypertensive retinopathy", "htn_known")])
def test_a_negation_blocks_only_the_items_it_reaches(text, group):
    """Before, a negation anywhere hid the disease from the whole text, so a known diabetic with "no diabetic
    retinopathy" in the note was missed (the costly error for the diabetes task)."""
    assert group in text_groups(text)


@pytest.mark.parametrize("text, negated", [("No DM. k/c/o HTN", {"dm_known", "dm_mention"}),
                                           ("k/c/o T2DM. No HTN", {"htn_known"}), ("No HTN\nT2DM", {"htn_known"})])
def test_the_negated_disease_is_still_negated_in_its_own_sentence(text, negated):
    assert not text_groups(text) & negated


@pytest.mark.parametrize("text, htn", [("HTN, secondary to CKD", False), ("HTN secondary to CKD", False),
                                       ("HTN (secondary)", False), ("Hypertension - likely secondary", False),
                                       ("Hypertension, secondary", False), ("HTN, ?secondary", False),
                                       ("Secondary HTN", False), ("Secondary hypertension due to CKD", False),
                                       ("HTN with secondary polycythaemia", True), ("HTN, secondary polycythaemia", True),
                                       ("HTN, secondary infection", True), ("T2DM. HTN. Secondary prevention", True)])
def test_secondary_hypertension_across_a_comma(text, htn):
    """The comma gap: "HTN, secondary to CKD" counted as hypertension, and "HTN with secondary polycythaemia"
    did not."""
    assert ("htn_known" in text_groups(text)) == htn


@pytest.mark.parametrize("text", ["Pre hypertension", "Pre HTN", "Pre-HTN", "PreHTN", "Prehypertension"])
def test_pre_hypertension_with_or_without_a_space_is_not_hypertension(text):
    assert "htn_known" not in text_groups(text)


@pytest.mark.parametrize("text, steroid", [("steroid induced glaucoma", False), ("Steroid-induced psychosis", False),
                                           ("steroid induced cataract", False),
                                           ("Steroid-induced hyperglycaemia", True), ("steroid induced diabetes", True),
                                           ("steroid-induced DM", True), ("Steroid induced sugars", True),
                                           ("Hyperglycemia - steroid induced", True)])
def test_steroid_induced_needs_a_glucose_word(text, steroid):
    assert ("dm_steroid" in text_groups(text)) == steroid


@pytest.mark.parametrize("text", ["T2DM with steroid induced glaucoma", "k/c/o DM, steroid induced cataract"])
def test_a_steroid_side_effect_does_not_hide_diabetes(text):
    assert text_groups(text) & {"dm_known", "dm_mention"}


@pytest.mark.parametrize("text, group", [("Type 2 D.M.", "dm_mention"), ("D.M. type 2", "dm_mention"),
                                         ("H.T.N", "htn_known"), ("k.c.o DM", "dm_known"), ("K.C.O. H.T.N.", "htn_known"),
                                         ("N.I.D.D.M", "dm_mention")])
def test_dotted_abbreviations(text, group):
    assert group in text_groups(text)


@pytest.mark.parametrize("text, groups", [("HbA1c 7.5, T2DM", {"dm_mention"}), ("Seen by Dr.Sharma. HTN", {"htn_known"}),
                                          ("IDDM", {"dm_type1"})])
def test_dots_in_numbers_and_names_are_left_alone(text, groups):
    """Only a single letter between dots is closed up; "IDDM" is type 1 and not caught by the new NIDDM."""
    assert text_groups(text) == groups


def test_a_known_case_after_another_disease_is_dated_at_joining():
    """Outside review 3, finding 1, end to end: joins 1 Jan, normal check-up 15 Jan, "K/C/O HTN, DM" coded E11.9
    on 1 Feb, a metformin refill 5 Feb. Before, the index date was labelled 1 with onset 1 Feb."""
    from label_builders import checkup, consult, dispensing, member
    from test_diabetes import onset, run
    res = run(checkup("2023-01-15"), members=[member(enrolled="2023-01-01 09:00")],
              diagnoses=[consult("2023-02-01 10:00", "E11.9", "K/C/O HTN, DM")],
              prescriptions=[dispensing("2023-02-05 18:00", "A10BA02", "L1", molecule="metformin")])
    assert onset(res)["onset_at_joining"]
    assert not (res.index_dates["label"] == 1).any()


# The judged review of the label-text PR (16 Oct 2026).

@pytest.mark.parametrize("text", ["K/C/O HTN\nDM", "K/C/O:\nHTN\nDM", "Known case of:\n- HTN\n- T2DM", "K/C/O\nDM",
                                  "K/C/O HTN\r\nDM"])
def test_a_known_case_list_on_several_lines_is_a_known_case(text):
    """A new line separates items like a comma, so the carry crosses it (these were known cases on main)."""
    assert "dm_known" in text_groups(text)


@pytest.mark.parametrize("text, group, absent", [("DM: No\nHTN: Yes", "htn_known", {"dm_known", "dm_mention"}),
                                                 ("HTN: No\nDM: Yes", "dm_mention", {"htn_known"}),
                                                 ("No DM\nHTN", "htn_known", {"dm_known", "dm_mention"}),
                                                 ("Mother DM\nT2DM", "dm_mention", set()),
                                                 ("K/C/O HTN\nmother DM", "htn_known", {"dm_known", "dm_mention"})])
def test_no_negation_crosses_a_new_line(text, group, absent):
    groups = text_groups(text)
    assert group in groups and not groups & absent


@pytest.mark.parametrize("text, group", [("K.C.O. DM", "dm_known"), ("K/C/O H.T.N., D.M.", "dm_known"),
                                         ("K/C/O H.T.N. & D.M.", "dm_known"), ("Known case of D.M. No retinopathy", "dm_known"),
                                         ("No D.M. K/C/O H.T.N.", "htn_known"), ("No H.T.N. D.M. on OHA", "dm_known")])
def test_the_final_dot_of_an_abbreviation_reads_as_a_comma(text, group):
    assert group in text_groups(text)


@pytest.mark.parametrize("text", ["K/C/O HTN, T2DM - newly detected", "K/C/O HTN, DM (newly detected)",
                                  "K/C/O HTN, new onset DM", "Known allergy to sulfa, DM (newly diagnosed)",
                                  "Known allergy to sulfa, DM", "Known drug allergy: penicillin, DM", "Known smoker, DM",
                                  "Not a known case of anything, DM", "No  known allergies, DM", "No\tknown allergies, DM",
                                  "Mother k/c/o HTN, DM", "Father known HTN, DM", "?k/c/o HTN, DM"])
def test_the_carry_does_not_make_a_new_or_unrelated_diagnosis_known(text):
    groups = text_groups(text)
    assert "dm_mention" in groups and "dm_known" not in groups


@pytest.mark.parametrize("text", ["Known HTN, DM", "Known: HTN, DM", "Non smoker, known HTN, DM",
                                  "K/C/O HTN, DM since 2015"])
def test_the_carry_still_reaches_a_known_case(text):
    assert "dm_known" in text_groups(text)


@pytest.mark.parametrize("text", ["HTN, secondary causes ruled out", "HTN, secondary cause excluded",
                                  "Essential HTN, secondary causes ruled out", "HTN, secondary causes to be ruled out",
                                  "Hypertension, secondary causes r/o", "HTN, secondary causes negative"])
def test_ruled_out_secondary_causes_leave_hypertension(text):
    assert "htn_known" in text_groups(text)


@pytest.mark.parametrize("text, steroid", [("Steroid induced high sugars", True), ("steroid induced raised sugars", True),
                                           ("steroid induced high blood sugar", True),
                                           ("Steroid induced elevated blood sugars", True),
                                           ("steroid induced glaucoma, sugars normal", False)])
def test_steroid_induced_allows_a_modifier_before_the_glucose_word(text, steroid):
    assert ("dm_steroid" in text_groups(text)) == steroid


@pytest.mark.parametrize("text, absent", [("DM no", {"dm_known", "dm_mention"}), ("HTN absent", {"htn_known"}),
                                          ("DM  :  No", {"dm_known", "dm_mention"}), ("No  DM, HTN", {"dm_known", "dm_mention"})])
def test_spacing_and_bare_trailing_negations(text, absent):
    assert not text_groups(text) & absent


@pytest.mark.parametrize("head, run, tail", [("dm", " ", "x"), ("gdm", " ", "x"), ("dm", "\t", "x"), ("no", "\n", "dm")])
def test_long_runs_of_white_space_are_fast(head, run, tail):
    """A trailing negation once took about 30 seconds on 20,000 spaces (two optional space runs side by side)."""
    start = time.perf_counter()
    text_groups(head + run * 20000 + tail)
    assert time.perf_counter() - start < 1.0


def test_no_synthetic_text_changes_group():
    """The generator's 23 diagnosis texts (16 disease, 7 acute) keep the groups they had before this PR, so no
    synthetic number changes."""
    from akosmd_risk.synth import care
    expected = {t: {"dm_mention"} for t in ["T2DM", "Type 2 DM", "Type 2 diabetes mellitus"]}
    expected |= {"DM II - newly detected": {"dm_mention"}, "k/c/o T2DM on OHA": {"dm_known", "dm_mention"},
                 "Known case of DM II": {"dm_known", "dm_mention"}, "T2DM - follow up": {"dm_known", "dm_mention"}}
    expected |= {t: {"htn_known"} for t in care.HTN_NEW_TEXT + care.HTN_KNOWN_TEXT + care.HTN_KNOWN_TREATED_TEXT}
    expected |= {a[0]: set() for a in care.ACUTE}
    texts = (care.DM_NEW_TEXT + care.DM_KNOWN_TEXT + care.HTN_NEW_TEXT + care.HTN_KNOWN_TEXT
             + care.HTN_KNOWN_TREATED_TEXT + [a[0] for a in care.ACUTE])
    assert len(texts) == 23 and {t: text_groups(t) for t in texts} == expected


@pytest.mark.parametrize("text, group", [("Smoking: No\nK/C/O HTN on Telma", "htn_known"),
                                         ("Alcohol: No\nH/o DM 5 yrs", "dm_mention"), ("No\nh/o T2DM", "dm_mention")])
def test_history_words_do_not_carry_a_negation_across_a_new_line(text, group):
    """A negation ends at a new line, so a history word on the next line ("No\\nh/o T2DM") does not extend it."""
    assert group in text_groups(text)


@pytest.mark.parametrize("text, group", [("No history of HTN but DM since 5 yrs", "dm_mention"),
                                         ("No known case of HTN k/c/o DM", "dm_known"),
                                         ("Not a known case of HTN but T2DM on OHA", "dm_mention"),
                                         ("No h/o any surgery for DM foot", "dm_mention"),
                                         ("No HTN DM", "dm_mention"), ("No DM HTN", "htn_known"),
                                         ("Non hypertensive diabetic", "dm_mention"),
                                         ("Non diabetic hypertensive", "htn_known")])
def test_a_negation_stops_at_but_for_a_known_case_word_or_the_other_disease(text, group):
    """The words after the history words may not pass "but", "for", "k/c/o", "kco", "known" or the other disease,
    unless the two diseases are joined by "/", "&", "or", "and" or "nor" (option B: a second, unjoined disease is a finding)."""
    assert group in text_groups(text)


@pytest.mark.parametrize("text", ["No past history of DM/HTN", "No HTN or DM", "No HTN/DM", "No DM and HTN", "No h/o DM/HTN",
                                  "No DM & HTN", "No HTN nor DM", "Not a known case of DM or HTN"])
def test_two_joined_diseases_are_both_negated(text):
    assert not text_groups(text) & {"dm_known", "dm_mention", "htn_known"}


@pytest.mark.parametrize("text, found", [("H/o: No HTN DM: 5 yrs", {"dm_mention"}), ("Comorbidities: No DM HTN: Yes", {"htn_known"}),
                                         ("HTN: No Diabetes mellitus: Yes", {"dm_mention"}),
                                         ("H/o DM: No H/o HTN: Yes", {"htn_known"})])
def test_a_template_label_is_not_two_diseases(text, found):
    """ "No HTN DM: 5 yrs" is a negated HTN and then the label "DM", not the answer "No" and a label "HTN DM"."""
    assert text_groups(text) & {"dm_known", "dm_mention", "htn_known"} == found


@pytest.mark.parametrize("text", ["No DM on OHA", "Not diabetic on insulin"])
def test_known_limit_treatment_words_outside_the_negation_still_read_as_a_known_case(text):
    """A known limit, kept on purpose (judged 22 Oct 2026): "on OHA" or "on insulin" is read even after a negated
    "DM", because only the negated words are blanked. It errs on the cautious side (the member is excluded), and a
    person on OHA or insulin is diabetic in practice."""
    assert "dm_known" in text_groups(text)


def test_a_hypertension_negation_does_not_stop_the_diabetes_carry():
    """Option B: "No HTN, DM" is diabetic, so after "K/C/O" the DM is a known case."""
    assert "dm_known" in text_groups("K/C/O CAD, no HTN, DM")
