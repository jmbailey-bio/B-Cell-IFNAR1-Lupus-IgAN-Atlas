#!/usr/bin/env python3
"""Comprehensive offline test suite (50 tests) for the Cycle 7 unified revision of the
SLE / Lupus Nephritis / IgA Nephropathy multi-modal translational atlas.

Runs without network access; tests needing optional heavy dependencies (pymupdf) skip cleanly in lightweight CI.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIGS = ROOT / "figures"
SCRIPTS = ROOT / "scripts"
MS_PATH = ROOT / "B_Cell_IFNAR1_Lupus_IgAN_Atlas_Preprint.md"
PDF_PATH = ROOT / "B_Cell_IFNAR1_Lupus_IgAN_Atlas_Preprint.pdf"

def _hu(val: float, nd: int = 1) -> str:
    """Exact decimal ROUND_HALF_UP formatting (mirrors the manuscript and figure scripts)."""
    return str(Decimal(str(float(val))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


_spec = importlib.util.spec_from_file_location("faers_core", SCRIPTS / "02_faers_core.py")
fc = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
assert _spec and _spec.loader
_spec.loader.exec_module(fc)


class _DummyResponse:
    def __init__(self, status_code: int, payload: Any, is_json: bool = True) -> None:
        self.status_code = status_code
        self._payload = payload
        self._is_json = is_json

    def json(self) -> Any:
        if not self._is_json:
            raise ValueError("Not JSON")
        return self._payload


class _DummySession:
    def __init__(self, responses: list[_DummyResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def get(self, url: str, headers: Any = None, timeout: int = 20) -> _DummyResponse:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


# =============================================================================
# 1. OpenFDA Error-Handling & Core Statistical / Deduplication Unit Tests
# =============================================================================
def test_01_openfda_not_found_returns_zero() -> None:
    sess = _DummySession([_DummyResponse(404, {"error": {"code": "NOT_FOUND", "message": "No matches found!"}})])
    res = fc.openfda_fetch_json("https://api.fda.gov/drug/event.json?search=test", session=sess)
    assert res["meta"]["results"]["total"] == 0
    assert res["results"] == []
    assert res.get("not_found_zero") is True


def test_02_openfda_endpoint_not_found_raises() -> None:
    sess = _DummySession([_DummyResponse(404, {"error": {"code": "ENDPOINT_NOT_FOUND", "message": "Not found"}})])
    with pytest.raises(RuntimeError, match="ENDPOINT_NOT_FOUND"):
        fc.openfda_fetch_json("https://api.fda.gov/drug/bad.json", session=sess)


def test_03_openfda_missing_meta_total_raises() -> None:
    sess = _DummySession([_DummyResponse(200, {"meta": {}, "results": [{"id": 1}]})])
    with pytest.raises(RuntimeError, match="meta.results.total"):
        fc.openfda_fetch_json("https://api.fda.gov/drug/event.json?search=x", session=sess)


def test_04_openfda_500_retries_then_raises() -> None:
    sess = _DummySession([_DummyResponse(500, {"error": {"code": "SERVER_ERROR"}})])
    with pytest.raises(RuntimeError, match="failed after"):
        fc.openfda_fetch_json("https://api.fda.gov/drug/event.json?search=x", max_retries=2, session=sess)
    assert sess.calls == 2


def test_05_openfda_valid_count_query_passes() -> None:
    sess = _DummySession([_DummyResponse(200, {"meta": {"disclaimer": "ok"}, "results": [{"term": "A", "count": 5}]})])
    res = fc.openfda_fetch_json("https://api.fda.gov/drug/event.json?count=patient.reaction.reactionmeddrapt.exact", session=sess)
    assert len(res["results"]) == 1


def test_06_openfda_non_json_raises() -> None:
    sess = _DummySession([_DummyResponse(502, "<html>bad gateway</html>", is_json=False)])
    with pytest.raises(RuntimeError, match="non-JSON"):
        fc.openfda_fetch_json("https://api.fda.gov/drug/event.json?search=x", session=sess)


def test_07_case_version_tuple_order_invariant() -> None:
    t1 = fc.case_version_tuple("2", "20250901", "20001", "2025Q3")
    t2 = fc.case_version_tuple("3", "20260115", "20002", "2026Q1")
    t3 = fc.case_version_tuple("3", "20260115", "20005", "2026Q2")
    assert t1 < t2 < t3


def test_08_indication_classifier_separates_ln_sle_igan_oncology() -> None:
    fl_ln = fc.classify_indications({"LUPUS NEPHRITIS"})
    assert fl_ln["is_ln"] and fl_ln["is_sle_any"] and not fl_ln["is_sle_non_ln"]
    fl_sle = fc.classify_indications({"SYSTEMIC LUPUS ERYTHEMATOSUS"})
    assert fl_sle["is_sle_non_ln"] and not fl_sle["is_ln"]
    fl_onc = fc.classify_indications({"CHRONIC LYMPHOCYTIC LEUKAEMIA", "LUPUS NEPHRITIS"})
    assert fl_onc["is_oncology"]
    fl_igan = fc.classify_indications({"IGA NEPHROPATHY"})
    assert fl_igan["is_igan"] and not fl_igan["is_sle_any"]


def test_09_fisher_or_ci_zero_cell_haldane() -> None:
    st = fc.fisher_or_ci(0, 100, 5, 95)
    assert st["haldane_corrected"] is True
    assert 0.0 < st["ci_low"] < st["or"] < st["ci_high"]
    assert 0.0 <= st["p_value"] <= 1.0


def test_10_mantel_haenszel_simpsons_paradox_correction() -> None:
    # Construct classic Simpson's paradox where crude OR > 2.5 but both strata have OR = 1.0
    strata = [(90, 90, 10, 10), (10, 90, 90, 810)]
    mh = fc.mantel_haenszel_or(strata)
    assert math.isclose(mh["mh_or"], 1.0, rel_tol=1e-3)
    assert mh["mh_p"] > 0.5
    assert mh["n_strata"] == 2


def test_11_programmatic_echo_dedup_collapses_exact_duplicates() -> None:
    cases = [
        {"drug_group": "X", "caseid": "1", "caseversion": "1", "fda_dt": "20260101", "primaryid": "10", "quarter": "2026Q1", "age_yr": 42.0, "sex": "F", "country": "US", "event_dt": "20251201", "pts": {"PNEUMONIA", "PYREXIA"}},
        {"drug_group": "X", "caseid": "2", "caseversion": "2", "fda_dt": "20260102", "primaryid": "11", "quarter": "2026Q1", "age_yr": 42.0, "sex": "F", "country": "US", "event_dt": "20251201", "pts": {"PNEUMONIA", "PYREXIA"}},
        {"drug_group": "X", "caseid": "3", "caseversion": "1", "fda_dt": "20260103", "primaryid": "12", "quarter": "2026Q1", "age_yr": 55.0, "sex": "M", "country": "US", "event_dt": "20251201", "pts": {"PNEUMONIA"}},
    ]
    dedup, echoes = fc.programmatic_echo_dedup(cases)
    assert len(dedup) == 2
    assert len(echoes) == 1
    assert echoes[0]["excess_echo_cases"] == 1
    assert echoes[0]["retained_caseid"] == "2"


def test_12_normalize_ingredient_strips_salts() -> None:
    assert fc.normalize_ingredient("MYCOPHENOLATE MOFETIL") == "MYCOPHENOLATE"
    assert fc.normalize_ingredient("LEVOTHYROXINE SODIUM") == "LEVOTHYROXINE"


def test_12b_extract_canonical_ingredients_ignores_dosage_ratios() -> None:
    assert fc.extract_canonical_ingredients("BELIMUMAB 200 MG/ML") == {"BELIMUMAB"}
    assert fc.extract_canonical_ingredients("BENLYSTA 200MG/1ML AUTOINJECTOR") == {"BELIMUMAB"}
    assert fc.extract_canonical_ingredients("AMOXICILLIN 875 MG / CLAVULANATE POTASSIUM 125 MG") == {"AMOXICILLIN", "CLAVULANATE"}


def test_12c_severe_infection_pt_excludes_noninfectious_pneumonia() -> None:
    assert fc.case_matches_endpoint({"PNEUMONIA"}, set(), "serious_opportunistic_infection") is True
    assert fc.case_matches_endpoint({"PNEUMONIA ASPIRATION"}, set(), "serious_opportunistic_infection") is False
    assert fc.case_matches_endpoint({"HYPERSENSITIVITY PNEUMONITIS"}, set(), "serious_opportunistic_infection") is False


def test_13_date_and_age_parsers_handle_edge_cases() -> None:
    assert fc.parse_faers_date_days("20260115") is not None
    assert fc.parse_faers_date_days("202601") is None
    assert fc.age_to_years("6", "MON") == pytest.approx(0.5)
    assert fc.age_to_years("150", "YR") is None



# =============================================================================
# 2. Genomics, ClinVar, UniProt & GEO Multi-Cohort Empirical Table Invariants
# =============================================================================
def test_14_opentargets_table_separates_genetic_vs_clinical() -> None:
    ot = pd.read_csv(RES / "genomics_opentargets.csv")
    assert len(ot) == 44  # 11 targets x 4 diseases
    apr_igan = ot[(ot["symbol"] == "TNFSF13") & (ot["disease_key"] == "IgAN")].iloc[0]
    baff_sle = ot[(ot["symbol"] == "TNFSF13B") & (ot["disease_key"] == "SLE")].iloc[0]
    assert apr_igan["genetic_association_score"] > 0.70
    assert baff_sle["clinical_known_drug_score"] > 0.90
    assert baff_sle["genetic_association_score"] == 0.0


def test_15_gnomad_constraint_covers_all_11_targets() -> None:
    c = pd.read_csv(RES / "genomics_target_constraint.csv")
    assert len(c) == 11
    assert c["gnomad_lof_loeuf"].notna().all()
    assert c.set_index("symbol").loc["PPP3CA", "gnomad_lof_loeuf"] < 0.5


def test_16_clinvar_strictly_single_gene_pathogenic_only() -> None:
    cv = pd.read_csv(RES / "genomics_clinical_variants.csv")
    assert len(cv) == 97
    sigs = cv["clinical_significance"].str.lower()
    assert not sigs.str.contains("benign|uncertain|conflicting").any()
    assert sigs.str.contains("pathogenic").all()
    assert cv["symbol"].value_counts().to_dict() == {"TNFRSF13B": 45, "IFNAR1": 26, "CD19": 18, "TLR7": 8}
    assert cv["clinvar_uid"].is_unique


def test_17_clinvar_canonical_uniprot_mapping_zero_reference_aa_mismatches() -> None:
    cv = pd.read_csv(RES / "genomics_clinical_variants.csv")
    mapped = cv[cv["aa_position"].notna()]
    assert len(mapped) == 68
    assert mapped["canonical_refseq_np"].astype(str).str.startswith("NP_").all()
    assert (mapped["ref_aa_verified"] == True).all()  # noqa: E712 -- 68/68 canonical reference residues verified
    assert (mapped["ref_aa_expected"] == mapped["uniprot_ref_aa"]).all()  # 0 mismatches
    # Canonical IFNAR1 p.Tyr250Ter must land in Fibronectin type-III domain 3 (231-329), NP_000620.2
    ifn = cv[(cv["symbol"] == "IFNAR1") & (cv["protein_change"] == "p.Tyr250Ter")].iloc[0]
    assert ifn["canonical_refseq_np"] == "NP_000620.2" and ifn["consequence_class"] == "nonsense"
    assert "Fibronectin type-III 3 (231-329)" in ifn["uniprot_mapped_domain"]
    u = pd.read_csv(RES / "uniprot_domain_features.csv")
    fn3 = u[(u["symbol"] == "IFNAR1") & (u["description"] == "Fibronectin type-III 3")].iloc[0]
    assert (int(fn3["start"]), int(fn3["end"])) == (231, 329)
    assert 231 <= int(ifn["aa_position"]) <= 329


def test_18_tnfrsf13b_crd2_zero_missense_ten_truncating() -> None:
    cv = pd.read_csv(RES / "genomics_clinical_variants.csv")
    taci = cv[cv["symbol"] == "TNFRSF13B"]
    assert len(taci) == 45
    assert (taci["consequence_class"] == "missense").sum() == 0  # 0/45 P/LP missense alleles
    crd2 = taci[taci["uniprot_mapped_domain"].astype(str).str.contains(r"TNFR-Cys 2 \(70-104\)")]
    assert len(crd2) == 10  # 10/45 truncating loss-of-function alleles in cysteine-rich domain 2
    assert crd2["consequence_class"].value_counts().to_dict() == {"frameshift": 7, "nonsense": 3}


def test_19_uniprot_domain_features_populated() -> None:
    u = pd.read_csv(RES / "uniprot_domain_features.csv")
    assert len(u) >= 150
    assert set(["TNFSF13B", "TNFSF13", "TNFRSF13B", "IFNAR1", "MS4A1", "TLR7"]).issubset(set(u["symbol"]))


def test_20_geo_311_unique_donors_no_ercb_double_count() -> None:
    gs = pd.read_csv(RES / "geo_cohort_summary.csv").set_index("cohort_id")
    assert len(gs) == 6
    assert int(gs.loc["LN_Tub_GSE32591", "unique_donors_added_to_atlas"]) == 0  # paired ERCB tubule biopsies counted once
    assert int(gs.loc["LN_vs_IgAN_Glom_GSE104948", "unique_donors_added_to_atlas"]) == 27  # 32 shared ERCB LN donors not re-added
    assert int(gs["unique_donors_added_to_atlas"].sum()) == 311
    assert int(gs.loc["SLE_Blood_GSE61635", "n_case_unique"]) == 80
    assert "79 SLE donors vs 80 distinct GSM donor prefixes" in str(gs.loc["SLE_Blood_GSE61635", "dedup_audit_note"])
    xw = pd.read_csv(RES / "geo_sample_donor_crosswalk.csv")
    assert len(xw) >= 600 and xw["retained_for_analysis"].dtype == bool
    assert int(xw.loc[xw["retained_for_analysis"], "parsed_donor_id"].nunique()) == 311


def test_21_geo_pathway_bh_fdr_and_cis_valid() -> None:
    gp = pd.read_csv(RES / "geo_pathway_validation.csv")
    assert len(gp) >= 110
    assert (gp["ci_low"] <= gp["log2fc"]).all()
    assert (gp["log2fc"] <= gp["ci_high"]).all()
    assert ((gp["bh_fdr_q"] >= 0.0) & (gp["bh_fdr_q"] <= 1.0)).all()


def test_22_geo_module_dissociation_ifn_vs_baff_april_verified() -> None:
    gd = pd.read_csv(RES / "geo_module_dissociation.csv").set_index("cohort_id")
    assert gd.loc["SLE_Blood_GSE61635", "within_case_spearman_ifn_vs_baff"] > 0.70
    assert gd.loc["SLE_PBMC_GSE121239", "within_case_spearman_ifn_vs_baff"] > 0.70
    assert gd.loc["LN_Glom_GSE32591", "adj_ifn_beta"] > 0.90
    assert gd.loc["LN_vs_IgAN_Glom_GSE104948", "adj_ifn_p"] < 0.01


def test_23_gse93798_igan_honest_reporting_uncoupled_and_nonsignificant_adjusted_plasma() -> None:
    g = pd.read_csv(RES / "geo_module_dissociation.csv").set_index("cohort_id").loc["IgAN_Glom_GSE93798"]
    assert _hu(g["ifn_delta_z"], 2) == "0.79" and float(g["ifn_p"]) == pytest.approx(0.0005, abs=1e-4)
    assert _hu(g["adj_ifn_beta"], 2) == "0.88" and float(g["adj_ifn_p"]) == pytest.approx(0.0085, abs=5e-4)
    assert _hu(g["adj_plasma_beta"], 2) == "0.60" and float(g["adj_plasma_p"]) == pytest.approx(0.066, abs=1e-3)  # 0.595 rounds half-up
    assert float(g["adj_plasma_p"]) > 0.05  # cell-adjusted plasma signal is NOT significant
    assert _hu(g["within_case_spearman_ifn_vs_plasma"], 2) == "0.09"
    assert _hu(g["within_case_spearman_ifn_vs_baff"], 2) == "0.04"
    assert math.isnan(float(g["april_delta_z"]))  # TNFSF13 probe absent on this platform


# =============================================================================
# 3. 2026 DailyMed SPL & 9-Quarter FAERS Empirical Invariants
# =============================================================================
def test_24_dailymed_all_7_labels_verified() -> None:
    lbl = pd.read_csv(RES / "fda_label_warnings.csv").set_index("brand")
    expected = {"BENLYSTA", "SAPHNELO", "LUPKYNIS", "GAZYVA", "VOYXACT", "TRUTAKNA", "UPLIZNA"}
    assert set(lbl.index) == expected
    assert bool(lbl.loc["BENLYSTA", "warn_depression_suicidality"]) is True
    assert bool(lbl.loc["SAPHNELO", "warn_herpes_zoster"]) is True
    assert bool(lbl.loc["LUPKYNIS", "has_boxed_warning"]) is True
    assert bool(lbl.loc["LUPKYNIS", "ddi_cyp3a4"]) is True
    assert bool(lbl.loc["GAZYVA", "has_boxed_warning"]) is True
    assert bool(lbl.loc["GAZYVA", "warn_hypertension"]) is False  # IRR symptom only, not a Section 5 HTN warning


def test_25_faers_global_two_pass_dedup_exact_counts() -> None:
    s = json.loads((RES / "faers_summary.json").read_text(encoding="utf-8"))
    assert s["n_quarters"] == 9
    assert s["raw_demo_rows"] == 3_674_893
    assert s["official_delete_ids"] == 45_569 and s["deleted_demo_rows_excluded"] == 17_400
    assert s["superseded_rows_removed"] == 433_887
    assert s["unique_global_cases"] == 3_223_606
    assert s["focal_deduped_cases_total"] == 23_880
    assert s["echo_clusters_detected"] == 160 and s["distinct_echo_signatures_total"] == 55 and s["distinct_dropped_echo_caseids_total"] == 71


def test_26_faers_obinutuzumab_pure_ln_vs_pooled_attribution() -> None:
    demo = pd.read_csv(RES / "faers_cohort_demographics.csv").set_index("cohort_id")
    assert int(demo.loc["OBINUTUZUMAB_LN_SLE", "n_excluded_oncology"]) == 3432
    assert int(demo.loc["OBINUTUZUMAB_LN_SLE", "n_cases"]) == 244  # pooled LN + SLE
    assert int(demo.loc["OBINUTUZUMAB_LN_ONLY", "n_cases"]) == 184  # standalone pure LN
    assert float(demo.loc["OBINUTUZUMAB_LN_SLE", "median_age_yr"]) < 45.0
    a = json.loads((RES / "faers_summary.json").read_text(encoding="utf-8"))["obinutuzumab_cohort_pt_audit"]
    assert (a["pooled_ln_sle_standalone"]["n_cases"], a["pooled_ln_sle_standalone"]["agranulocytosis"], a["pooled_ln_sle_standalone"]["neutropenia"]) == (244, 19, 10)
    assert (a["pure_ln_standalone"]["n_cases"], a["pure_ln_standalone"]["agranulocytosis"], a["pure_ln_standalone"]["neutropenia"]) == (184, 13, 8)
    # Disjoint contrast arms: n = 167 vs belimumab and n = 172 vs voclosporin, attributed separately from pooled counts
    assert (a["pure_ln_disjoint_vs_belimumab"]["n_cases"], a["pure_ln_disjoint_vs_belimumab"]["agranulocytosis"], a["pure_ln_disjoint_vs_belimumab"]["neutropenia"]) == (167, 13, 7)
    assert a["pure_ln_disjoint_vs_voclosporin"]["n_cases"] == 172


def test_27_faers_robust_core_signals_and_simpsons_paradox() -> None:
    h2h = pd.read_csv(RES / "faers_head_to_head_endpoints.csv")

    def row(cid: str, ep: str) -> pd.Series:
        return h2h[(h2h["contrast_id"] == cid) & (h2h["endpoint_key"] == ep)].iloc[0]

    hz = row("SLE_nonLN_Anifrolumab_vs_Belimumab", "herpes_zoster_pure")
    dep = row("SLE_nonLN_Anifrolumab_vs_Belimumab", "depression_suicidality")
    fat = row("SLE_nonLN_Anifrolumab_vs_Belimumab", "fatal_outcome")
    htn = row("LN_Voclosporin_vs_Belimumab", "hypertension_crisis")
    assert hz["region_mh_or"] > 1.3 and hz["region_mh_p"] < 0.05 and round(float(hz["region_mh_or"]), 2) == 1.61
    assert dep["region_mh_or"] < 0.6 and dep["region_mh_p"] < 0.01
    assert fat["crude_or"] > 2.0 and fat["region_mh_p"] > 0.20  # Geographic attenuation: crude 2.60 -> region MH-OR 1.08
    assert round(float(fat["crude_or"]), 2) == 2.60 and round(float(fat["region_mh_or"]), 2) == 1.08
    assert htn["region_mh_or"] > 5.0 and htn["reporter_mh_or"] > 5.0
    assert (int(htn["a_events"]), int(htn["a_total"]), int(htn["b_events"]), int(htn["b_total"])) == (662, 5275, 10, 428)
    # Pure-LN obinutuzumab contrasts: disjoint denominators attributed per comparator
    ob_b = row("LN_ONLY_Obinutuzumab_vs_Belimumab", "infusion_hypersensitivity")
    ob_v = row("LN_ONLY_Obinutuzumab_vs_Voclosporin", "infusion_hypersensitivity")
    assert (int(ob_b["a_total"]), int(ob_b["b_total"])) == (167, 490)
    assert (int(ob_v["a_total"]), int(ob_v["b_total"])) == (172, 5414)
    assert round(float(ob_v["region_mh_or"]), 2) == 8.91


def test_28_faers_sensitivity_strata_drug_entry_and_post_approval_present() -> None:
    sa = pd.read_csv(RES / "faers_sensitivity_audit.csv")
    assert {"Drug_Entry_Only_Indication", "Init_FDA_PostWindow", "Serious_Only", "Echo_Deduped", "Region_MH_Stratified", "Reporter_MH_Stratified"}.issubset(set(sa["sensitivity_stratum"]))

    def de(cid: str) -> pd.Series:
        return sa[(sa["contrast_id"] == cid) & (sa["endpoint_key"] == "infusion_hypersensitivity") & (sa["sensitivity_stratum"] == "Drug_Entry_Only_Indication")].iloc[0]

    assert (int(de("LN_ONLY_Obinutuzumab_vs_Belimumab")["a_total"]), int(de("LN_ONLY_Obinutuzumab_vs_Belimumab")["b_total"])) == (158, 422)
    assert (int(de("LN_ONLY_Obinutuzumab_vs_Voclosporin")["a_total"]), int(de("LN_ONLY_Obinutuzumab_vs_Voclosporin")["b_total"])) == (165, 5411)
    ser = sa[(sa["contrast_id"] == "LN_ONLY_Obinutuzumab_vs_Belimumab") & (sa["endpoint_key"] == "infusion_hypersensitivity") & (sa["sensitivity_stratum"] == "Serious_Only")].iloc[0]
    assert float(ser["p_value"]) > 0.05  # serious-only attenuation reported honestly
    disj = json.loads((RES / "faers_summary.json").read_text(encoding="utf-8"))["disjoint_contrasts"]["SLE_nonLN_Anifrolumab_vs_Belimumab"]
    assert (disj["n_a"], disj["drug_entry_n_a"], disj["n_b"], disj["drug_entry_n_b"]) == (1059, 1047, 5317, 5276)


def test_29_faers_ddi_negative_controls_non_vacuous_null_and_pre_split_echo_dedup() -> None:
    ddi = pd.read_csv(RES / "faers_ddi_forensics.csv")
    ncs = ddi[ddi["test_role"].str.startswith("Negative_Control")]
    assert len(ncs) == 2
    assert (ncs["with_comed_total"] >= 50).all()
    assert (ncs["with_comed_events"] >= 1).all()  # strictly non-vacuous
    assert (ncs["ddi_p"] > 0.20).all()  # null calibration confirmed
    assert "n_poly_echo_dropped" in ddi.columns and (ddi["n_poly_echo_dropped"] >= 0).all()
    # Echo dedup happens on the combined arm before the co-drug split: with + without == echo-deduped polypharmacy total
    assert ((ddi["with_comed_total"] + ddi["without_comed_total"]) == ddi["n_poly_total"]).all()


def test_30_faers_sibeprenlimab_first_wave_profile() -> None:
    demo = pd.read_csv(RES / "faers_cohort_demographics.csv").set_index("cohort_id")
    sib = demo.loc["SIBEPRENLIMAB_POSTLAUNCH_ALL"]
    assert int(sib["n_cases"]) == 671
    assert float(sib["pct_serious"]) == pytest.approx(15.5, abs=0.05)  # 84.5% non-serious overall
    assert 100.0 - float(sib["pct_serious"]) == pytest.approx(84.5, abs=0.05)
    top = json.loads((RES / "faers_summary.json").read_text(encoding="utf-8"))["sibeprenlimab_top_pts"]
    assert "injection site" in json.dumps(top[0]).lower()  # led by local injection-site reactions


def test_31_faers_duration_deterministic_and_never_claims_onset() -> None:
    dur = pd.read_csv(RES / "faers_duration_summary.csv")
    assert (dur["label_note"].str.contains("start-to-stop/receipt duration")).all()
    assert not dur["label_note"].str.contains("onset", case=False).any()
    d = dur.set_index("cohort_id")
    expected = {
        "BELIMUMAB_SLE_ALL": (907, 5849, 166.0),
        "ANIFROLUMAB_SLE_ALL": (518, 1144, 275.5),
        "VOCLOSPORIN_LN": (3990, 5424, 412.0),
        "SIBEPRENLIMAB_POSTLAUNCH_ALL": (27, 671, 85.0),
    }
    for cid, (nv, nt, med) in expected.items():
        assert (int(d.loc[cid, "n_with_valid_dates"]), int(d.loc[cid, "n_total_cases"]), float(d.loc[cid, "median_start_to_stop_or_receipt_days"])) == (nv, nt, med)
    assert int(d.loc["ATACICEPT_POSTLAUNCH_ALL", "n_with_valid_dates"]) == 0  # 0/1: no inference


def test_32_decimal_round_half_up_percentages_and_belimumab_or_not_inverted() -> None:
    assert _hu(662 / 5275 * 100, 1) == "12.5"
    assert _hu(160 / 671 * 100, 1) == "23.8"
    assert _hu(657.55, 1) == "657.6"  # binary float formatting would give 657.5
    assert _hu(1047 / 1059 * 100, 1) == "98.9"
    h2h = pd.read_csv(RES / "faers_head_to_head_endpoints.csv")

    def inv(cid: str) -> str:
        r = h2h[(h2h["contrast_id"] == cid) & (h2h["endpoint_key"] == "depression_suicidality")].iloc[0]
        return _hu(1.0 / float(r["region_mh_or"]), 2)

    assert inv("SLE_nonLN_Anifrolumab_vs_Belimumab") == "2.66"
    assert inv("LN_Voclosporin_vs_Belimumab") == "4.55"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "region MH-OR 2.66 vs SLE anifrolumab; 4.55 vs LN voclosporin" in readme
    assert "depression/suicidality reporting on belimumab" in readme  # direction is belimumab-high, never inverted


# =============================================================================
# 4. 3D PDB Structural Forensics & RDKit Benchmark Invariants
# =============================================================================
def test_33_pdb_all_13_structures_audited_including_apo_4qxg_and_unreported_8y31_ph() -> None:
    ps = pd.read_csv(RES / "pdb_structure_summary.csv").set_index("pdb_id")
    expected = {"8ZUJ", "8ZUK", "5Y9J", "1XU1", "1XU2", "4ZCH", "8Y31", "3SE3", "4QXG", "6Y97", "6VJA", "3ODI", "3ODL"}
    assert set(ps.index) == expected
    assert "apo" in str(ps.loc["4QXG", "assembly_and_construct_note"]).lower()
    assert int(ps.loc["3SE3", "covalent_glycan_residues"]) >= 1
    assert ps.loc["8Y31", "crystallization_ph"] == "Unreported (X-ray)"
    for cryo in ("8ZUJ", "8ZUK", "6Y97", "6VJA"):
        assert str(ps.loc[cryo, "crystallization_ph"]).startswith("N/A")


def test_34_pdb_bsa_values_4zch_corrected_and_half_up_6vja() -> None:
    pi = pd.read_csv(RES / "pdb_interface_sasa_summary.csv").set_index("interface_id")
    assert _hu(float(pi.loc["4ZCH_APRIL_vs_BAFF12", "bsa_with_glycan_a2"]), 1) == "1725.5"
    assert _hu(float(pi.loc["6VJA_CD20_Rituximab_Fab1", "bsa_with_glycan_a2"]), 1) == "657.6"
    flap, rec = float(pi.loc["8ZUJ_BAFF_Pentagon_Flap", "bsa_with_glycan_a2"]), float(pi.loc["8ZUJ_BAFF_BAFFR", "bsa_with_glycan_a2"])
    assert (_hu(flap, 1), _hu(rec, 1), _hu(flap / rec, 2)) == ("869.6", "493.5", "1.76")
    assert _hu(float(pi.loc["8ZUK_TRAF3_BAFFR", "bsa_with_glycan_a2"]), 1) == "931.8"  # TRAF3-bound flat hexagonal cluster
    assert float(pi.loc["8ZUK_TRAF3_BAFFR", "bsa_with_glycan_a2"]) > float(pi.loc["8ZUJ_BAFF_BAFFR", "bsa_with_glycan_a2"])


def test_35_pdb_belimumab_standardized_clash_ranges_8zuj() -> None:
    sup = pd.read_csv(RES / "pdb_superposition_clashes.csv").set_index("superposition_id")
    note = str(sup.loc["5Y9J_Belimumab_vs_8ZUJ_Neighbor_Trimer", "geometric_metric_note"])
    # BAFFR clashes across D/E/F = 178-372; neighboring-trimer clashes on flap-engaged E/F = 106-109 (never 109-178)
    assert re.search(r"D:pent<2\.5A=0\(.*?\)/BAFFR<2\.5A=178", note)
    assert re.search(r"E:pent<2\.5A=106\(.*?\)/BAFFR<2\.5A=363", note)
    assert re.search(r"F:pent<2\.5A=109\(.*?\)/BAFFR<2\.5A=372", note)
    assert int(sup.loc["5Y9J_Belimumab_onto_8ZUJ_BAFF_BAFFR", "clashes_lt_2p5a"]) == 178
    assert int(sup.loc["5Y9J_Belimumab_vs_8ZUJ_Neighbor_Trimer", "clashes_lt_2p5a"]) == 109
    assert int(sup.loc["5Y9J_Belimumab_onto_4ZCH_BAFF1_148_293", "clashes_lt_2p5a"]) == 0  # spares APRIL subunit


def test_36_pdb_cd20_ecl2_jaccard_11_of_18_and_type_ii_tilt() -> None:
    sup = pd.read_csv(RES / "pdb_superposition_clashes.csv").set_index("superposition_id")
    cd20 = sup.loc["6Y97_Obinutuzumab_vs_6VJA_Rituximab_on_CD20"]
    assert (int(cd20["shared_epitope_residues"]), int(cd20["union_epitope_residues"])) == (11, 18)
    assert float(cd20["jaccard_epitope_overlap"]) == pytest.approx(11 / 18, abs=5e-4)  # 0.611
    assert round(float(cd20["jaccard_epitope_overlap"]), 3) == 0.611
    assert "142-188" in str(cd20["geometric_metric_note"])
    assert (float(cd20["tilt_obi_deg"]), float(cd20["tilt_rtx_deg"])) == (17.8, 47.8)
    assert int(cd20["clashes_lt_2p5a"]) > 500


def test_37_pdb_voclosporin_e_vs_z_exact_atom_matched_displacement() -> None:
    sup = pd.read_csv(RES / "pdb_superposition_clashes.csv").set_index("superposition_id")
    v = sup.loc["3ODI_VoclosporinE_vs_3ODL_VoclosporinZ"]
    assert float(v["jaccard_epitope_overlap"]) == pytest.approx(1.0)
    assert float(v["exact_atom_matched_max_shift_a"]) == pytest.approx(1.25, abs=0.005)
    assert float(v["nearest_neighbor_max_shift_a"]) == pytest.approx(0.98, abs=0.005)
    assert float(v["exact_atom_matched_max_shift_a"]) > float(v["nearest_neighbor_max_shift_a"])  # nearest-neighbor under-reports


def test_38_pdb_core_biophysics_orderings() -> None:
    pi = pd.read_csv(RES / "pdb_interface_sasa_summary.csv").set_index("interface_id")
    sup = pd.read_csv(RES / "pdb_superposition_clashes.csv").set_index("superposition_id")
    assert pi.loc["8ZUJ_BAFF_Pentagon_Flap", "bsa_with_glycan_a2"] > pi.loc["8ZUJ_BAFF_BAFFR", "bsa_with_glycan_a2"]
    assert pi.loc["6Y97_CD20_Obinutuzumab", "bsa_with_glycan_a2"] > pi.loc["6VJA_CD20_Rituximab_Fab1", "bsa_with_glycan_a2"]
    assert sup.loc["5Y9J_Belimumab_onto_8ZUJ_BAFF_BAFFR", "clashes_lt_2p5a"] > 100
    assert sup.loc["5Y9J_Belimumab_vs_8ZUJ_Neighbor_Trimer", "clashes_lt_2p5a"] > 50
    assert sup.loc["8Y31_QX006N_onto_3SE3_IFNa2_IFNAR1", "clashes_lt_2p5a"] > 100


def test_39_rdkit_12_reference_compounds_with_chembl_ids_and_corrected_cyp3a4_notes() -> None:
    df = pd.read_csv(RES / "rdkit_reference_compounds.csv")
    assert len(df) == 12
    assert "chembl_id" in df.columns and df["chembl_id"].astype(str).str.fullmatch(r"CHEMBL\d+").all()
    assert (df["pains_alerts"] == 0).all()
    assert set(["Voclosporin", "Enpatoran", "Afimetoran", "Iptacopan", "Sparsentan", "Atrasentan", "Finerenone"]).issubset(set(df["compound"]))
    d = df.set_index("compound")
    assert d.loc["Enpatoran", "chembl_id"] == "CHEMBL4802159"
    assert (_hu(float(d.loc["Enpatoran", "mw"]), 1), _hu(float(d.loc["Enpatoran", "qed"]), 2)) == ("320.3", "0.88")
    assert "Contraindicated with strong CYP3A4 inhibitors" in d.loc["Voclosporin", "cyp3a4_ddi_profile"]  # LUPKYNIS label
    assert "not boxed contraindication" in d.loc["Sparsentan", "cyp3a4_ddi_profile"]  # FILSPARI: avoid, not contraindicated


def test_40_rdkit_6_enpatoran_mmps_strict_compliance() -> None:
    df = pd.read_csv(RES / "rdkit_enpatoran_mmp_hypotheses.csv")
    mmps = df[df["analog_id"] != "Enpatoran (Parent)"]
    assert len(mmps) == 6
    assert mmps["ro5_pass"].all()
    assert mmps["veber_pass"].all()
    assert (mmps["tpsa"] <= 140.0).all()
    assert (mmps["rotb"] <= 10).all()
    assert (mmps["pains_alerts"] == 0).all()
    assert (mmps["brenk_alerts"] == 0).all()
    assert (mmps["n_unassigned_chiral"] == 0).all()
    assert mmps["core_smarts_preserved"].all()
    assert mmps["measurement_status"].str.contains("Unmeasured in-silico").all()


# =============================================================================
# 5. Manuscript, References, Figures, PDF & Repo Portability Invariants
# =============================================================================
def _split_refs(txt: str) -> tuple[str, str]:
    body, refs = txt.split("\n## References", 1)
    return body, refs


def _expand_cites(group: str) -> list[int]:
    out: list[int] = []
    for seg in group.split(","):
        lo, _, hi = seg.strip().replace("–", "-").partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def test_41_pubmed_references_live_errata_tagged_and_zero_et_al_errors() -> None:
    data = json.loads((RES / "pubmed_references_live.json").read_text(encoding="utf-8"))
    assert len(data["pubmed"]) >= 30
    assert len(data["zenodo_lineage"]) == 6
    for rec in data["pubmed"]:
        assert "et al.." not in rec["formatted"]
        if rec["n_authors"] <= 6:
            assert "et al" not in rec["authors"]
        for bad in ("Retracted Publication", "Published Erratum"):
            assert bad not in rec["publication_types"]
    aur = [r for r in data["pubmed"] if r["pmid"] == "33971155"][0]
    assert aur["errata_pmids"] == ["34062140"] and "[Erratum in PMID: 34062140]" in aur["formatted"]  # automatic ErratumIn tagging


def test_42_strict_sequential_vancouver_citations_zero_uncited_zero_raw_inline_ids() -> None:
    body, refs = _split_refs(MS_PATH.read_text(encoding="utf-8"))
    body = body.split("\n## Abstract", 1)[1]  # header ORCID link is not a citation
    ref_nums = [int(m.group(1)) for m in re.finditer(r"^(\d+)\.\s", refs, flags=re.M)]
    assert ref_nums == list(range(1, len(ref_nums) + 1)) and len(ref_nums) == 41
    first_seen: list[int] = []
    for g in re.findall(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]", body):
        for k in _expand_cites(g):
            if k not in first_seen:
                first_seen.append(k)
    assert first_seen == ref_nums  # in order of first appearance: [1]..[N], 0 uncited
    assert not re.search(r"PMID:\s?\d", body)  # 0 raw inline PMID: tags in the body
    assert "doi:10.5281/zenodo." not in body  # 0 raw inline Zenodo DOIs in the body
    pmids = dict((int(m.group(1)), m.group(2)) for m in re.finditer(r"^(\d+)\..*?PMID:(\d+)", refs, flags=re.M))
    for pmid in ("33971155", "39460694", "41910396", "42912669", "41789864"):  # AURORA 1, ALIGN, APPLAUSE-IgAN, povetacicept, ALLEGORY
        assert pmid in pmids.values()
    assert "[Erratum in PMID: 34062140]" in refs


def test_43_manuscript_prose_hygiene_title_abstract_and_run_ons() -> None:
    txt = MS_PATH.read_text(encoding="utf-8")
    assert "₂" not in txt  # zero Unicode subscript 2
    assert "log<sub>2</sub>" in txt
    title = re.search(r"^#\s+(.+)$", txt, flags=re.M).group(1)
    assert len(title.split()) <= 18
    assert not re.search(r"PDB|J\.\s|Nature|Lancet|AI-|LLM", title)
    abs_m = re.search(r"^##\s+Abstract\s*\n(.*?)(?=\n##\s+|\n>|\n---)", txt, flags=re.S | re.M)
    assert abs_m is not None
    assert 150 <= len(abs_m.group(1).split()) <= 250
    assert "Significance & Key Takeaways" in txt and txt.count("\n> - **") == 3  # 3-bullet Significance box
    prose = txt.split("## Data & Code Availability")[0]
    prose_clean = "\n".join(l for l in prose.splitlines() if not l.lstrip().startswith(("|", "#", ">", "---")))
    assert "`" not in prose  # zero backticks in Title, Abstract, Introduction, Results, Discussion, Limitations, Methods
    for para in re.split(r"\n{2,}", prose_clean):
        if para.lstrip().startswith(("**Author", "**ORCID", "**Date", "**Code", "**Companion", "**Keywords", "![Figure", "**Figure", "**Table")):
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para.strip()):
            assert len(sent.split()) <= 70, f"Run-on sentence ({len(sent.split())} words): {sent[:90]}"


def test_44_manuscript_headline_numbers_match_results_tables() -> None:
    txt = MS_PATH.read_text(encoding="utf-8")
    for needle in (
        "311 unique donor prefixes", "80 distinct GSM", "79 SLE donors", "68 protein-coding alleles", "0/45 missense", "10/45: 7 frameshift, 3 nonsense",
        "p.Tyr250Ter", "Fibronectin type-III domain 3 (residues 231–329",
        "Δz = +0.79, *p* = 0.0005; cell-adjusted β = +0.88, *p* = 0.0085", "non-significant cell-adjusted β = +0.60, *p* = 0.066",
        "*ρ* = +0.09, *p* = 0.701", "*ρ* = +0.04, *p* = 0.880",
        "3,223,606", "98.9% [1,047/1,059]", "98.3% in full non-LN anifrolumab", "662/5275 (12.5%)",
        "*n* = 167 vs 490", "*n* = 172 vs 5,414", "86/244 [35.2%]", "47 [25.5%]",
        "84.5% non-serious; 15.5% serious", "led by local injection-site reactions", "Targeted Severe-Inf. PTs",
        "1725.5 Å²", "strict ECL2 142–188 Jaccard 0.61, 11/18", "max 1.25 Å", "657.6 Å² for Fab 1; 655.4 Å² for Fab 2",
        "PDB 8ZUJ", "PDB 8ZUK", "TRAF3-bound flat hexagonal", "178–372", "106–109",
    ):
        assert needle in txt, f"Missing manuscript fact: {needle}"
    assert "109–178" not in txt  # never the non-standardized clash range
    assert "pH unreported" in txt


def test_45_table_and_figure_layout_invariants() -> None:
    txt = MS_PATH.read_text(encoding="utf-8")
    assert txt.index("![Figure 3]") < txt.index("**Table 5.")  # Figure 3 immediately BEFORE Table 5
    assert txt.index("**Table 5.") - txt.index("![Figure 3]") < 2500
    assert "*PPP3CA* (Calcineurin A)" in txt  # Table 1 'Calcineurin A' spacing
    assert "Plasma/IgA Δz (*p*)" in txt and "N/P = *TNFSF13B* probe not profiled" in txt  # Table 2
    assert "Region MH-OR<br>(95% CI; *p*)" in txt and "Reporter MH-OR<br>(95% CI; *p*)" in txt  # Table 3 95% CIs on MH-ORs
    assert "Region MH-OR<br>(*p*)" in txt  # Table 4 region_mh_or column
    assert "CF<sub>3</sub> → CHF<sub>2</sub>" in txt and "C2-CH<sub>3</sub>" in txt  # Table 6 HTML subscripts
    t3 = txt.split("**Table 3.", 1)[1].split("### 2.4", 1)[0]
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in t3.splitlines() if ln.startswith("| ") and "Safety Endpoint" not in ln and ":---" not in ln]
    assert len(rows) == 15
    for contrast, endpoint, events, *_ in rows:
        assert "<br>" not in endpoint  # endpoint labels stay on one line
        for cell in (contrast, events):  # controlled line breaks: never a single-word orphan line
            assert all(len(seg.split()) >= 2 for seg in cell.split("<br>")), f"Orphan wrap in Table 3 cell: {cell}"


def test_46_all_4_figures_exist_at_400_dpi_and_figure_script_reads_no_cache() -> None:
    import struct

    for fn in [
        "fig1_genetics_and_transcriptomics.png",
        "fig2_faers_sle_ln_igan_safety.png",
        "fig3_pdb_structural_superposition.png",
        "fig4_oral_modality_and_mmp_benchmark.png",
    ]:
        p = FIGS / fn
        assert p.exists() and p.stat().st_size > 100_000
        head = p.read_bytes()[:24]
        assert head[:8] == b"\x89PNG\r\n\x1a\n"
        w, h = struct.unpack(">II", head[16:24])
        assert (w, h) == (3080, 1980)  # 7.7 x 4.95 in @ 400 dpi
    fscript = (SCRIPTS / "05_generate_figures.py").read_text(encoding="utf-8")
    assert ".cache" not in fscript
    assert "ROUND_HALF_UP" in fscript  # figure labels use the same exact-decimal rounding as the manuscript tables


def test_47_pdf_compiled_balanced_pages_metadata_and_no_half_blank_pages() -> None:
    assert PDF_PATH.exists() and PDF_PATH.stat().st_size > 1_000_000
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open(PDF_PATH)
    try:
        assert 10 <= doc.page_count <= 12
        meta = doc.metadata
        title = re.search(r"^#\s+(.+)$", MS_PATH.read_text(encoding="utf-8"), flags=re.M).group(1).strip()
        assert meta["title"] == title and meta["author"] == "Jacob M. Bailey" and "BAFF/APRIL/CD20" in meta["subject"]
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=72, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            band = arr[int(pix.height * 0.06): int(pix.height * 0.93)]
            rows = np.where(np.any(band < 245, axis=(1, 2)))[0]
            blank = (1.0 - (rows[-1] + 1) / band.shape[0]) * 100.0 if len(rows) else 100.0
            assert blank < 35.0, f"PDF page {i} is {blank:.1f}% blank"
    finally:
        doc.close()


def test_48_zero_hardcoded_local_paths_or_secrets_in_tracked_files() -> None:
    # Mirrors the .github/workflows/verify.yml hygiene scanner; the secret literal is split so this file never self-matches.
    skip = {".cache", "__pycache__", ".git", ".pytest_cache", ".github"}
    path_rx = re.compile("(" + "/Us" + "ers/[A-Za-z0-9._-]+|" + "/ho" + "me/[A-Za-z0-9._-]+|C:\\\\Us" + "ers\\\\[A-Za-z0-9._-]+)")
    secret_rx = re.compile(r"(gho_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|" + "BEGIN " + "PRIVATE KEY)")
    scanned = 0
    for p in ROOT.rglob("*"):
        if any(s in p.parts for s in skip) or not p.is_file() or p.name == "PI_Outreach_Email_Draft.md":
            continue
        if p.suffix.lower() in {".py", ".md", ".csv", ".json", ".cff", ".yml", ".yaml", ".txt"}:
            t = p.read_text(encoding="utf-8", errors="replace")
            assert not path_rx.search(t), f"Hardcoded local path in {p}"
            assert not secret_rx.search(t), f"Secret literal in {p}"
            scanned += 1
    assert scanned >= 40
    wf = (ROOT / ".github" / "workflows" / "verify.yml").read_text(encoding="utf-8")
    assert "PI_Outreach_Email_Draft.md" in wf  # CI refuses a committed private outreach draft


def test_49_gitignore_protects_cache_and_outreach_draft() -> None:
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for req in (".cache", "__pycache__", "*.pyc", ".DS_Store", "PI_Outreach_Email_Draft.md"):
        assert req in gi


def test_50_local_outreach_draft_is_concise_plain_and_draft_only() -> None:
    draft = ROOT / "PI_Outreach_Email_Draft.md"
    if not draft.exists():
        pytest.skip("Local-only, gitignored outreach draft is absent in CI")
    t = draft.read_text(encoding="utf-8")
    assert "DO_NOT_SEND_OUTREACH_FROZEN_DRAFT_ONLY" in t and "`" not in t
    blocks = re.findall(r"^## Draft \d.*?\n(.*?)(?=\n---|\Z)", t, flags=re.S | re.M)
    assert len(blocks) == 3
    bodies = [re.search(r"Dear .*?,\n\n(.*?)\n\nBest regards", b, flags=re.S).group(1) for b in blocks]
    assert all(len(b.split()) <= 110 for b in bodies)
    morand, lee, rovin = bodies
    assert all(k in morand for k in ("WILLOW Cohort A", "320.3 Da", "QED 0.88", "six unmeasured in-silico", "n = 80 and n = 65", "311-donor", "1.08", "hypothesis-generating"))
    assert all(k in lee for k in ("8ZUJ", "8ZUK", "TRAF3-induced flat hexagonal", "178–372", "106–109", "subunits E and F"))
    assert all(k in rovin for k in ("172 vs 5,414", "165 vs 5,411", "8.91", "4.09", "5,275 vs 428", "10.87", "642 IgAN", "84.5% non-serious overall (15.5% serious)", "OR 3.83", "OR 2.16", "OR 2.29", "hypothesis-generating"))


def test_51_baff_flap_jaccard_and_table1_unqueried_genes() -> None:
    sup = pd.read_csv(RES / "pdb_superposition_clashes.csv").set_index("superposition_id")
    flap = sup.loc["5Y9J_Belimumab_vs_8ZUJ_Neighbor_Trimer"]
    assert int(flap["shared_epitope_residues"]) == 7 and int(flap["union_epitope_residues"]) == 35
    assert float(flap["jaccard_epitope_overlap"]) == pytest.approx(0.20, abs=1e-3)
    md = (ROOT / "B_Cell_IFNAR1_Lupus_IgAN_Atlas_Preprint.md").read_text(encoding="utf-8")
    assert md.count("| Not queried |") == 5
    assert "657.6 Å² for Fab 1; 655.4 Å² for Fab 2" in md
    assert "GWAS causality" not in md and "human genetic causality" not in md and "consumer uptake" not in md and "sibeprenlimab uptake" not in md and "completely uncoupled" not in md
