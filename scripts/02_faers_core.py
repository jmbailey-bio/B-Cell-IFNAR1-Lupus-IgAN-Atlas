#!/usr/bin/env python3
"""Cycle 7 Script 02: Core FAERS Pharmacovigilance, OpenFDA Error-Handling,
Exact Mantel-Haenszel Stratification, Normalized-Ingredient DDI & Echo-Audit Engine.

Portable, zero hardcoded local paths, designed for full offline unit testing.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import requests
from scipy import stats

HEADERS = {"User-Agent": "B-Cell-IFNAR1-Lupus-IgAN-Atlas/1.0 (academic-research)"}

# Strict OpenFDA API helper (distinguishes NOT_FOUND "No matches found" from true errors)
def openfda_fetch_json(
    url: str,
    timeout: int = 20,
    max_retries: int = 3,
    session: Any = None,
) -> dict[str, Any]:
    """Fetch JSON from OpenFDA Drug Event API with strict error separation.

    - HTTP 404 with error.code == 'NOT_FOUND' and 'No matches found' -> returns {'meta': {'results': {'total': 0}}, 'results': []}
    - HTTP 404 with 'ENDPOINT_NOT_FOUND' or any other error -> raises RuntimeError
    - Missing meta.results.total on 200 without results -> raises RuntimeError
    - Retries transient 429/5xx up to max_retries then raises RuntimeError.
    """
    getter = session.get if session is not None else requests.get
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = getter(url, headers=HEADERS, timeout=timeout)
            status = int(resp.status_code)
            try:
                payload = resp.json()
            except Exception as exc:
                raise RuntimeError(f"OpenFDA non-JSON response (HTTP {status}): {exc}") from exc

            if status == 404:
                err = payload.get("error") or {}
                code = str(err.get("code", "")).upper()
                msg = str(err.get("message", ""))
                if code == "NOT_FOUND" and "no matches found" in msg.lower():
                    return {"meta": {"results": {"total": 0}}, "results": [], "not_found_zero": True}
                raise RuntimeError(f"OpenFDA 404 error ({code}): {msg}")

            if status in {429, 500, 502, 503, 504}:
                last_err = RuntimeError(f"OpenFDA transient HTTP {status}")
                time.sleep(0.5 * (attempt + 1))
                continue

            if status >= 400:
                err = payload.get("error") or {}
                raise RuntimeError(f"OpenFDA HTTP {status} ({err.get('code', '')}): {err.get('message', '')}")

            if "error" in payload:
                err = payload["error"]
                code = str(err.get("code", "")).upper()
                msg = str(err.get("message", ""))
                if code == "NOT_FOUND" and "no matches found" in msg.lower():
                    return {"meta": {"results": {"total": 0}}, "results": [], "not_found_zero": True}
                raise RuntimeError(f"OpenFDA payload error ({code}): {msg}")

            # Validate meta.results.total for non-count queries or results presence for count queries
            if "count=" not in url:
                total = (payload.get("meta") or {}).get("results", {}).get("total")
                if total is None:
                    raise RuntimeError("OpenFDA response missing meta.results.total")
            else:
                if "results" not in payload or not isinstance(payload["results"], list):
                    raise RuntimeError("OpenFDA count response missing results list")
            return payload
        except RuntimeError:
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"OpenFDA request failed after {max_retries} attempts: {last_err}")


def quarter_sort_key(q_label: str) -> int:
    m = re.match(r"^(\d{4})Q([1-4])$", q_label.strip().upper())
    if not m:
        return 0
    return int(m.group(1)) * 10 + int(m.group(2))


def safe_int(val: str, default: int = 0) -> int:
    s = (val or "").strip()
    if not s:
        return default
    m = re.match(r"^\d+", s)
    return int(m.group(0)) if m else default


def case_version_tuple(caseversion: str, fda_dt: str, primaryid: str, quarter: str) -> tuple[int, int, int, int]:
    """Deterministic global-latest tuple for Two-Pass FAERS case deduplication."""
    return (
        safe_int(caseversion, 0),
        safe_int(fda_dt, 0),
        safe_int(primaryid, 0),
        quarter_sort_key(quarter),
    )


EU_COUNTRIES = {
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU",
    "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES",
    "SE", "GB", "UK", "NO", "CH", "IS", "LI",
}


def map_region(country_code: str) -> str:
    c = (country_code or "").strip().upper()
    if c == "US":
        return "US"
    if c == "JP":
        return "JP"
    if c in EU_COUNTRIES:
        return "EU"
    return "OTHER"


def map_reporter(occp_cod: str) -> str:
    c = (occp_cod or "").strip().upper()
    if c in {"MD", "PH", "OT", "HP"}:
        return "HP"
    if c in {"CN", "LW"}:
        return "CN"
    return "UNK"


def age_to_years(age_str: str, age_cod: str) -> float | None:
    s = (age_str or "").strip()
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    if val < 0:
        return None
    cod = (age_cod or "").strip().upper()
    if cod in {"YR", ""}:
        yr = val
    elif cod == "DEC":
        yr = val * 10.0
    elif cod == "MON":
        yr = val / 12.0
    elif cod == "WK":
        yr = val / 52.1775
    elif cod == "DY":
        yr = val / 365.25
    elif cod == "HR":
        yr = val / 8766.0
    else:
        return None
    return yr if 0.0 <= yr <= 115.0 else None


def parse_faers_date_days(dt_str: str) -> int | None:
    """Parse YYYYMMDD FAERS date strictly into ordinal days (ignore partial YYYY or YYYYMM)."""
    s = (dt_str or "").strip()
    if len(s) != 8 or not s.isdigit():
        return None
    y, m, d = int(s[:4]), int(s[4:6]), int(s[6:8])
    if not (1985 <= y <= 2030 and 1 <= m <= 12 and 1 <= d <= 31):
        return None
    import datetime as dt
    try:
        return dt.date(y, m, d).toordinal()
    except ValueError:
        return None


# Canonical drug matching patterns (strict word-boundary / normalized active ingredient)
TARGET_DRUG_PATTERNS: dict[str, re.Pattern[str]] = {
    "BELIMUMAB": re.compile(r"\b(BELIMUMAB|BENLYSTA)\b", re.I),
    "ANIFROLUMAB": re.compile(r"\b(ANIFROLUMAB|ANIFROLUMAB-FNIA|SAPHNELO)\b", re.I),
    "VOCLOSPORIN": re.compile(r"\b(VOCLOSPORIN|LUPKYNIS)\b", re.I),
    "OBINUTUZUMAB": re.compile(r"\b(OBINUTUZUMAB|GAZYVA|GAZYVARO)\b", re.I),
    "SIBEPRENLIMAB": re.compile(r"\b(SIBEPRENLIMAB|VOYXACT)\b", re.I),
    "ATACICEPT": re.compile(r"\b(ATACICEPT|TRUTAKNA)\b", re.I),
    "INEBILIZUMAB": re.compile(r"\b(INEBILIZUMAB|INEBILIZUMAB-CDON|UPLIZNA)\b", re.I),
}


def identify_target_drugs(drugname: str, prod_ai: str) -> set[str]:
    combo = f"{drugname or ''} {prod_ai or ''}"
    found = set()
    for canon, rx in TARGET_DRUG_PATTERNS.items():
        if rx.search(combo):
            found.add(canon)
    return found


# Indication classifiers (strict separation of SLE, Lupus Nephritis, IgAN, NMOSD/IgG4/gMG, and Oncology)
LN_INDI_RE = re.compile(
    r"(LUPUS NEPHRITIS|GLOMERULONEPHRITIS.*LUPUS|LUPUS.*GLOMERULONEPHRITIS|NEPHRITIS.*LUPUS|SLE NEPHRITIS)",
    re.I,
)
SLE_INDI_RE = re.compile(
    r"(SYSTEMIC LUPUS ERYTHEMATOSUS|CUTANEOUS LUPUS|LUPUS ERYTHEMATOSUS|DISCOID LUPUS|SUBACUTE CUTANEOUS LUPUS|NEUROPSYCHIATRIC LUPUS|CNS LUPUS|LUPUS\b)",
    re.I,
)
IGAN_INDI_RE = re.compile(
    r"(IGA NEPHROPATHY|IMMUNOGLOBULIN A NEPHROPATHY|BERGER'?S DISEASE|IGA GLOMERULONEPHRITIS|MESANGIAL IGA)",
    re.I,
)
ONC_INDI_RE = re.compile(
    r"(LEUKAEMIA|LEUKEMIA|LYMPHOMA|MYELOMA|CARCINOMA|NEOPLASM|MALIGNAN|CLL|FOLLICULAR|WALDENSTROM|MANTLE CELL|DIFFUSE LARGE B|B-CELL LYMPHOMA|TUMOUR|TUMOR|SARCOMA|MELANOMA)",
    re.I,
)
UPLIZNA_INDI_RE = re.compile(
    r"(NEUROMYELITIS OPTICA|NMOSD|DEVIC|IGG4|IMMUNOGLOBULIN G4|MYASTHENIA GRAVIS)",
    re.I,
)


def classify_indications(indi_pts: set[str]) -> dict[str, bool]:
    joined = " | ".join(sorted(indi_pts))
    is_ln = bool(LN_INDI_RE.search(joined))
    is_sle_any = bool(SLE_INDI_RE.search(joined)) or is_ln
    is_sle_non_ln = is_sle_any and not is_ln
    is_igan = bool(IGAN_INDI_RE.search(joined))
    is_onc = bool(ONC_INDI_RE.search(joined))
    is_nmosd_igg4_mg = bool(UPLIZNA_INDI_RE.search(joined))
    return {
        "is_ln": is_ln,
        "is_sle_any": is_sle_any,
        "is_sle_non_ln": is_sle_non_ln,
        "is_igan": is_igan,
        "is_oncology": is_onc,
        "is_nmosd_igg4_mg": is_nmosd_igg4_mg,
    }


# Pre-specified safety endpoint MedDRA PT definitions (separating pure PTs from composite clusters)
ENDPOINT_DEFS: dict[str, dict[str, Any]] = {
    "herpes_zoster_pure": {
        "label": "Herpes Zoster (Pure PT)",
        "type": "pure",
        "exact_pts": {
            "HERPES ZOSTER",
            "HERPES ZOSTER DISSEMINATED",
            "HERPES ZOSTER OPHTHALMIC",
            "HERPES ZOSTER OTICUS",
            "HERPES ZOSTER CUTANEOUS DISSEMINATED",
            "HERPES ZOSTER MENINGITIS",
            "HERPES ZOSTER INFECTION NEUROLOGICAL",
            "OPHTHALMIC HERPES ZOSTER",
        },
        "regex": None,
    },
    "serious_opportunistic_infection": {
        "label": "Targeted severe-infection PTs",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(SEPSIS|SEPTIC SHOCK|PNEUMONIA|BACTERAEMIA|BACTEREMIA|MENINGITIS|ENCEPHALITIS|"
            r"TUBERCULOSIS|MYCOBACTERI|ASPERGILL|CANDIDIASIS|CRYPTOCOCC|HISTOPLASM|COCCIDIOID|PNEUMOCYSTIS|"
            r"NOCARDIA|CYTOMEGALOVIRUS|TOXOPLASM|PROGRESSIVE MULTIFOCAL|CELLULITIS|PYELONEPHRITIS|"
            r"OSTEOMYELITIS|ENDOCARDITIS|OPPORTUNISTIC INFECTION|FUNGAL INFECTION|HERPES ZOSTER|"
            r"HEPATITIS B REACTIVATION|NECROTISING FASCIITIS|ABSCESS)",
            re.I,
        ),
        "exclude_regex": re.compile(
            r"(ASPIRATION|PNEUMONITIS|INTERSTITIAL|ORGANISING|ORGANIZING|EOSINOPHILIC|"
            r"RADIATION|CHEMICAL|LIPOID|HYPERSENSITIVITY|ALLERGIC)",
            re.I,
        ),
    },
    "fungal_tb_opportunistic": {
        "label": "Fungal / TB / Mycobacterial Opportunistic",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(TUBERCULOSIS|MYCOBACTERI|ASPERGILL|CRYPTOCOCC|HISTOPLASM|COCCIDIOID|PNEUMOCYSTIS|"
            r"BLASTOMYC|MUCORMYC|FUNGAL PNEUMONIA|INVASIVE FUNGAL|SYSTEMIC CANDIDA|CANDIDA SEPSIS|"
            r"OESOPHAGEAL CANDIDIASIS|ESOPHAGEAL CANDIDIASIS|NOCARDIA|TOXOPLASM|CYTOMEGALOVIRUS)",
            re.I,
        ),
    },
    "depression_suicidality": {
        "label": "Depression & Suicidality (Benlysta Sec 5.4)",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(DEPRESSION|DEPRESSED MOOD|MAJOR DEPRESSION|SUICIDAL IDEATION|SUICIDE ATTEMPT|"
            r"COMPLETED SUICIDE|INTENTIONAL SELF-INJURY|SELF-INJURIOUS IDEATION|SUICIDAL BEHAVIOUR|"
            r"SUICIDAL BEHAVIOR)",
            re.I,
        ),
    },
    "aki_nephrotoxicity": {
        "label": "AKI / Renal Impairment / eGFR Decreased",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(ACUTE KIDNEY INJURY|RENAL FAILURE|RENAL IMPAIRMENT|GLOMERULAR FILTRATION RATE DECREASED|"
            r"BLOOD CREATININE INCREASED|NEPHROTOXICITY|TOXIC NEPHROPATHY|CHRONIC KIDNEY DISEASE|"
            r"END STAGE RENAL DISEASE|AZOTAEMIA|AZOTEMIA|OLIGURIA|ANURIA|RENAL INJURY)",
            re.I,
        ),
    },
    "hypertension_crisis": {
        "label": "Hypertension / Hypertensive Crisis",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(HYPERTENSION|BLOOD PRESSURE INCREASED|HYPERTENSIVE CRISIS|HYPERTENSIVE EMERGENCY|"
            r"HYPERTENSIVE ENCEPHALOPATHY|MALIGNANT HYPERTENSION|BLOOD PRESSURE SYSTOLIC INCREASED)",
            re.I,
        ),
    },
    "qt_arrhythmia": {
        "label": "QT Prolongation / Ventricular Arrhythmia",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(ELECTROCARDIOGRAM QT PROLONGED|LONG QT SYNDROME|TORSADE DE POINTES|"
            r"VENTRICULAR TACHYCARDIA|VENTRICULAR FIBRILLATION|VENTRICULAR ARRHYTHMIA|CARDIAC ARREST)",
            re.I,
        ),
    },
    "neurotoxicity_pres_tremor": {
        "label": "Neurotoxicity / Tremor / PRES / Seizure",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(POSTERIOR REVERSIBLE ENCEPHALOPATHY|REVERSIBLE POSTERIOR LEUKOENCEPHALOPATHY|"
            r"NEUROTOXICITY|TREMOR|SEIZURE|ENCEPHALOPATHY|PARAESTHESIA|PARESTHESIA|PERIPHERAL NEUROPATHY|"
            r"CONFUSIONAL STATE|DELIRIUM)",
            re.I,
        ),
    },
    "hypogammaglobulinemia": {
        "label": "Hypogammaglobulinemia / Ig Decreased",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(HYPOGAMMAGLOBULINAEMIA|HYPOGAMMAGLOBULINEMIA|IMMUNOGLOBULINS DECREASED|"
            r"BLOOD IMMUNOGLOBULIN G DECREASED|BLOOD IMMUNOGLOBULIN M DECREASED|"
            r"BLOOD IMMUNOGLOBULIN A DECREASED|B-LYMPHOCYTE COUNT DECREASED|LYMPHOPENIA)",
            re.I,
        ),
    },
    "infusion_hypersensitivity": {
        "label": "Infusion / Hypersensitivity / Anaphylaxis",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(INFUSION RELATED REACTION|INFUSION SITE REACTION|ANAPHYLACTIC REACTION|ANAPHYLACTIC SHOCK|"
            r"HYPERSENSITIVITY|DRUG HYPERSENSITIVITY|ANGIOEDEMA|SERUM SICKNESS|CYTOKINE RELEASE SYNDROME|"
            r"INJECTION SITE REACTION|INJECTION RELATED REACTION)",
            re.I,
        ),
    },
    "pml_hbv_reactivation": {
        "label": "PML / HBV Reactivation (Gazyva Boxed)",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(PROGRESSIVE MULTIFOCAL LEUKOENCEPHALOPATHY|JC VIRUS|HEPATITIS B REACTIVATION|HEPATITIS B)",
            re.I,
        ),
    },
    "malignancy_any": {
        "label": "Malignancy / Lymphoma / NMSC",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(MALIGNANT NEOPLASM|LYMPHOMA|LEUKAEMIA|LEUKEMIA|CARCINOMA|MELANOMA|SARCOMA|"
            r"MYELODYSPLASTIC|SKIN CANCER|BREAST CANCER|LUNG CANCER|COLON CANCER|BLADDER CANCER|"
            r"RENAL CELL CARCINOMA|BASAL CELL CARCINOMA|SQUAMOUS CELL CARCINOMA)",
            re.I,
        ),
    },
    "hepatic_injury": {
        "label": "Hepatic Injury / Transaminitis",
        "type": "composite",
        "exact_pts": set(),
        "regex": re.compile(
            r"(DRUG-INDUCED LIVER INJURY|HEPATOTOXICITY|HEPATITIS|HEPATIC FAILURE|LIVER INJURY|"
            r"ALANINE AMINOTRANSFERASE INCREASED|ASPARTATE AMINOTRANSFERASE INCREASED|"
            r"TRANSAMINASES INCREASED|HEPATIC ENZYME INCREASED|HYPERBILIRUBINAEMIA|JAUNDICE)",
            re.I,
        ),
    },
    "arthralgia_headache_negctrl": {
        "label": "Arthralgia / Headache (Neg-Ctrl Endpoint)",
        "type": "composite",
        "exact_pts": {"ARTHRALGIA", "HEADACHE", "MIGRAINE", "MYALGIA"},
        "regex": None,
    },
    "fatal_outcome": {
        "label": "Fatal Outcome (OUTC = DE)",
        "type": "outcome",
        "exact_pts": set(),
        "regex": None,
    },
}


def case_matches_endpoint(pts: set[str], outc_codes: set[str], endpoint_key: str) -> bool:
    spec = ENDPOINT_DEFS[endpoint_key]
    if spec["type"] == "outcome":
        return "DE" in outc_codes
    if spec["exact_pts"] and (pts & spec["exact_pts"]):
        return True
    rx = spec.get("regex")
    ex_rx = spec.get("exclude_regex")
    if rx is not None:
        return any(rx.search(pt) and not (ex_rx is not None and ex_rx.search(pt)) for pt in pts)
    return False


# Normalized-ingredient co-medication class matchers (for >=2-drug polypharmacy DDI forensics)
COMED_PATTERNS: dict[str, re.Pattern[str]] = {
    "CYP3A4_INHIBITOR": re.compile(
        r"\b(KETOCONAZOLE|ITRACONAZOLE|VORICONAZOLE|POSACONAZOLE|FLUCONAZOLE|CLARITHROMYCIN|"
        r"ERYTHROMYCIN|RITONAVIR|COBICISTAT|PAXLOVID|NIRMATRELVIR|VERAPAMIL|DILTIAZEM|AMIODARONE|"
        r"CICLOSPORIN|CYCLOSPORINE|NEFAZODONE|GRAPEFRUIT)\b",
        re.I,
    ),
    "MMF_MYCOPHENOLATE": re.compile(
        r"\b(MYCOPHENOLATE|MYCOPHENOLIC|CELLCEPT|MYFORTIC|MMF)\b",
        re.I,
    ),
    "SYSTEMIC_STEROID": re.compile(
        r"\b(PREDNISONE|PREDNISOLONE|METHYLPREDNISOLONE|DEXAMETHASONE|HYDROCORTISONE|"
        r"BETAMETHASONE|TRIAMCINOLONE|DEFLAZACORT|SOLU-MEDROL|MEDROL|DELTASONE)\b",
        re.I,
    ),
    "LEVOTHYROXINE_NEGCTRL": re.compile(
        r"\b(LEVOTHYROXINE|SYNTHROID|EUTHYROX|LEVOXYL|TIROSINT|ELTROXIN)\b",
        re.I,
    ),
    "VITAMIN_D_NEGCTRL": re.compile(
        r"\b(CHOLECALCIFEROL|COLECALCIFEROL|ERGOCALCIFEROL|VITAMIN D|VITAMIN D3|CALCITRIOL|ALFACALCIDOL)\b",
        re.I,
    ),
}


# Brand-to-generic and spelling canonicalization maps for >=2 distinct active-ingredient counting
MULTI_INGREDIENT_ALIASES: dict[str, tuple[str, ...]] = {
    "PAXLOVID": ("NIRMATRELVIR", "RITONAVIR"),
    "BACTRIM": ("SULFAMETHOXAZOLE", "TRIMETHOPRIM"),
    "SEPTRA": ("SULFAMETHOXAZOLE", "TRIMETHOPRIM"),
    "CO TRIMOXAZOLE": ("SULFAMETHOXAZOLE", "TRIMETHOPRIM"),
    "COTRIMOXAZOLE": ("SULFAMETHOXAZOLE", "TRIMETHOPRIM"),
    "AUGMENTIN": ("AMOXICILLIN", "CLAVULANATE"),
    "UNASYN": ("AMPICILLIN", "SULBACTAM"),
    "ZOSYN": ("PIPERACILLIN", "TAZOBACTAM"),
    "SYMBICORT": ("BUDESONIDE", "FORMOTEROL"),
    "ADVAIR": ("FLUTICASONE", "SALMETEROL"),
    "NORCO": ("HYDROCODONE", "ACETAMINOPHEN"),
    "PERCOCET": ("OXYCODONE", "ACETAMINOPHEN"),
}

BRAND_TO_GENERIC: dict[str, str] = {
    "BENLYSTA": "BELIMUMAB",
    "SAPHNELO": "ANIFROLUMAB",
    "ANIFROLUMAB FNIA": "ANIFROLUMAB",
    "LUPKYNIS": "VOCLOSPORIN",
    "GAZYVA": "OBINUTUZUMAB",
    "GAZYVARO": "OBINUTUZUMAB",
    "VOYXACT": "SIBEPRENLIMAB",
    "TRUTAKNA": "ATACICEPT",
    "UPLIZNA": "INEBILIZUMAB",
    "INEBILIZUMAB CDON": "INEBILIZUMAB",
    "CELLCEPT": "MYCOPHENOLATE",
    "MYFORTIC": "MYCOPHENOLATE",
    "MMF": "MYCOPHENOLATE",
    "MYCOPHENOLIC ACID": "MYCOPHENOLATE",
    "MYCOPHENOLIC": "MYCOPHENOLATE",
    "PLAQUENIL": "HYDROXYCHLOROQUINE",
    "SYNTHROID": "LEVOTHYROXINE",
    "EUTHYROX": "LEVOTHYROXINE",
    "LEVOXYL": "LEVOTHYROXINE",
    "TIROSINT": "LEVOTHYROXINE",
    "ELTROXIN": "LEVOTHYROXINE",
    "L THYROXINE": "LEVOTHYROXINE",
    "SOLU MEDROL": "METHYLPREDNISOLONE",
    "MEDROL": "METHYLPREDNISOLONE",
    "DEPO MEDROL": "METHYLPREDNISOLONE",
    "DELTASONE": "PREDNISONE",
    "RAYOS": "PREDNISONE",
    "VITAMIN D": "CHOLECALCIFEROL",
    "VITAMIN D3": "CHOLECALCIFEROL",
    "COLECALCIFEROL": "CHOLECALCIFEROL",
    "VITAMIN D2": "ERGOCALCIFEROL",
    "CICLOSPORIN": "CYCLOSPORINE",
    "NEORAL": "CYCLOSPORINE",
    "SANDIMMUNE": "CYCLOSPORINE",
    "PROGRAF": "TACROLIMUS",
    "ENVARSUS": "TACROLIMUS",
    "ADVAGRAF": "TACROLIMUS",
    "IMURAN": "AZATHIOPRINE",
    "RITUXAN": "RITUXIMAB",
    "MABTHERA": "RITUXIMAB",
    "TRUXIMA": "RITUXIMAB",
    "RUXIENCE": "RITUXIMAB",
    "FILSPARI": "SPARSENTAN",
    "FABHALTA": "IPTACOPAN",
    "VANRAFIA": "ATRASENTAN",
    "KERENDIA": "FINERENONE",
    "TYLENOL": "ACETAMINOPHEN",
    "PARACETAMOL": "ACETAMINOPHEN",
    "ADVIL": "IBUPROFEN",
    "MOTRIN": "IBUPROFEN",
    "PRILOSEC": "OMEPRAZOLE",
    "PROTONIX": "PANTOPRAZOLE",
    "LIPITOR": "ATORVASTATIN",
    "CRESTOR": "ROSUVASTATIN",
    "NORVASC": "AMLODIPINE",
    "COZAAR": "LOSARTAN",
    "PRINIVIL": "LISINOPRIL",
    "ZESTRIL": "LISINOPRIL",
    "LASIX": "FUROSEMIDE",
    "ZOFRAN": "ONDANSETRON",
    "LYRICA": "PREGABALIN",
    "NEURONTIN": "GABAPENTIN",
    "ZOLOFT": "SERTRALINE",
    "CYMBALTA": "DULOXETINE",
    "LEXAPRO": "ESCITALOPRAM",
    "XANAX": "ALPRAZOLAM",
    "AMBIEN": "ZOLPIDEM",
    "PLAVIX": "CLOPIDOGREL",
    "ELIQUIS": "APIXABAN",
    "XARELTO": "RIVAROXABAN",
}

_SALT_RE = re.compile(
    r"\b(SODIUM|POTASSIUM|HYDROCHLORIDE|HCL|SUCCINATE|ACETATE|PHOSPHATE|MOFETIL|"
    r"MALEATE|MESYLATE|CALCIUM|MAGNESIUM|SULFATE|SULPHATE|FUMARATE|TARTRATE|"
    r"CITRATE|BESYLATE|BESILATE|BROMIDE|CHLORIDE|NITRATE|OXALATE|MONOHYDRATE|"
    r"DIHYDRATE|ANHYDROUS|HEMIFUMARATE|TOSYLATE|GLUCONATE|LACTATE|DISODIUM|"
    r"DIPOTASSIUM|FNIA|CDON)\b"
)


def normalize_ingredient(name: str) -> str:
    s = re.sub(r"[^A-Z0-9 ]+", " ", (name or "").upper()).strip()
    s = re.sub(r"\s+", " ", s)
    if s in BRAND_TO_GENERIC:
        return BRAND_TO_GENERIC[s]
    s = _SALT_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return BRAND_TO_GENERIC.get(s, s)


_DOSE_RATIO_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:MG|MCG|UG|G|ML|L|IU|UNITS?|MEQ|MMOL|%|KBQ|MBQ)"
    r"(?:\s*/\s*\d*(?:\.\d+)?\s*(?:MG|MCG|UG|G|ML|L|IU|HR|H|DAY|ACTUATION|DOSE|PUFF|DROP))?\b",
    re.I,
)
_FORM_UNIT_TOKENS: set[str] = {
    "MG", "MCG", "UG", "G", "ML", "L", "DL", "IU", "UNIT", "UNITS", "MEQ", "MMOL",
    "HR", "H", "DAY", "DOSE", "ACTUATION", "TABLET", "TABLETS", "CAPSULE", "CAPSULES",
    "INJECTION", "SOLUTION", "SUSPENSION", "CREAM", "OINTMENT", "GEL", "PATCH",
    "SYRINGE", "PEN", "AUTOINJECTOR", "CONCENTRATE", "POWDER", "ORAL", "IV", "SC",
}


def extract_canonical_ingredients(prod_ai: str, drugname: str = "") -> set[str]:
    """Strip dosage/strength ratios first, split combination products ('/', '+', ';', '\\\\'), and canonicalize brand/generic aliases into distinct active ingredients."""
    raw = (prod_ai or "").strip() or (drugname or "").strip()
    if not raw:
        return set()
    # Strip dosage strength/concentration expressions (e.g., '200 MG/ML', '100 MG/0.5 ML') BEFORE splitting on '/'
    stripped = _DOSE_RATIO_RE.sub(" ", raw)
    # Check full-string multi-ingredient brand aliases first
    clean_whole = re.sub(r"[^A-Z0-9 ]+", " ", stripped.upper()).strip()
    clean_whole = re.sub(r"\s+", " ", clean_whole)
    if clean_whole in MULTI_INGREDIENT_ALIASES:
        return set(MULTI_INGREDIENT_ALIASES[clean_whole])
    # Split combination entries on '/', '+', ';', '\', or ' AND ' / ' WITH '
    tokens = re.split(r"[/+;\\]+|\b(?:AND|WITH)\b", stripped, flags=re.I)
    out: set[str] = set()
    for tok in tokens:
        t_clean = re.sub(r"[^A-Z0-9 ]+", " ", tok.upper()).strip()
        words = [w for w in t_clean.split() if w not in _FORM_UNIT_TOKENS and not w.isdigit()]
        t_clean = " ".join(words).strip()
        if not t_clean:
            continue
        if t_clean in MULTI_INGREDIENT_ALIASES:
            out.update(MULTI_INGREDIENT_ALIASES[t_clean])
            continue
        norm = normalize_ingredient(t_clean)
        if norm and norm not in _FORM_UNIT_TOKENS and not norm.isdigit():
            out.add(norm)
    return out


def fisher_or_ci(a: int, b: int, c: int, d: int) -> dict[str, float]:
    """Exact two-sided Fisher p-value + OR and Woolf/Haldane 95% CI.
    Table: [[a, b], [c, d]] where a=exposed+event, b=exposed+no_event, c=comp+event, d=comp+no_event.
    """
    _, p_val = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    # Use Haldane-Anscombe 0.5 correction if any cell is 0 for finite OR & CI
    if min(a, b, c, d) == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        haldane = True
    else:
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
        haldane = False
    or_val = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(or_val) - 1.959963984540054 * se)
    hi = math.exp(math.log(or_val) + 1.959963984540054 * se)
    return {
        "or": float(or_val),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": float(p_val),
        "haldane_corrected": haldane,
    }


def mantel_haenszel_or(strata: list[tuple[int, int, int, int]]) -> dict[str, float]:
    """Exact Mantel-Haenszel pooled OR, Robins-Breslow-Greenland (RBG) 95% CI, and CMH p-value."""
    num = 0.0
    den = 0.0
    var_cmh = 0.0
    obs_minus_exp = 0.0
    # RBG variance components
    P_R = 0.0
    P_S_Q_R = 0.0
    Q_S = 0.0
    valid_strata = 0

    for a, b, c, d in strata:
        n = a + b + c + d
        if n <= 1:
            continue
        r1 = a + b
        r2 = c + d
        c1 = a + c
        c2 = b + d
        if r1 == 0 or r2 == 0 or c1 == 0 or c2 == 0:
            continue
        valid_strata += 1
        R = (a * d) / n
        S = (b * c) / n
        P = (a + d) / n
        Q = (b + c) / n
        num += R
        den += S
        P_R += P * R
        P_S_Q_R += P * S + Q * R
        Q_S += Q * S
        exp_a = (r1 * c1) / n
        obs_minus_exp += a - exp_a
        var_cmh += (r1 * r2 * c1 * c2) / (n * n * (n - 1))

    if valid_strata == 0 or num <= 0.0 or den <= 0.0:
        return {"mh_or": float("nan"), "mh_ci_low": float("nan"), "mh_ci_high": float("nan"), "mh_p": float("nan"), "n_strata": valid_strata}

    mh_or = num / den
    var_log = (P_R / (2.0 * num * num)) + (P_S_Q_R / (2.0 * num * den)) + (Q_S / (2.0 * den * den))
    se = math.sqrt(max(0.0, var_log))
    ci_lo = math.exp(math.log(mh_or) - 1.959963984540054 * se)
    ci_hi = math.exp(math.log(mh_or) + 1.959963984540054 * se)
    if var_cmh > 0:
        chi2 = (max(0.0, abs(obs_minus_exp) - 0.5) ** 2) / var_cmh
        p_val = float(stats.chi2.sf(chi2, df=1))
    else:
        p_val = 1.0
    return {
        "mh_or": float(mh_or),
        "mh_ci_low": float(ci_lo),
        "mh_ci_high": float(ci_hi),
        "mh_p": float(p_val),
        "n_strata": valid_strata,
    }


def programmatic_echo_dedup(cases: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify likely multi-case echo/duplicate clusters sharing identical
    (drug_group, age_yr rounded to 0.1 yr, sex, country, exact 8-digit event_dt,
    and first four alphabetically sorted reaction terms).
    Only flags clusters when event_dt (8-digit exact date) AND age AND sex AND country are all present.
    Returns (deduped_cases, echo_cluster_records) in deterministic sorted order.
    """
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    singles: list[dict[str, Any]] = []
    for c in cases:
        ev = (c.get("event_dt") or "").strip()
        age = c.get("age_yr")
        sex = (c.get("sex") or "").strip().upper()
        ctry = (c.get("country") or "").strip().upper()
        pts_sig = tuple(sorted(c.get("pts", set()))[:4])
        if len(ev) == 8 and age is not None and sex in {"M", "F"} and ctry and pts_sig:
            key = (c.get("drug_group", ""), round(age, 1), sex, ctry, ev, pts_sig)
            grouped[key].append(c)
        else:
            singles.append(c)

    deduped = list(singles)
    echo_records: list[dict[str, Any]] = []
    for key in sorted(grouped):
        grp = grouped[key]
        grp_sorted = sorted(grp, key=lambda x: case_version_tuple(x.get("caseversion", ""), x.get("fda_dt", ""), x.get("primaryid", ""), x.get("quarter", "")), reverse=True)
        deduped.append(grp_sorted[0])
        if len(grp_sorted) > 1:
            echo_records.append({
                "drug_group": key[0],
                "age_yr": key[1],
                "sex": key[2],
                "country": key[3],
                "event_dt": key[4],
                "top_pts": "; ".join(key[5]),
                "cluster_size": len(grp_sorted),
                "excess_echo_cases": len(grp_sorted) - 1,
                "retained_caseid": grp_sorted[0].get("caseid", ""),
                "dropped_caseids": "; ".join(x.get("caseid", "") for x in grp_sorted[1:]),
            })
    return deduped, echo_records
