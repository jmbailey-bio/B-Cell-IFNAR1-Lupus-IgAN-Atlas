#!/usr/bin/env python3
"""Cycle 7 Script 02b: Live 2026 DailyMed v2 HL7 SPL XML Audit +
Two-Pass Global-Latest Caseversion Deduplication Across 9 FDA FAERS ASCII Quarters (2024Q3-2026Q3).

Zero hardcoded empirical numbers; zero local absolute user paths.
Reads official FDA FAERS ASCII zips from .cache/faers_ascii/ (or FAERS_ASCII_DIR env var)
and downloads live 2026 DailyMed v2 SPL XML labels for all 7 agents:
BENLYSTA, SAPHNELO, LUPKYNIS, GAZYVA, VOYXACT, TRUTAKNA, UPLIZNA.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache"
SPL_CACHE = CACHE_DIR / "dailymed_spl"
FAERS_DIR = Path(os.environ.get("FAERS_ASCII_DIR", str(CACHE_DIR / "faers_ascii")))
RESULTS_DIR = ROOT / "results"
SPL_CACHE.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load 02_faers_core.py cleanly via importlib
_core_spec = importlib.util.spec_from_file_location("faers_core", SCRIPT_DIR / "02_faers_core.py")
fc = importlib.util.module_from_spec(_core_spec)  # type: ignore[arg-type]
assert _core_spec and _core_spec.loader
_core_spec.loader.exec_module(fc)

# Explicitly reference OpenFDA error-handling helper (NOT_FOUND -> 0, real errors -> raise RuntimeError)
OPENFDA_HELPER = fc.openfda_fetch_json

HEADERS = {"User-Agent": "B-Cell-IFNAR1-Lupus-IgAN-Atlas/1.0 (academic-research)"}
HL7_NS = {"hl7": "urn:hl7-org:v3"}

LABEL_SPECS = [
    {"brand": "BENLYSTA", "generic": "BELIMUMAB", "class": "Anti-BAFF (BLyS) mAb"},
    {"brand": "SAPHNELO", "generic": "ANIFROLUMAB", "class": "Anti-IFNAR1 mAb"},
    {"brand": "LUPKYNIS", "generic": "VOCLOSPORIN", "class": "Oral Calcineurin Inhibitor"},
    {"brand": "GAZYVA", "generic": "OBINUTUZUMAB", "class": "Type II Anti-CD20 mAb"},
    {"brand": "VOYXACT", "generic": "SIBEPRENLIMAB", "class": "Anti-APRIL mAb"},
    {"brand": "TRUTAKNA", "generic": "ATACICEPT", "class": "Dual BAFF/APRIL TACI-Fc"},
    {"brand": "UPLIZNA", "generic": "INEBILIZUMAB", "class": "Anti-CD19 mAb"},
]


def _fmt_hl7_date(val: str) -> str:
    s = (val or "").strip()
    if len(s) >= 8 and s[:8].isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s


def _clean_text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def run_dailymed_spl_audit() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[02b] Fetching and parsing live 2026 DailyMed v2 HL7 SPL XML for 7 clinical labels...")
    rows: list[dict[str, Any]] = []
    excerpts: dict[str, Any] = {}

    for spec in LABEL_SPECS:
        brand = spec["brand"]
        list_cache = SPL_CACHE / f"spl_list_{brand}.json"
        if list_cache.exists():
            meta = json.loads(list_cache.read_text(encoding="utf-8"))
        else:
            r = requests.get(
                f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?drug_name={brand}&pagesize=5",
                headers=HEADERS,
                timeout=30,
            )
            r.raise_for_status()
            meta = r.json()
            list_cache.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            time.sleep(0.2)

        hits = meta.get("data", [])
        if not hits:
            raise RuntimeError(f"DailyMed SPL not found for {brand}")
        top = hits[0]
        setid = top["setid"]
        xml_cache = SPL_CACHE / f"{brand}_{setid}.xml"
        if xml_cache.exists():
            xml_text = xml_cache.read_text(encoding="utf-8", errors="replace")
        else:
            r = requests.get(
                f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml",
                headers=HEADERS,
                timeout=45,
            )
            r.raise_for_status()
            xml_text = r.text
            xml_cache.write_text(xml_text, encoding="utf-8")
            time.sleep(0.2)

        root = ET.fromstring(xml_text)
        eff_el = root.find("hl7:effectiveTime", HL7_NS)
        eff_dt = _fmt_hl7_date(eff_el.attrib.get("value", "") if eff_el is not None else "")
        ver_el = root.find("hl7:versionNumber", HL7_NS)
        ver_num = ver_el.attrib.get("value", "") if ver_el is not None else ""

        # Exact marketingAct/effectiveTime/low dates (filter out future placeholder dates > 2026-12-31 for initial marketing)
        raw_mkt_dates = sorted(set(
            _fmt_hl7_date(el.attrib.get("value", ""))
            for el in root.findall(".//hl7:marketingAct/hl7:effectiveTime/hl7:low", HL7_NS)
            if el.attrib.get("value")
        ))
        past_mkt = [d for d in raw_mkt_dates if d <= "2026-12-31"]
        init_mkt = past_mkt[0] if past_mkt else (raw_mkt_dates[0] if raw_mkt_dates else "")

        boxed_text = ""
        sec1_text = ""
        sec5_full = ""
        sec7_full = ""
        sec5_titles: list[str] = []
        sec7_titles: list[str] = []
        sec5_map: dict[str, str] = {}
        sec7_map: dict[str, str] = {}

        for sec in root.findall(".//hl7:section", HL7_NS):
            code_el = sec.find("hl7:code", HL7_NS)
            code = code_el.attrib.get("code", "") if code_el is not None else ""
            title = _clean_text(sec.find("hl7:title", HL7_NS))
            full_txt = _clean_text(sec)
            if code == "34066-1":
                boxed_text = full_txt
            elif code == "34067-9":
                sec1_text = full_txt
            elif code == "43685-7":
                sec5_full = full_txt
            elif code == "34073-7":
                sec7_full = full_txt
            elif re.match(r"^5\.\d+\b", title):
                sec5_titles.append(title)
                sec5_map[title] = full_txt[:1500]
            elif re.match(r"^7\.\d+\b", title):
                sec7_titles.append(title)
                sec7_map[title] = full_txt[:1500]

        all_warn_txt = f"{boxed_text} {sec5_full}".lower()
        sec5_titles_low = " | ".join(sec5_titles).lower()
        all_ddi_txt = sec7_full.lower()

        rows.append({
            "brand": brand,
            "generic": spec["generic"],
            "drug_class": spec["class"],
            "dailymed_setid": setid,
            "spl_version": ver_num,
            "spl_effective_date": eff_dt,
            "dailymed_published_date": top.get("published_date", ""),
            "initial_marketing_date": init_mkt,
            "all_marketing_dates": "; ".join(raw_mkt_dates),
            "has_boxed_warning": bool(boxed_text),
            "boxed_warning_summary": boxed_text[:280] if boxed_text else "None",
            "indications_summary": sec1_text[:450],
            "n_sec5_subsections": len(sec5_titles),
            "sec5_subsection_titles": "; ".join(sec5_titles),
            "warn_herpes_zoster": bool(re.search(r"herpes zoster|varicella", all_warn_txt)),
            "warn_serious_infections": bool(re.search(r"serious.{0,20}infection|opportunistic infection|increased risk of infection", all_warn_txt)),
            "warn_pml": bool(re.search(r"progressive multifocal leukoencephalopathy|\bpml\b", all_warn_txt)),
            "warn_hbv_reactivation": bool(re.search(r"hepatitis b virus reactivation|hbv reactivation", all_warn_txt)),
            "warn_depression_suicidality": bool(re.search(r"depression|suicid", sec5_titles_low)),
            "warn_nephrotoxicity": bool(re.search(r"nephrotoxicity|renal", sec5_titles_low)),
            "warn_hypertension": bool(re.search(r"hypertension", sec5_titles_low)),
            "warn_qt_prolongation": bool(re.search(r"qtc? prolongation", sec5_titles_low)),
            "warn_neurotoxicity": bool(re.search(r"neurotoxicity", sec5_titles_low)),
            "warn_hypogammaglobulinemia": bool(re.search(r"hypogammaglobulin|reduction in immunoglobulin|decreased immunoglobulin", all_warn_txt)),
            "warn_infusion_hypersensitivity": bool(re.search(r"infusion.{0,15}reaction|hypersensitivity|anaphylaxis", sec5_titles_low)),
            "warn_malignancy": bool(re.search(r"malignanc|lymphoma", sec5_titles_low)),
            "ddi_cyp3a4": bool(re.search(r"cyp3a4", all_ddi_txt)),
            "ddi_biologic_or_immunosuppressant": bool(re.search(r"concomitant.{0,40}(biologic|immunosuppress|cyclophosphamide|live vaccine)", f"{all_warn_txt} {all_ddi_txt}")),
            "sec7_subsection_titles": "; ".join(sec7_titles) if sec7_titles else ("Present (unnumbered)" if sec7_full else "None"),
        })

        excerpts[brand] = {
            "generic": spec["generic"],
            "setid": setid,
            "spl_version": ver_num,
            "spl_effective_date": eff_dt,
            "initial_marketing_date": init_mkt,
            "all_marketing_dates": raw_mkt_dates,
            "boxed_warning": boxed_text,
            "section_1_indications": sec1_text,
            "section_5_subsections": sec5_map,
            "section_7_drug_interactions": sec7_full[:4000],
            "section_7_subsections": sec7_map,
        }

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "fda_label_warnings.csv", index=False)
    (RESULTS_DIR / "fda_2026_label_excerpts.json").write_text(json.dumps(excerpts, indent=2), encoding="utf-8")
    print(f"  Wrote fda_label_warnings.csv ({len(df)} labels) & fda_2026_label_excerpts.json")
    return df, excerpts


def _find_zip_member(zf: zipfile.ZipFile, prefix: str) -> list[str]:
    out = []
    for n in zf.namelist():
        base = Path(n).name.upper()
        if base.startswith(prefix.upper()) and base.endswith(".TXT"):
            out.append(n)
    return sorted(out)


def _quarter_from_zip(zpath: Path) -> str:
    m = re.search(r"(\d{4}Q[1-4])", zpath.name, re.I)
    if not m:
        raise ValueError(f"Cannot infer quarter from {zpath.name}")
    return m.group(1).upper()


def run_faers_two_pass() -> None:
    zips = sorted(FAERS_DIR.glob("faers_ascii_*.zip"), key=lambda p: fc.quarter_sort_key(_quarter_from_zip(p)))
    if len(zips) < 9:
        raise RuntimeError(f"Expected 9 FAERS ASCII zips in {FAERS_DIR}, found {len(zips)}")
    print(f"[02b] Running strict Two-Pass Global-Latest Deduplication across {len(zips)} FAERS zips ({_quarter_from_zip(zips[0])}..{_quarter_from_zip(zips[-1])})...")

    # =========================================================================
    # PASS 1A: Collect ALL official FDA DELETE case IDs across all 9 quarters
    # =========================================================================
    deleted_caseids: set[str] = set()
    for zp in zips:
        with zipfile.ZipFile(zp) as zf:
            for mem in _find_zip_member(zf, "DELETE"):
                with zf.open(mem) as f:
                    for raw_line in f:
                        cid = raw_line.decode("latin1", errors="ignore").strip().split("$")[0].strip()
                        if cid and cid.isdigit():
                            deleted_caseids.add(cid)

    # =========================================================================
    # PASS 1B: Scan ALL DEMO rows across all 9 quarters -> globally latest caseversion per caseid
    # =========================================================================
    raw_demo_rows = 0
    deleted_demo_rows = 0
    # caseid -> (ver_tuple, primaryid, quarter, demo_tuple)
    best_case: dict[str, tuple[tuple[int, int, int, int], str, str]] = {}

    for zp in zips:
        q = _quarter_from_zip(zp)
        with zipfile.ZipFile(zp) as zf:
            for mem in _find_zip_member(zf, "DEMO"):
                with zf.open(mem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1", errors="ignore").split("$")]
                    i_pid = hdr.index("primaryid")
                    i_cid = hdr.index("caseid")
                    i_ver = hdr.index("caseversion")
                    i_fda = hdr.index("fda_dt")
                    for raw_line in f:
                        raw_demo_rows += 1
                        parts = raw_line.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_cid, i_ver, i_fda):
                            continue
                        cid = parts[i_cid].strip()
                        if cid in deleted_caseids:
                            deleted_demo_rows += 1
                            continue
                        pid = parts[i_pid].strip()
                        vt = fc.case_version_tuple(parts[i_ver], parts[i_fda], pid, q)
                        prev = best_case.get(cid)
                        if prev is None or vt > prev[0]:
                            best_case[cid] = (vt, pid, q)

    winning_pids_by_q: dict[str, set[str]] = defaultdict(set)
    for cid, (_, pid, q) in best_case.items():
        winning_pids_by_q[q].add(pid)
    unique_global_cases = len(best_case)
    superseded_rows = raw_demo_rows - deleted_demo_rows - unique_global_cases
    print(
        f"  Pass 1 complete: raw_demo={raw_demo_rows:,}, official_deletes={len(deleted_caseids):,} "
        f"(excluded {deleted_demo_rows:,} rows), unique_global_cases={unique_global_cases:,}, "
        f"superseded_removed={superseded_rows:,}"
    )

    # =========================================================================
    # PASS 2: Extract focal cases AND global intrinsic co-drug background rates
    # =========================================================================
    # Focal case store: primaryid -> full structured record
    focal_cases: dict[str, dict[str, Any]] = {}
    # Intrinsic co-drug background counters across ALL ~3M unique global cases:
    # comed_class -> {'total_cases': int, 'endpoint_counts': Counter}
    bg_comed_total: Counter[str] = Counter()
    bg_comed_ep: dict[str, Counter[str]] = defaultdict(Counter)
    bg_endpoints_to_track = [
        "aki_nephrotoxicity",
        "hypertension_crisis",
        "serious_opportunistic_infection",
        "herpes_zoster_pure",
        "arthralgia_headache_negctrl",
    ]

    for zp in zips:
        q = _quarter_from_zip(zp)
        win_pids = winning_pids_by_q.get(q, set())
        if not win_pids:
            continue

        with zipfile.ZipFile(zp) as zf:
            # 2A: Scan DRUG for this quarter's winning primaryids
            # Identify focal primaryids AND track global co-drug classes for intrinsic background rates
            q_focal_pids: set[str] = set()
            q_pid_focal_drugs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))  # pid -> drug -> roles
            q_pid_focal_seqs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))   # pid -> drug -> drug_seqs
            q_pid_all_ings: dict[str, set[str]] = defaultdict(set)
            q_pid_comeds: dict[str, set[str]] = defaultdict(set)
            # For background rate: pid -> set of comed classes (for non-focal cases too)
            q_bg_comed_pids: dict[str, set[str]] = defaultdict(set)

            for mem in _find_zip_member(zf, "DRUG"):
                with zf.open(mem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1", errors="ignore").split("$")]
                    i_pid = hdr.index("primaryid")
                    i_seq = hdr.index("drug_seq")
                    i_role = hdr.index("role_cod")
                    i_dn = hdr.index("drugname")
                    i_ai = hdr.index("prod_ai") if "prod_ai" in hdr else i_dn
                    for raw_line in f:
                        parts = raw_line.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_seq, i_role, i_dn, i_ai):
                            continue
                        pid = parts[i_pid].strip()
                        if pid not in win_pids:
                            continue
                        dn = parts[i_dn].strip()
                        ai = parts[i_ai].strip()
                        combo = f"{dn} {ai}"
                        # Focal drug match
                        matched_focal = fc.identify_target_drugs(dn, ai)
                        if matched_focal:
                            q_focal_pids.add(pid)
                            role = parts[i_role].strip().upper()
                            dseq = parts[i_seq].strip()
                            for d in matched_focal:
                                q_pid_focal_drugs[pid][d].add(role)
                                q_pid_focal_seqs[pid][d].add(dseq)
                        # Co-med class match (across ALL global winning cases for true background rates!)
                        for cname, rx in fc.COMED_PATTERNS.items():
                            if rx.search(combo):
                                q_bg_comed_pids[pid].add(cname)

            # Second quick scan of DRUG only for q_focal_pids to get ALL normalized ingredients & comed classes per focal case
            if q_focal_pids:
                for mem in _find_zip_member(zf, "DRUG"):
                    with zf.open(mem) as f:
                        hdr = [h.strip().lower() for h in f.readline().decode("latin1", errors="ignore").split("$")]
                        i_pid = hdr.index("primaryid")
                        i_dn = hdr.index("drugname")
                        i_ai = hdr.index("prod_ai") if "prod_ai" in hdr else i_dn
                        for raw_line in f:
                            parts = raw_line.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                            if len(parts) <= max(i_pid, i_dn, i_ai):
                                continue
                            pid = parts[i_pid].strip()
                            if pid not in q_focal_pids:
                                continue
                            dn = parts[i_dn].strip()
                            ai = parts[i_ai].strip()
                            norms = fc.extract_canonical_ingredients(ai, dn)
                            if norms:
                                q_pid_all_ings[pid].update(norms)
                            combo = f"{dn} {ai}"
                            for cname, rx in fc.COMED_PATTERNS.items():
                                if rx.search(combo):
                                    q_pid_comeds[pid].add(cname)

            # 2B: Read DEMO metadata for q_focal_pids
            for mem in _find_zip_member(zf, "DEMO"):
                with zf.open(mem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1", errors="ignore").split("$")]
                    idx = {k: hdr.index(k) for k in ("primaryid", "caseid", "caseversion", "event_dt", "init_fda_dt", "fda_dt", "age", "age_cod", "sex", "occp_cod", "occr_country", "reporter_country", "lit_ref") if k in hdr}
                    for raw_line in f:
                        parts = raw_line.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        pid = parts[idx["primaryid"]].strip()
                        if pid not in q_focal_pids:
                            continue
                        ctry = (parts[idx["occr_country"]].strip() if "occr_country" in idx and len(parts) > idx["occr_country"] else "")
                        if not ctry and "reporter_country" in idx and len(parts) > idx["reporter_country"]:
                            ctry = parts[idx["reporter_country"]].strip()
                        lit_ref = parts[idx["lit_ref"]].strip() if "lit_ref" in idx and len(parts) > idx["lit_ref"] else ""
                        focal_cases[pid] = {
                            "primaryid": pid,
                            "caseid": parts[idx["caseid"]].strip(),
                            "caseversion": parts[idx["caseversion"]].strip(),
                            "quarter": q,
                            "event_dt": parts[idx["event_dt"]].strip() if "event_dt" in idx and len(parts) > idx["event_dt"] else "",
                            "init_fda_dt": parts[idx["init_fda_dt"]].strip() if "init_fda_dt" in idx and len(parts) > idx["init_fda_dt"] else "",
                            "fda_dt": parts[idx["fda_dt"]].strip() if "fda_dt" in idx and len(parts) > idx["fda_dt"] else "",
                            "age_yr": fc.age_to_years(
                                parts[idx["age"]] if "age" in idx and len(parts) > idx["age"] else "",
                                parts[idx["age_cod"]] if "age_cod" in idx and len(parts) > idx["age_cod"] else "",
                            ),
                            "sex": parts[idx["sex"]].strip().upper() if "sex" in idx and len(parts) > idx["sex"] else "",
                            "occp_cod": parts[idx["occp_cod"]].strip().upper() if "occp_cod" in idx and len(parts) > idx["occp_cod"] else "",
                            "reporter": fc.map_reporter(parts[idx["occp_cod"]] if "occp_cod" in idx and len(parts) > idx["occp_cod"] else ""),
                            "country": ctry.upper(),
                            "region": fc.map_region(ctry),
                            "is_literature": bool(lit_ref),
                            "focal_drugs": {d: sorted(r) for d, r in q_pid_focal_drugs[pid].items()},
                            "focal_seqs": {d: set(s) for d, s in q_pid_focal_seqs[pid].items()},
                            "all_ingredients": q_pid_all_ings[pid],
                            "comeds": q_pid_comeds[pid],
                            "indi_all": set(),
                            "indi_by_seq": defaultdict(set),
                            "pts": set(),
                            "outc": set(),
                            "rpsr": set(),
                            "ther_by_seq": defaultdict(list),
                        }

            # 2C: Read RPSR (to catch LIT reports even if lit_ref is blank)
            for mem in _find_zip_member(zf, "RPSR"):
                with zf.open(mem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1", errors="ignore").split("$")]
                    i_pid = hdr.index("primaryid")
                    i_cod = hdr.index("rpsr_cod")
                    for raw_line in f:
                        parts = raw_line.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_cod):
                            continue
                        pid = parts[i_pid].strip()
                        if pid in focal_cases:
                            code = parts[i_cod].strip().upper()
                            focal_cases[pid]["rpsr"].add(code)
                            if code == "LIT":
                                focal_cases[pid]["is_literature"] = True

            # 2D: Read INDI (both drug-entry-level indi_drug_seq and report-level)
            for mem in _find_zip_member(zf, "INDI"):
                with zf.open(mem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1", errors="ignore").split("$")]
                    i_pid = hdr.index("primaryid")
                    i_seq = hdr.index("indi_drug_seq")
                    i_pt = hdr.index("indi_pt")
                    for raw_line in f:
                        parts = raw_line.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_seq, i_pt):
                            continue
                        pid = parts[i_pid].strip()
                        if pid in focal_cases:
                            ipt = parts[i_pt].strip().upper()
                            if ipt:
                                focal_cases[pid]["indi_all"].add(ipt)
                                focal_cases[pid]["indi_by_seq"][parts[i_seq].strip()].add(ipt)

            # 2E: Read REAC (focal cases + global intrinsic co-drug background rates)
            q_bg_pid_pts: dict[str, set[str]] = defaultdict(set)
            for mem in _find_zip_member(zf, "REAC"):
                with zf.open(mem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1", errors="ignore").split("$")]
                    i_pid = hdr.index("primaryid")
                    i_pt = hdr.index("pt")
                    for raw_line in f:
                        parts = raw_line.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_pt):
                            continue
                        pid = parts[i_pid].strip()
                        pt = parts[i_pt].strip().upper()
                        if not pt:
                            continue
                        if pid in focal_cases:
                            focal_cases[pid]["pts"].add(pt)
                        if pid in q_bg_comed_pids and pid not in q_focal_pids:
                            q_bg_pid_pts[pid].add(pt)

            # Tally non-focal global intrinsic co-drug background rates for this quarter
            for pid, cset in q_bg_comed_pids.items():
                if pid in q_focal_pids:
                    continue
                pts = q_bg_pid_pts.get(pid, set())
                for cname in cset:
                    bg_comed_total[cname] += 1
                    for ep in bg_endpoints_to_track:
                        if fc.case_matches_endpoint(pts, set(), ep):
                            bg_comed_ep[cname][ep] += 1

            # 2F: Read OUTC
            for mem in _find_zip_member(zf, "OUTC"):
                with zf.open(mem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1", errors="ignore").split("$")]
                    i_pid = hdr.index("primaryid")
                    i_cod = hdr.index("outc_cod")
                    for raw_line in f:
                        parts = raw_line.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_cod):
                            continue
                        pid = parts[i_pid].strip()
                        if pid in focal_cases:
                            focal_cases[pid]["outc"].add(parts[i_cod].strip().upper())

            # 2G: Read THER (start_dt / end_dt for start-to-stop/receipt duration)
            for mem in _find_zip_member(zf, "THER"):
                with zf.open(mem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1", errors="ignore").split("$")]
                    i_pid = hdr.index("primaryid")
                    i_seq = hdr.index("dsg_drug_seq")
                    i_st = hdr.index("start_dt")
                    i_en = hdr.index("end_dt")
                    for raw_line in f:
                        parts = raw_line.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_seq, i_st, i_en):
                            continue
                        pid = parts[i_pid].strip()
                        if pid in focal_cases:
                            focal_cases[pid]["ther_by_seq"][parts[i_seq].strip()].append(
                                (parts[i_st].strip(), parts[i_en].strip())
                            )

    print(f"  Pass 2 complete: extracted {len(focal_cases):,} globally deduplicated focal cases across 7 target drugs.")

    # Annotate report-level & drug-entry-level indications for every focal case
    for pid, rec in focal_cases.items():
        rec["indi_flags_report"] = fc.classify_indications(rec["indi_all"])
        rec["indi_flags_drug"] = {}
        for d, seqs in rec["focal_seqs"].items():
            d_indis = set()
            for sq in seqs:
                d_indis |= rec["indi_by_seq"].get(sq, set())
            rec["indi_flags_drug"][d] = fc.classify_indications(d_indis)
        rec["is_serious"] = bool(rec["outc"])

    # Helper to select suspect cases (PS or SS) for a single focal drug under indication filter
    def select_cohort(
        drug: str,
        indication_mode: str,
        exclude_drugs: set[str] | None = None,
        min_init_fda: str = "",
        exclude_oncology: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        selected: list[dict[str, Any]] = []
        counts = {"suspect_all_ind": 0, "excluded_dual": 0, "excluded_oncology": 0, "drug_entry_match": 0, "report_only_match": 0}
        for pid in sorted(focal_cases):
            rec = focal_cases[pid]
            roles = rec["focal_drugs"].get(drug)
            if not roles or not (set(roles) & {"PS", "SS"}):
                continue
            counts["suspect_all_ind"] += 1
            if exclude_drugs and any(
                ed in rec["focal_drugs"] and bool(set(rec["focal_drugs"][ed]) & {"PS", "SS", "C", "I"})
                for ed in exclude_drugs
            ):
                counts["excluded_dual"] += 1
                continue
            rf = rec["indi_flags_report"]
            df_d = rec["indi_flags_drug"].get(drug, {})
            if exclude_oncology and rf["is_oncology"]:
                counts["excluded_oncology"] += 1
                continue
            if min_init_fda:
                idt = rec["init_fda_dt"] or rec["fda_dt"]
                if not idt or idt < min_init_fda:
                    continue

            match_r = False
            match_d = False
            if indication_mode == "SLE_NON_LN":
                match_r = rf["is_sle_non_ln"]
                match_d = df_d.get("is_sle_non_ln", False)
            elif indication_mode == "SLE_ALL":
                match_r = rf["is_sle_any"]
                match_d = df_d.get("is_sle_any", False)
            elif indication_mode == "LN":
                match_r = rf["is_ln"]
                match_d = df_d.get("is_ln", False)
            elif indication_mode == "LN_OR_SLE":
                match_r = rf["is_sle_any"]
                match_d = df_d.get("is_sle_any", False)
            elif indication_mode == "IGAN":
                match_r = rf["is_igan"]
                match_d = df_d.get("is_igan", False)
            elif indication_mode == "IGAN_OR_UNSPEC_NON_ONC":
                # For Voyxact/Trutakna (approved ONLY for IgAN in Nov 2025 / Jul 2026), include IgAN + blank/product-use indication while auditing explicit IgAN share
                match_r = rf["is_igan"] or (not rf["is_sle_any"] and not rf["is_oncology"] and not rf["is_nmosd_igg4_mg"])
                match_d = df_d.get("is_igan", False)
            elif indication_mode == "NMOSD_IGG4_MG":
                match_r = rf["is_nmosd_igg4_mg"]
                match_d = df_d.get("is_nmosd_igg4_mg", False)
            else:
                raise ValueError(indication_mode)

            if match_r:
                if match_d:
                    counts["drug_entry_match"] += 1
                else:
                    counts["report_only_match"] += 1
                item = dict(rec)
                item["drug_group"] = f"{drug}_{indication_mode}"
                item["is_ps"] = "PS" in roles
                item["is_drug_entry_indication"] = bool(match_d)
                selected.append(item)
        return selected, counts

    # =========================================================================
    # Build Named Surveillance Cohorts & Demographics + Quarterly Trends + Durations
    # =========================================================================
    cohort_defs = [
        ("BELIMUMAB_SLE_nonLN", "BELIMUMAB", "SLE_NON_LN", set(), ""),
        ("ANIFROLUMAB_SLE_nonLN", "ANIFROLUMAB", "SLE_NON_LN", set(), ""),
        ("BELIMUMAB_SLE_ALL", "BELIMUMAB", "SLE_ALL", set(), ""),
        ("ANIFROLUMAB_SLE_ALL", "ANIFROLUMAB", "SLE_ALL", set(), ""),
        ("BELIMUMAB_LN", "BELIMUMAB", "LN", set(), ""),
        ("VOCLOSPORIN_LN", "VOCLOSPORIN", "LN", set(), ""),
        ("OBINUTUZUMAB_LN_SLE", "OBINUTUZUMAB", "LN_OR_SLE", set(), ""),
        ("OBINUTUZUMAB_LN_ONLY", "OBINUTUZUMAB", "LN", set(), ""),
        ("SIBEPRENLIMAB_IGAN_EXPLICIT", "SIBEPRENLIMAB", "IGAN", set(), "20251125"),
        ("SIBEPRENLIMAB_POSTLAUNCH_ALL", "SIBEPRENLIMAB", "IGAN_OR_UNSPEC_NON_ONC", set(), "20251125"),
        ("ATACICEPT_POSTLAUNCH_ALL", "ATACICEPT", "IGAN_OR_UNSPEC_NON_ONC", set(), "20260707"),
        ("INEBILIZUMAB_AUTOIMMUNE", "INEBILIZUMAB", "NMOSD_IGG4_MG", set(), ""),
    ]

    cohorts_map: dict[str, list[dict[str, Any]]] = {}
    cohort_meta: dict[str, dict[str, int]] = {}
    demo_rows: list[dict[str, Any]] = []
    trend_rows: list[dict[str, Any]] = []
    stratum_rows: list[dict[str, Any]] = []
    dur_rows: list[dict[str, Any]] = []

    for cid, drug, imode, ex_d, min_dt in cohort_defs:
        cases, meta_c = select_cohort(drug, imode, ex_d, min_dt)
        cohorts_map[cid] = cases
        cohort_meta[cid] = meta_c
        n = len(cases)
        ages = [c["age_yr"] for c in cases if c["age_yr"] is not None]
        n_f = sum(1 for c in cases if c["sex"] == "F")
        n_m = sum(1 for c in cases if c["sex"] == "M")
        n_hp = sum(1 for c in cases if c["reporter"] == "HP")
        n_cn = sum(1 for c in cases if c["reporter"] == "CN")
        n_us = sum(1 for c in cases if c["region"] == "US")
        n_eu = sum(1 for c in cases if c["region"] == "EU")
        n_jp = sum(1 for c in cases if c["region"] == "JP")
        n_lit = sum(1 for c in cases if c["is_literature"])
        n_ser = sum(1 for c in cases if c["is_serious"])
        n_de = sum(1 for c in cases if "DE" in c["outc"])
        n_ps = sum(1 for c in cases if c["is_ps"])
        # Key endpoint prevalence for standalone surveillance summary (especially Sibeprenlimab/Atacicept/Inebilizumab)
        ep_prev = {
            ep: sum(1 for c in cases if fc.case_matches_endpoint(c["pts"], c["outc"], ep))
            for ep in ("herpes_zoster_pure", "serious_opportunistic_infection", "hypogammaglobulinemia", "infusion_hypersensitivity", "aki_nephrotoxicity", "hepatic_injury")
        }
        demo_rows.append({
            "cohort_id": cid,
            "drug": drug,
            "indication_stratum": imode,
            "n_cases": n,
            "n_drug_entry_indication": meta_c["drug_entry_match"],
            "n_report_only_indication": meta_c["report_only_match"],
            "n_excluded_oncology": meta_c["excluded_oncology"],
            "pct_primary_suspect": round(100.0 * n_ps / max(1, n), 1),
            "median_age_yr": round(float(np.median(ages)), 1) if ages else "",
            "iqr_age_yr": f"{np.percentile(ages, 25):.1f}-{np.percentile(ages, 75):.1f}" if len(ages) >= 4 else "",
            "n_with_age": len(ages),
            "pct_female_known": round(100.0 * n_f / max(1, n_f + n_m), 1) if (n_f + n_m) else "",
            "pct_hcp": round(100.0 * n_hp / max(1, n), 1),
            "pct_consumer": round(100.0 * n_cn / max(1, n), 1),
            "pct_us": round(100.0 * n_us / max(1, n), 1),
            "pct_eu": round(100.0 * n_eu / max(1, n), 1),
            "pct_jp": round(100.0 * n_jp / max(1, n), 1),
            "pct_literature": round(100.0 * n_lit / max(1, n), 1),
            "pct_serious": round(100.0 * n_ser / max(1, n), 1),
            "n_fatal": n_de,
            "pct_fatal": round(100.0 * n_de / max(1, n), 2),
            "n_herpes_zoster": ep_prev["herpes_zoster_pure"],
            "n_serious_infection": ep_prev["serious_opportunistic_infection"],
            "n_hypogammaglobulinemia": ep_prev["hypogammaglobulinemia"],
            "n_infusion_hypersensitivity": ep_prev["infusion_hypersensitivity"],
            "n_aki_nephrotoxicity": ep_prev["aki_nephrotoxicity"],
            "n_hepatic_injury": ep_prev["hepatic_injury"],
        })

        # Quarterly reporting trend
        q_cnt = Counter(c["quarter"] for c in cases)
        for q in sorted({fc.quarter_sort_key(_quarter_from_zip(z)): _quarter_from_zip(z) for z in zips}.values(), key=fc.quarter_sort_key):
            q_cases = [c for c in cases if c["quarter"] == q]
            trend_rows.append({
                "cohort_id": cid,
                "drug": drug,
                "quarter": q,
                "n_cases": len(q_cases),
                "n_hcp": sum(1 for c in q_cases if c["reporter"] == "HP"),
                "n_serious": sum(1 for c in q_cases if c["is_serious"]),
                "n_fatal": sum(1 for c in q_cases if "DE" in c["outc"]),
            })

        # Stratum summary (region x reporter)
        for reg in ("US", "EU", "JP", "OTHER"):
            rc = [c for c in cases if c["region"] == reg]
            stratum_rows.append({
                "cohort_id": cid,
                "stratum_type": "region",
                "stratum_value": reg,
                "n_cases": len(rc),
                "pct_of_cohort": round(100.0 * len(rc) / max(1, n), 1),
                "n_serious": sum(1 for c in rc if c["is_serious"]),
                "n_fatal": sum(1 for c in rc if "DE" in c["outc"]),
            })
        for rep in ("HP", "CN", "UNK"):
            rc = [c for c in cases if c["reporter"] == rep]
            stratum_rows.append({
                "cohort_id": cid,
                "stratum_type": "reporter",
                "stratum_value": rep,
                "n_cases": len(rc),
                "pct_of_cohort": round(100.0 * len(rc) / max(1, n), 1),
                "n_serious": sum(1 for c in rc if c["is_serious"]),
                "n_fatal": sum(1 for c in rc if "DE" in c["outc"]),
            })

        # Start-to-stop/receipt duration (strictly labeled as start-to-stop/receipt duration, NEVER "onset"!)
        # Deterministic rule: sort all (drug_seq, start_dt, end_dt) records and select earliest valid start_dt,
        # breaking ties by longest valid non-negative interval (0 <= days <= 3650), then lowest drug_seq.
        durs: list[int] = []
        for c in cases:
            seqs = sorted(c["focal_seqs"].get(drug, set()), key=lambda x: (fc.safe_int(x), x))
            fda_ord = fc.parse_faers_date_days(c["fda_dt"])
            cand_intervals: list[tuple[int, int, int, str, int]] = []
            for sq in seqs:
                for st_s, en_s in sorted(c["ther_by_seq"].get(sq, [])):
                    st_ord = fc.parse_faers_date_days(st_s)
                    if st_ord is None:
                        continue
                    en_ord = fc.parse_faers_date_days(en_s) or fda_ord
                    if en_ord is not None and 0 <= (en_ord - st_ord) <= 3650:
                        dur_d = en_ord - st_ord
                        cand_intervals.append((st_ord, -dur_d, fc.safe_int(sq), sq, dur_d))
            if cand_intervals:
                best_iv = min(cand_intervals)
                durs.append(best_iv[4])
        dur_rows.append({
            "cohort_id": cid,
            "drug": drug,
            "n_total_cases": n,
            "n_with_valid_dates": len(durs),
            "pct_with_dates": round(100.0 * len(durs) / max(1, n), 1),
            "median_start_to_stop_or_receipt_days": round(float(np.median(durs)), 1) if durs else "",
            "iqr_days": f"{np.percentile(durs, 25):.0f}-{np.percentile(durs, 75):.0f}" if len(durs) >= 4 else "",
            "label_note": f"median start-to-stop/receipt duration (n = {len(durs)}/{n} with dates)",
        })

    # =========================================================================
    # Strict Disjoint Head-to-Head Active-Comparator Contrasts + Full Sensitivity Battery
    # =========================================================================
    h2h_specs = [
        {
            "contrast_id": "SLE_nonLN_Anifrolumab_vs_Belimumab",
            "label": "SLE (Non-LN): Anifrolumab vs Belimumab",
            "drug_a": "ANIFROLUMAB",
            "drug_b": "BELIMUMAB",
            "indication_mode": "SLE_NON_LN",
            "post_window_dt": "20240701",
            "endpoints": [
                "herpes_zoster_pure", "serious_opportunistic_infection", "fungal_tb_opportunistic",
                "depression_suicidality", "infusion_hypersensitivity", "pml_hbv_reactivation",
                "malignancy_any", "aki_nephrotoxicity", "hepatic_injury", "fatal_outcome",
            ],
        },
        {
            "contrast_id": "SLE_ALL_Anifrolumab_vs_Belimumab",
            "label": "SLE + LN Pooled (Sensitivity): Anifrolumab vs Belimumab",
            "drug_a": "ANIFROLUMAB",
            "drug_b": "BELIMUMAB",
            "indication_mode": "SLE_ALL",
            "post_window_dt": "20240701",
            "endpoints": [
                "herpes_zoster_pure", "serious_opportunistic_infection", "fungal_tb_opportunistic",
                "depression_suicidality", "infusion_hypersensitivity", "pml_hbv_reactivation",
                "malignancy_any", "aki_nephrotoxicity", "fatal_outcome",
            ],
        },
        {
            "contrast_id": "LN_Voclosporin_vs_Belimumab",
            "label": "Lupus Nephritis (Report-Level LN Match): Voclosporin vs Belimumab",
            "drug_a": "VOCLOSPORIN",
            "drug_b": "BELIMUMAB",
            "indication_mode": "LN",
            "post_window_dt": "20240701",
            "endpoints": [
                "aki_nephrotoxicity", "hypertension_crisis", "qt_arrhythmia",
                "neurotoxicity_pres_tremor", "herpes_zoster_pure", "serious_opportunistic_infection",
                "fungal_tb_opportunistic", "depression_suicidality", "infusion_hypersensitivity",
                "malignancy_any", "fatal_outcome",
            ],
        },
        {
            "contrast_id": "LN_ONLY_Obinutuzumab_vs_Belimumab",
            "label": "Lupus Nephritis Only (Report-Level LN Match, Zero Oncology): Obinutuzumab vs Belimumab",
            "drug_a": "OBINUTUZUMAB",
            "drug_b": "BELIMUMAB",
            "indication_mode": "LN",
            "post_window_dt": "20251017",
            "endpoints": [
                "infusion_hypersensitivity", "serious_opportunistic_infection", "hypogammaglobulinemia",
                "pml_hbv_reactivation", "herpes_zoster_pure", "aki_nephrotoxicity",
                "malignancy_any", "fatal_outcome",
            ],
        },
        {
            "contrast_id": "LN_SLE_Obinutuzumab_vs_Belimumab",
            "label": "Lupus Nephritis / SLE Pooled (Zero Oncology): Obinutuzumab vs Belimumab",
            "drug_a": "OBINUTUZUMAB",
            "drug_b": "BELIMUMAB",
            "indication_mode": "LN_OR_SLE",
            "post_window_dt": "20251017",
            "endpoints": [
                "infusion_hypersensitivity", "serious_opportunistic_infection", "hypogammaglobulinemia",
                "pml_hbv_reactivation", "herpes_zoster_pure", "aki_nephrotoxicity",
                "malignancy_any", "fatal_outcome",
            ],
        },
        {
            "contrast_id": "LN_ONLY_Obinutuzumab_vs_Voclosporin",
            "label": "Lupus Nephritis Only (Report-Level LN Match, Zero Oncology): Obinutuzumab vs Voclosporin",
            "drug_a": "OBINUTUZUMAB",
            "drug_b": "VOCLOSPORIN",
            "indication_mode": "LN",
            "post_window_dt": "20251017",
            "endpoints": [
                "infusion_hypersensitivity", "serious_opportunistic_infection", "hypogammaglobulinemia",
                "pml_hbv_reactivation", "aki_nephrotoxicity", "hypertension_crisis",
                "neurotoxicity_pres_tremor", "fatal_outcome",
            ],
        },
        {
            "contrast_id": "LN_SLE_Obinutuzumab_vs_Voclosporin",
            "label": "Lupus Nephritis / SLE Pooled (Zero Oncology): Obinutuzumab vs Voclosporin",
            "drug_a": "OBINUTUZUMAB",
            "drug_b": "VOCLOSPORIN",
            "indication_mode": "LN_OR_SLE",
            "post_window_dt": "20251017",
            "endpoints": [
                "infusion_hypersensitivity", "serious_opportunistic_infection", "hypogammaglobulinemia",
                "pml_hbv_reactivation", "aki_nephrotoxicity", "hypertension_crisis",
                "neurotoxicity_pres_tremor", "fatal_outcome",
            ],
        },
    ]

    h2h_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    echo_audit_rows: list[dict[str, Any]] = []
    disjoint_summary: dict[str, Any] = {}
    disjoint_arm_cases: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}

    def eval_2x2(cases_a: list[dict[str, Any]], cases_b: list[dict[str, Any]], ep: str) -> tuple[int, int, int, int, dict[str, float]]:
        a = sum(1 for c in cases_a if fc.case_matches_endpoint(c["pts"], c["outc"], ep))
        b = len(cases_a) - a
        cc = sum(1 for c in cases_b if fc.case_matches_endpoint(c["pts"], c["outc"], ep))
        d = len(cases_b) - cc
        return a, b, cc, d, fc.fisher_or_ci(a, b, cc, d)

    def eval_mh(cases_a: list[dict[str, Any]], cases_b: list[dict[str, Any]], ep: str, key: str, levels: tuple[str, ...]) -> dict[str, float]:
        strata = []
        for lv in levels:
            sa = [c for c in cases_a if c[key] == lv]
            sb = [c for c in cases_b if c[key] == lv]
            a = sum(1 for c in sa if fc.case_matches_endpoint(c["pts"], c["outc"], ep))
            cc = sum(1 for c in sb if fc.case_matches_endpoint(c["pts"], c["outc"], ep))
            strata.append((a, len(sa) - a, cc, len(sb) - cc))
        return fc.mantel_haenszel_or(strata)

    for sp in h2h_specs:
        cid = sp["contrast_id"]
        da, db, imode = sp["drug_a"], sp["drug_b"], sp["indication_mode"]
        cases_a, meta_a = select_cohort(da, imode, exclude_drugs={db})
        cases_b, meta_b = select_cohort(db, imode, exclude_drugs={da})
        disjoint_arm_cases[cid] = (cases_a, cases_b)
        disjoint_summary[cid] = {
            "drug_a": da,
            "n_a": len(cases_a),
            "drug_entry_n_a": meta_a["drug_entry_match"],
            "dual_excluded_a": meta_a["excluded_dual"],
            "onc_excluded_a": meta_a["excluded_oncology"],
            "drug_b": db,
            "n_b": len(cases_b),
            "drug_entry_n_b": meta_b["drug_entry_match"],
            "dual_excluded_b": meta_b["excluded_dual"],
            "onc_excluded_b": meta_b["excluded_oncology"],
        }

        # Echo deduplication on both arms
        dedup_a, echo_a = fc.programmatic_echo_dedup(cases_a)
        dedup_b, echo_b = fc.programmatic_echo_dedup(cases_b)
        for er in echo_a + echo_b:
            er["contrast_id"] = cid
            echo_audit_rows.append(er)

        contrast_recs = []
        for ep in sp["endpoints"]:
            a, b, cc, d, st = eval_2x2(cases_a, cases_b, ep)
            mh_reg = eval_mh(cases_a, cases_b, ep, "region", ("US", "EU", "JP", "OTHER"))
            mh_rep = eval_mh(cases_a, cases_b, ep, "reporter", ("HP", "CN", "UNK"))
            # Echo-deduped OR
            ea, eb, ec, ed, est = eval_2x2(dedup_a, dedup_b, ep)

            contrast_recs.append({
                "contrast_id": cid,
                "contrast_label": sp["label"],
                "drug_a": da,
                "drug_b": db,
                "endpoint_key": ep,
                "endpoint_label": fc.ENDPOINT_DEFS[ep]["label"],
                "endpoint_type": fc.ENDPOINT_DEFS[ep]["type"],
                "a_events": a,
                "a_total": len(cases_a),
                "a_pct": round(100.0 * a / max(1, len(cases_a)), 2),
                "b_events": cc,
                "b_total": len(cases_b),
                "b_pct": round(100.0 * cc / max(1, len(cases_b)), 2),
                "crude_or": round(st["or"], 4),
                "crude_ci_low": round(st["ci_low"], 4),
                "crude_ci_high": round(st["ci_high"], 4),
                "crude_p": st["p_value"],
                "haldane_corrected": st["haldane_corrected"],
                "region_mh_or": round(mh_reg["mh_or"], 4) if np.isfinite(mh_reg["mh_or"]) else "",
                "region_mh_ci_low": round(mh_reg["mh_ci_low"], 4) if np.isfinite(mh_reg["mh_ci_low"]) else "",
                "region_mh_ci_high": round(mh_reg["mh_ci_high"], 4) if np.isfinite(mh_reg["mh_ci_high"]) else "",
                "region_mh_p": mh_reg["mh_p"] if np.isfinite(mh_reg["mh_p"]) else "",
                "reporter_mh_or": round(mh_rep["mh_or"], 4) if np.isfinite(mh_rep["mh_or"]) else "",
                "reporter_mh_ci_low": round(mh_rep["mh_ci_low"], 4) if np.isfinite(mh_rep["mh_ci_low"]) else "",
                "reporter_mh_ci_high": round(mh_rep["mh_ci_high"], 4) if np.isfinite(mh_rep["mh_ci_high"]) else "",
                "reporter_mh_p": mh_rep["mh_p"] if np.isfinite(mh_rep["mh_p"]) else "",
                "echo_dedup_a_events": ea,
                "echo_dedup_b_events": ec,
                "echo_dedup_or": round(est["or"], 4),
                "echo_dedup_p": est["p_value"],
            })

            # Full sensitivity battery (including Drug_Entry_Only_Indication & Post-Approval Window!)
            sens_subsets = [
                ("Crude_Full", cases_a, cases_b),
                ("Drug_Entry_Only_Indication", [c for c in cases_a if c["is_drug_entry_indication"]], [c for c in cases_b if c["is_drug_entry_indication"]]),
                ("Non_Literature_Only", [c for c in cases_a if not c["is_literature"]], [c for c in cases_b if not c["is_literature"]]),
                ("Serious_Only", [c for c in cases_a if c["is_serious"]], [c for c in cases_b if c["is_serious"]]),
                ("US_Only", [c for c in cases_a if c["region"] == "US"], [c for c in cases_b if c["region"] == "US"]),
                ("Age_60_Plus", [c for c in cases_a if c["age_yr"] is not None and c["age_yr"] >= 60.0], [c for c in cases_b if c["age_yr"] is not None and c["age_yr"] >= 60.0]),
                ("Primary_Suspect_Only", [c for c in cases_a if c["is_ps"]], [c for c in cases_b if c["is_ps"]]),
                ("Init_FDA_PostWindow", [c for c in cases_a if (c["init_fda_dt"] or c["fda_dt"]) >= sp["post_window_dt"]], [c for c in cases_b if (c["init_fda_dt"] or c["fda_dt"]) >= sp["post_window_dt"]]),
                ("Echo_Deduped", dedup_a, dedup_b),
            ]
            for sname, sa, sb in sens_subsets:
                if len(sa) == 0 or len(sb) == 0:
                    continue
                x1, x2, x3, x4, sst = eval_2x2(sa, sb, ep)
                sens_rows.append({
                    "contrast_id": cid,
                    "endpoint_key": ep,
                    "sensitivity_stratum": sname,
                    "a_events": x1,
                    "a_total": len(sa),
                    "b_events": x3,
                    "b_total": len(sb),
                    "or": round(sst["or"], 4),
                    "ci_low": round(sst["ci_low"], 4),
                    "ci_high": round(sst["ci_high"], 4),
                    "p_value": sst["p_value"],
                })
            # Also add Region MH and Reporter MH rows into sensitivity audit table
            if np.isfinite(mh_reg["mh_or"]):
                sens_rows.append({
                    "contrast_id": cid,
                    "endpoint_key": ep,
                    "sensitivity_stratum": "Region_MH_Stratified",
                    "a_events": a, "a_total": len(cases_a), "b_events": cc, "b_total": len(cases_b),
                    "or": round(mh_reg["mh_or"], 4),
                    "ci_low": round(mh_reg["mh_ci_low"], 4),
                    "ci_high": round(mh_reg["mh_ci_high"], 4),
                    "p_value": mh_reg["mh_p"],
                })
            if np.isfinite(mh_rep["mh_or"]):
                sens_rows.append({
                    "contrast_id": cid,
                    "endpoint_key": ep,
                    "sensitivity_stratum": "Reporter_MH_Stratified",
                    "a_events": a, "a_total": len(cases_a), "b_events": cc, "b_total": len(cases_b),
                    "or": round(mh_rep["mh_or"], 4),
                    "ci_low": round(mh_rep["mh_ci_low"], 4),
                    "ci_high": round(mh_rep["mh_ci_high"], 4),
                    "p_value": mh_rep["mh_p"],
                })

        # Within-contrast BH-FDR on crude p-values
        if contrast_recs:
            pvals = [r["crude_p"] for r in contrast_recs]
            _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
            for r, q in zip(contrast_recs, qvals):
                r["bh_fdr_q"] = float(q)
                h2h_rows.append(r)

    # Also echo-audit standalone Sibeprenlimab post-launch cohort!
    sib_cases = cohorts_map["SIBEPRENLIMAB_POSTLAUNCH_ALL"]
    _, sib_echo = fc.programmatic_echo_dedup(sib_cases)
    for er in sib_echo:
        er["contrast_id"] = "SIBEPRENLIMAB_POSTLAUNCH_ALL"
        echo_audit_rows.append(er)

    # =========================================================================
    # Combined Both-Arm Echo-Deduped + Canonical-Ingredient >=2-Drug Polypharmacy DDI Audit
    # =========================================================================
    ddi_tests = [
        ("VOCLOSPORIN", "LN", "CYP3A4_INHIBITOR", "aki_nephrotoxicity", "Focal_CYP3A4_DDI", "Voclosporin + CYP3A4 inhibitor -> AKI/Nephrotoxicity"),
        ("VOCLOSPORIN", "LN", "CYP3A4_INHIBITOR", "hypertension_crisis", "Focal_CYP3A4_DDI", "Voclosporin + CYP3A4 inhibitor -> Hypertension"),
        ("VOCLOSPORIN", "LN", "MMF_MYCOPHENOLATE", "serious_opportunistic_infection", "Focal_Combo_IS", "Voclosporin + MMF -> Targeted severe-infection PTs"),
        ("VOCLOSPORIN", "LN", "MMF_MYCOPHENOLATE", "aki_nephrotoxicity", "Focal_Combo_IS", "Voclosporin + MMF -> AKI/Nephrotoxicity"),
        ("VOCLOSPORIN", "LN", "SYSTEMIC_STEROID", "serious_opportunistic_infection", "Focal_Combo_IS", "Voclosporin + Systemic Steroid -> Targeted severe-infection PTs"),
        ("VOCLOSPORIN", "LN", "SYSTEMIC_STEROID", "hypertension_crisis", "Focal_Combo_IS", "Voclosporin + Systemic Steroid -> Hypertension"),
        ("ANIFROLUMAB", "SLE_ALL", "SYSTEMIC_STEROID", "herpes_zoster_pure", "Focal_Combo_IS", "Anifrolumab + Systemic Steroid -> Herpes Zoster"),
        ("ANIFROLUMAB", "SLE_ALL", "SYSTEMIC_STEROID", "serious_opportunistic_infection", "Focal_Combo_IS", "Anifrolumab + Systemic Steroid -> Targeted severe-infection PTs"),
        ("BELIMUMAB", "SLE_ALL", "SYSTEMIC_STEROID", "serious_opportunistic_infection", "Focal_Combo_IS", "Belimumab + Systemic Steroid -> Targeted severe-infection PTs"),
        ("BELIMUMAB", "SLE_ALL", "SYSTEMIC_STEROID", "herpes_zoster_pure", "Focal_Combo_IS", "Belimumab + Systemic Steroid -> Herpes Zoster"),
        ("BELIMUMAB", "SLE_ALL", "MMF_MYCOPHENOLATE", "serious_opportunistic_infection", "Focal_Combo_IS", "Belimumab + MMF -> Targeted severe-infection PTs"),
        # Two non-vacuous orthogonal negative controls
        ("BELIMUMAB", "SLE_ALL", "LEVOTHYROXINE_NEGCTRL", "arthralgia_headache_negctrl", "Negative_Control_1", "NegCtrl 1: Belimumab + Levothyroxine -> Arthralgia/Headache"),
        ("BELIMUMAB", "SLE_ALL", "VITAMIN_D_NEGCTRL", "herpes_zoster_pure", "Negative_Control_2", "NegCtrl 2: Belimumab + Vitamin D -> Herpes Zoster"),
    ]

    ddi_rows: list[dict[str, Any]] = []
    # Cache echo-deduped polypharmacy cohorts per (idx_drug, imode) so both arms share identical pre-split echo clustering
    poly_dedup_cache: dict[tuple[str, str], tuple[list[dict[str, Any]], int, int]] = {}
    for idx_drug, imode, comed_cls, ep, test_role, label in ddi_tests:
        ckey = (idx_drug, imode)
        if ckey not in poly_dedup_cache:
            base_cases, _ = select_cohort(idx_drug, imode, exclude_drugs=set())
            # Strict >=2 canonicalized active-ingredient polypharmacy restriction
            poly_raw = [c for c in base_cases if len(c["all_ingredients"]) >= 2]
            # Apply identical echo-deduplication clustering to BOTH arms combined BEFORE splitting exposure arms!
            poly_dedup, poly_echo = fc.programmatic_echo_dedup(poly_raw)
            poly_dedup_cache[ckey] = (poly_dedup, len(poly_raw), len(poly_raw) - len(poly_dedup))
        poly_cases, n_poly_raw, n_poly_echo_dropped = poly_dedup_cache[ckey]
        with_co = [c for c in poly_cases if comed_cls in c["comeds"]]
        without_co = [c for c in poly_cases if comed_cls not in c["comeds"]]
        a, b, cc, d, st = eval_2x2(with_co, without_co, ep)
        mh_reg = eval_mh(with_co, without_co, ep, "region", ("US", "EU", "JP", "OTHER"))

        # Intrinsic global FAERS co-drug background rate (outside our 7 focal drugs)
        bg_n = int(bg_comed_total.get(comed_cls, 0))
        bg_ev = int(bg_comed_ep.get(comed_cls, {}).get(ep, 0))
        bg_pct = round(100.0 * bg_ev / max(1, bg_n), 2) if bg_n else ""

        ddi_rows.append({
            "ddi_label": label,
            "test_role": test_role,
            "index_drug": idx_drug,
            "indication_stratum": imode,
            "comed_class": comed_cls,
            "endpoint_key": ep,
            "endpoint_label": fc.ENDPOINT_DEFS[ep]["label"],
            "n_poly_raw": n_poly_raw,
            "n_poly_echo_dropped": n_poly_echo_dropped,
            "n_poly_total": len(poly_cases),
            "with_comed_events": a,
            "with_comed_total": len(with_co),
            "with_comed_pct": round(100.0 * a / max(1, len(with_co)), 2) if with_co else 0.0,
            "without_comed_events": cc,
            "without_comed_total": len(without_co),
            "without_comed_pct": round(100.0 * cc / max(1, len(without_co)), 2) if without_co else 0.0,
            "ddi_or": round(st["or"], 4),
            "ddi_ci_low": round(st["ci_low"], 4),
            "ddi_ci_high": round(st["ci_high"], 4),
            "ddi_p": st["p_value"],
            "region_mh_or": round(mh_reg["mh_or"], 4) if np.isfinite(mh_reg["mh_or"]) else "",
            "region_mh_ci_low": round(mh_reg["mh_ci_low"], 4) if np.isfinite(mh_reg["mh_ci_low"]) else "",
            "region_mh_ci_high": round(mh_reg["mh_ci_high"], 4) if np.isfinite(mh_reg["mh_ci_high"]) else "",
            "region_mh_p": mh_reg["mh_p"] if np.isfinite(mh_reg["mh_p"]) else "",
            "intrinsic_codrug_bg_events": bg_ev,
            "intrinsic_codrug_bg_total": bg_n,
            "intrinsic_codrug_bg_pct": bg_pct,
        })

    if ddi_rows:
        _, qvals, _, _ = multipletests([r["ddi_p"] for r in ddi_rows], method="fdr_bh")
        for r, q in zip(ddi_rows, qvals):
            r["bh_fdr_q"] = float(q)

    # Deterministic alphabetical tie-breaking (-count, term) for top PTs!
    def top_pts_deterministic(case_list: list[dict[str, Any]], k: int = 15) -> list[dict[str, Any]]:
        cnt = Counter(pt for c in case_list for pt in c["pts"])
        ordered = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [{"pt": pt, "count": int(n)} for pt, n in ordered]

    def pt_audit_block(case_list: list[dict[str, Any]]) -> dict[str, int]:
        n_tot = len(case_list)
        return {
            "n_cases": n_tot,
            "agranulocytosis": sum(1 for c in case_list if "AGRANULOCYTOSIS" in c["pts"]),
            "neutropenia": sum(1 for c in case_list if "NEUTROPENIA" in c["pts"]),
            "febrile_neutropenia": sum(1 for c in case_list if "FEBRILE NEUTROPENIA" in c["pts"]),
            "off_label_use": sum(1 for c in case_list if "OFF LABEL USE" in c["pts"]),
            "infusion_related_reaction": sum(1 for c in case_list if "INFUSION RELATED REACTION" in c["pts"]),
            "pneumonia": sum(1 for c in case_list if "PNEUMONIA" in c["pts"]),
        }

    sib_pt_counts = top_pts_deterministic(sib_cases, 15)
    ata_cases = cohorts_map["ATACICEPT_POSTLAUNCH_ALL"]
    ata_pt_counts = top_pts_deterministic(ata_cases, 15)
    obi_ln_sle_cases = cohorts_map["OBINUTUZUMAB_LN_SLE"]
    obi_ln_only_cases = cohorts_map["OBINUTUZUMAB_LN_ONLY"]
    obi_pt_counts = top_pts_deterministic(obi_ln_sle_cases, 15)
    obi_pure_ln_pt_counts = top_pts_deterministic(obi_ln_only_cases, 15)

    # Distinct echo signatures and dropped caseids across all contrasts (preventing cross-contrast double-counting)
    distinct_echo_sigs: set[tuple[Any, ...]] = set()
    distinct_dropped_cids: set[str] = set()
    for er in echo_audit_rows:
        # Collapse drug_group to base drug so shared drug across contrasts counts once
        base_drug = str(er.get("drug_group", "")).split("_")[0]
        distinct_echo_sigs.add((base_drug, er["age_yr"], er["sex"], er["country"], er["event_dt"], er["top_pts"]))
        for dcid in str(er.get("dropped_caseids", "")).split("; "):
            dcid = dcid.strip()
            if dcid:
                distinct_dropped_cids.add(dcid)

    # Write all CSV & JSON outputs
    pd.DataFrame(demo_rows).to_csv(RESULTS_DIR / "faers_cohort_demographics.csv", index=False)
    pd.DataFrame(h2h_rows).to_csv(RESULTS_DIR / "faers_head_to_head_endpoints.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(RESULTS_DIR / "faers_sensitivity_audit.csv", index=False)
    pd.DataFrame(trend_rows).to_csv(RESULTS_DIR / "faers_quarterly_trend.csv", index=False)
    pd.DataFrame(stratum_rows).to_csv(RESULTS_DIR / "faers_stratum_summary.csv", index=False)
    pd.DataFrame(dur_rows).to_csv(RESULTS_DIR / "faers_duration_summary.csv", index=False)
    pd.DataFrame(echo_audit_rows).to_csv(RESULTS_DIR / "faers_case_echo_audit.csv", index=False)
    pd.DataFrame(ddi_rows).to_csv(RESULTS_DIR / "faers_ddi_forensics.csv", index=False)

    summary = {
        "quarters": [_quarter_from_zip(z) for z in zips],
        "n_quarters": len(zips),
        "raw_demo_rows": raw_demo_rows,
        "official_delete_ids": len(deleted_caseids),
        "deleted_demo_rows_excluded": deleted_demo_rows,
        "unique_global_cases": unique_global_cases,
        "superseded_rows_removed": superseded_rows,
        "focal_deduped_cases_total": len(focal_cases),
        "disjoint_contrasts": disjoint_summary,
        "echo_clusters_detected": len(echo_audit_rows),
        "total_excess_echo_cases": int(sum(r["excess_echo_cases"] for r in echo_audit_rows)),
        "distinct_echo_signatures_total": len(distinct_echo_sigs),
        "distinct_dropped_echo_caseids_total": len(distinct_dropped_cids),
        "obinutuzumab_cohort_pt_audit": {
            "pooled_ln_sle_standalone": pt_audit_block(obi_ln_sle_cases),
            "pure_ln_standalone": pt_audit_block(obi_ln_only_cases),
            "pure_ln_disjoint_vs_belimumab": pt_audit_block(disjoint_arm_cases["LN_ONLY_Obinutuzumab_vs_Belimumab"][0]),
            "pure_ln_disjoint_vs_voclosporin": pt_audit_block(disjoint_arm_cases["LN_ONLY_Obinutuzumab_vs_Voclosporin"][0]),
        },
        "sibeprenlimab_top_pts": sib_pt_counts,
        "atacicept_top_pts": ata_pt_counts,
        "obinutuzumab_ln_sle_top_pts": obi_pt_counts,
        "obinutuzumab_ln_only_top_pts": obi_pure_ln_pt_counts,
        "intrinsic_codrug_bg_totals": {k: int(bg_comed_total[k]) for k in sorted(bg_comed_total)},
    }
    (RESULTS_DIR / "faers_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  Wrote all FAERS tables & faers_summary.json ({len(h2h_rows)} H2H rows, {len(sens_rows)} sensitivity rows, {len(ddi_rows)} DDI rows, {len(echo_audit_rows)} echo clusters).")


def main() -> None:
    run_dailymed_spl_audit()
    run_faers_two_pass()
    print("[02b] DailyMed SPL + FAERS two-pass pipeline complete.")


if __name__ == "__main__":
    main()
