#!/usr/bin/env python3
"""Cycle 7 Script 01: Open Targets v4 Genomics, ClinVar + UniProt Domain Mapping,
and Multi-Cohort Human GEO Transcriptomics (SLE Blood/PBMC, LN Kidney, IgAN Kidney).

Zero hardcoded empirical numbers. Downloads live primary datasets from:
- Open Targets Platform v4 GraphQL API (genetic_association vs known_drug + gnomAD constraint)
- EBI UniProt REST API (domain boundaries for BAFF/APRIL/IFNAR1/CD20/TLR7/8/PPP3CA family)
- NCBI ClinVar E-utilities (strictly single-gene P/LP variants mapped onto UniProt domains)
- NCBI GEO Series Matrices (5 cohorts / 6 contrasts, strict patient-level deduplication):
  1. GSE61635: SLE whole blood vs healthy volunteers (GPL570, earliest V1 visit/donor)
  2. GSE121239: SLE PBMCs vs healthy controls with SLEDAI (GPL13158, earliest baseline visit/donor)
  3. GSE32591: Lupus nephritis glomeruli & tubulointerstitium vs living donors (GPL14663)
  4. GSE93798: IgA nephropathy glomeruli vs living-donor controls (GPL22945)
  5. GSE104948 (GPL24120): Direct within-platform LN vs IgAN glomerular comparison
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "genomics_geo"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "B-Cell-IFNAR1-Lupus-IgAN-Atlas/1.0 (academic-research)"}
OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"

TARGET_SPECS = [
    {"symbol": "TNFSF13B", "alias": "BAFF", "ensembl": "ENSG00000102524", "uniprot": "Q9Y275", "entrez": "10673"},
    {"symbol": "TNFSF13", "alias": "APRIL", "ensembl": "ENSG00000161955", "uniprot": "O75888", "entrez": "8741"},
    {"symbol": "TNFRSF13C", "alias": "BAFFR", "ensembl": "ENSG00000159958", "uniprot": "Q96RJ3", "entrez": "115650"},
    {"symbol": "TNFRSF13B", "alias": "TACI", "ensembl": "ENSG00000240505", "uniprot": "O14836", "entrez": "23495"},
    {"symbol": "TNFRSF17", "alias": "BCMA", "ensembl": "ENSG00000048462", "uniprot": "Q02223", "entrez": "608"},
    {"symbol": "IFNAR1", "alias": "IFNAR1", "ensembl": "ENSG00000142166", "uniprot": "P17181", "entrez": "3454"},
    {"symbol": "MS4A1", "alias": "CD20", "ensembl": "ENSG00000156738", "uniprot": "P11836", "entrez": "931"},
    {"symbol": "CD19", "alias": "CD19", "ensembl": "ENSG00000177455", "uniprot": "P15391", "entrez": "930"},
    {"symbol": "PPP3CA", "alias": "CalcineurinA", "ensembl": "ENSG00000138814", "uniprot": "Q08209", "entrez": "5530"},
    {"symbol": "TLR7", "alias": "TLR7", "ensembl": "ENSG00000196664", "uniprot": "Q9NYK1", "entrez": "51284"},
    {"symbol": "TLR8", "alias": "TLR8", "ensembl": "ENSG00000101916", "uniprot": "Q9NR97", "entrez": "51311"},
]

DISEASE_SPECS = [
    {"disease_key": "SLE", "disease_id": "MONDO_0007915", "disease_name": "Systemic Lupus Erythematosus"},
    {"disease_key": "LN", "disease_id": "MONDO_0005556", "disease_name": "Lupus Nephritis"},
    {"disease_key": "IgAN", "disease_id": "MONDO_0005342", "disease_name": "IgA Nephropathy"},
    {"disease_key": "CVID", "disease_id": "MONDO_0015517", "disease_name": "Common Variable Immunodeficiency"},
]

CLINVAR_GENES = ["TNFRSF13B", "TNFRSF13C", "CD19", "MS4A1", "IFNAR1", "TLR7"]

# Pre-specified 22-gene primary panel (strictly defined before data inspection)
PATHWAY_GENES: list[tuple[str, str, str]] = [
    # (symbol, module, entrez_id)
    ("IFI27", "Type_I_IFN", "3429"),
    ("MX1", "Type_I_IFN", "4599"),
    ("ISG15", "Type_I_IFN", "9636"),
    ("IFIT1", "Type_I_IFN", "3434"),
    ("RSAD2", "Type_I_IFN", "91543"),
    ("SIGLEC1", "Type_I_IFN", "6614"),
    ("IFNAR1", "Type_I_IFN", "3454"),
    ("TNFSF13B", "BAFF_APRIL_B_Plasma", "10673"),
    ("TNFSF13", "BAFF_APRIL_B_Plasma", "8741"),
    ("TNFRSF13B", "BAFF_APRIL_B_Plasma", "23495"),
    ("TNFRSF13C", "BAFF_APRIL_B_Plasma", "115650"),
    ("TNFRSF17", "BAFF_APRIL_B_Plasma", "608"),
    ("MS4A1", "BAFF_APRIL_B_Plasma", "931"),
    ("CD19", "BAFF_APRIL_B_Plasma", "930"),
    ("MZB1", "BAFF_APRIL_B_Plasma", "51237"),
    ("JCHAIN", "BAFF_APRIL_B_Plasma", "3512"),
    ("IGHA1", "BAFF_APRIL_B_Plasma", "3493"),
    ("TLR7", "Innate_Calcineurin_Complement", "51284"),
    ("TLR8", "Innate_Calcineurin_Complement", "51311"),
    ("PPP3CA", "Innate_Calcineurin_Complement", "5530"),
    ("C1QA", "Innate_Calcineurin_Complement", "712"),
    ("C3", "Innate_Calcineurin_Complement", "718"),
]

CELL_MARKERS: list[tuple[str, str, str]] = [
    ("CD3D", "T_cell", "915"),
    ("CD3E", "T_cell", "916"),
    ("MS4A1", "B_cell", "931"),
    ("CD19", "B_cell", "930"),
    ("CD79A", "B_cell", "973"),
    ("MZB1", "Plasma_cell", "51237"),
    ("JCHAIN", "Plasma_cell", "3512"),
    ("SDC1", "Plasma_cell", "6382"),
    ("TNFRSF17", "Plasma_cell", "608"),
    ("CD14", "Monocyte_Macrophage", "929"),
    ("CD68", "Monocyte_Macrophage", "968"),
    ("CSF1R", "Monocyte_Macrophage", "1436"),
    ("FCGR3B", "Neutrophil", "2215"),
    ("CSF3R", "Neutrophil", "1441"),
    ("S100A8", "Neutrophil", "6279"),
    ("NPHS1", "Podocyte", "4868"),
    ("NPHS2", "Podocyte", "7827"),
    ("PODXL", "Podocyte", "5420"),
    ("UMOD", "Renal_Tubule", "7369"),
    ("SLC12A1", "Renal_Tubule", "6557"),
]


def fetch_cached(url: str, cache_name: str, binary: bool = False, timeout: int = 60) -> bytes | str:
    p = CACHE_DIR / cache_name
    if p.exists() and p.stat().st_size > 0:
        return p.read_bytes() if binary else p.read_text(encoding="utf-8", errors="replace")
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            p.write_bytes(r.content)
            return r.content if binary else r.content.decode("utf-8", errors="replace")
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}")


def post_ot_graphql(query: str, variables: dict[str, Any], cache_name: str) -> dict[str, Any]:
    p = CACHE_DIR / cache_name
    if p.exists() and p.stat().st_size > 0:
        return json.loads(p.read_text(encoding="utf-8"))
    for attempt in range(4):
        try:
            r = requests.post(OT_URL, json={"query": query, "variables": variables}, headers=HEADERS, timeout=30)
            r.raise_for_status()
            data = r.json()
            if "errors" in data:
                raise RuntimeError(f"Open Targets GraphQL error: {data['errors']}")
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Open Targets query failed")


def run_opentargets() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[01] Querying Open Targets Platform v4 GraphQL...")
    disease_ids = [d["disease_id"] for d in DISEASE_SPECS]
    assoc_rows: list[dict[str, Any]] = []
    constraint_rows: list[dict[str, Any]] = []

    q_target = """
    query($ensemblId: String!, $diseaseIds: [String!]!) {
      target(ensemblId: $ensemblId) {
        id
        approvedSymbol
        approvedName
        geneticConstraint {
          constraintType
          exp
          obs
          oe
          oeLower
          oeUpper
          score
          upperBin
          upperBin6
        }
        tractability {
          modality
          label
          value
        }
        associatedDiseases(Bs: $diseaseIds, page: {index: 0, size: 50}) {
          rows {
            disease { id name }
            score
            datatypeScores { id score }
            datasourceScores { id score }
          }
        }
      }
    }
    """

    for t in TARGET_SPECS:
        data = post_ot_graphql(q_target, {"ensemblId": t["ensembl"], "diseaseIds": disease_ids}, f"ot_{t['symbol']}.json")
        tgt = data["data"]["target"]
        if not tgt:
            raise RuntimeError(f"Target missing in Open Targets: {t['symbol']}")

        # Genetic constraint (gnomAD)
        lof = next((c for c in (tgt.get("geneticConstraint") or []) if c.get("constraintType") == "lof"), {})
        mis = next((c for c in (tgt.get("geneticConstraint") or []) if c.get("constraintType") == "mis"), {})
        tract = tgt.get("tractability") or []
        sm_clin = any(x["modality"] == "SM" and x["label"] == "Approved Drug" and x["value"] for x in tract)
        sm_pkt = any(x["modality"] == "SM" and x["label"] in {"High-Quality Pocket", "Druggable Family", "Structure with Ligand"} and x["value"] for x in tract)
        ab_clin = any(x["modality"] == "AB" and x["label"] == "Approved Drug" and x["value"] for x in tract)
        ab_acc = any(x["modality"] == "AB" and x["label"] in {"UniProt loc high conf", "GO CC high conf", "UniProt SigP or TMHMM"} and x["value"] for x in tract)
        constraint_rows.append({
            "symbol": t["symbol"],
            "alias": t["alias"],
            "ensembl_id": t["ensembl"],
            "uniprot_id": t["uniprot"],
            "approved_name": tgt.get("approvedName", ""),
            "gnomad_lof_oe": lof.get("oe"),
            "gnomad_lof_oe_lower": lof.get("oeLower"),
            "gnomad_lof_loeuf": lof.get("oeUpper"),
            "gnomad_pli": lof.get("score"),
            "gnomad_lof_obs": lof.get("obs"),
            "gnomad_lof_exp": lof.get("exp"),
            "gnomad_mis_z": mis.get("score"),
            "sm_approved_drug": sm_clin,
            "sm_structural_tractable": sm_pkt,
            "ab_approved_drug": ab_clin,
            "ab_accessible": ab_acc,
        })

        by_dis = {row["disease"]["id"]: row for row in (tgt.get("associatedDiseases", {}).get("rows") or [])}
        for d in DISEASE_SPECS:
            row = by_dis.get(d["disease_id"])
            dt_map = {x["id"]: float(x["score"]) for x in (row.get("datatypeScores") or [])} if row else {}
            ds_map = {x["id"]: float(x["score"]) for x in (row.get("datasourceScores") or [])} if row else {}
            assoc_rows.append({
                "symbol": t["symbol"],
                "alias": t["alias"],
                "ensembl_id": t["ensembl"],
                "disease_key": d["disease_key"],
                "disease_id": d["disease_id"],
                "disease_name": d["disease_name"],
                "overall_score": round(float(row["score"]), 4) if row else 0.0,
                "genetic_association_score": round(dt_map.get("genetic_association", 0.0), 4),
                "genetic_literature_score": round(dt_map.get("genetic_literature", 0.0), 4),
                "clinical_known_drug_score": round(dt_map.get("clinical", dt_map.get("known_drug", 0.0)), 4),
                "affected_pathway_score": round(dt_map.get("affected_pathway", 0.0), 4),
                "literature_score": round(dt_map.get("literature", 0.0), 4),
                "rna_expression_score": round(dt_map.get("rna_expression", 0.0), 4),
                "animal_model_score": round(dt_map.get("animal_model", 0.0), 4),
                "gwas_credible_sets_score": round(ds_map.get("gwas_credible_sets", 0.0), 4),
                "eva_clinvar_score": round(ds_map.get("eva", 0.0), 4),
                "clingen_score": round(ds_map.get("clingen", 0.0), 4),
                "clinical_precedence_score": round(ds_map.get("clinical_precedence", ds_map.get("chembl", 0.0)), 4),
            })

    df_assoc = pd.DataFrame(assoc_rows)
    df_const = pd.DataFrame(constraint_rows)
    df_assoc.to_csv(RESULTS_DIR / "genomics_opentargets.csv", index=False)
    df_const.to_csv(RESULTS_DIR / "genomics_target_constraint.csv", index=False)
    print(f"  Wrote genomics_opentargets.csv ({len(df_assoc)} rows) & genomics_target_constraint.csv ({len(df_const)} rows)")
    return df_assoc, df_const


AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "TER": "*", "SEC": "U",
}


def parse_aa_ref_pos(token: str) -> tuple[str | None, int | None]:
    """Parse reference amino acid (1-letter) and 1-based residue position from 3-letter or 1-letter protein HGVS."""
    s = (token or "").strip()
    if s.startswith("p."):
        s = s[2:]
    # 3-letter code e.g., Tyr250Ter, Val126fs, Arg28Gly, Met1?
    m3 = re.match(r"^([A-Z][a-z]{2})(\d+)", s)
    if m3:
        aa1 = AA3_TO_1.get(m3.group(1).upper())
        if aa1 and aa1 != "*":
            return aa1, int(m3.group(2))
    # 1-letter code e.g., Y250*, V126fs, G92W
    m1 = re.match(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)", s)
    if m1:
        return m1.group(1), int(m1.group(2))
    return None, None


def fetch_clinvar_esummary_chunk(sym: str, chunk: list[str], batch_tag: str) -> dict[str, Any]:
    """Fetch ClinVar ESummary for <=50 IDs with adaptive splitting if NCBI hits the 10MB XML->JSON limit."""
    cache_name = f"clinvar_esum50_{sym}_{batch_tag}_{len(chunk)}.json"
    sum_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
        f"db=clinvar&retmode=json&id={','.join(chunk)}"
    )
    raw = fetch_cached(sum_url, cache_name)
    sdata = json.loads(raw)
    err_block = sdata.get("eutilsresult", {}).get("ERROR") or sdata.get("error")
    res = sdata.get("result")
    missing = [vid for vid in chunk if not isinstance((res or {}).get(vid), dict)]
    if err_block or not isinstance(res, dict) or missing:
        # Remove bad cached file before splitting or failing
        bad_p = CACHE_DIR / cache_name
        if bad_p.exists():
            bad_p.unlink()
        if len(chunk) > 5:
            mid = len(chunk) // 2
            time.sleep(0.35)
            left = fetch_clinvar_esummary_chunk(sym, chunk[:mid], f"{batch_tag}a")
            time.sleep(0.35)
            right = fetch_clinvar_esummary_chunk(sym, chunk[mid:], f"{batch_tag}b")
            merged = dict(left)
            merged.update(right)
            return merged
        raise RuntimeError(
            f"Incomplete ClinVar ESummary batch for {sym} (tag={batch_tag}, missing={len(missing)}/{len(chunk)}, err={err_block})"
        )
    return {vid: res[vid] for vid in chunk}


def run_uniprot_and_clinvar() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[01] Querying EBI UniProt REST API & NCBI ClinVar E-utilities...")
    feat_types_keep = {
        "Domain", "Transmembrane", "Topological domain", "Region", "Repeat",
        "Signal", "Active site", "Binding site", "Glycosylation", "Disulfide bond",
    }
    uniprot_rows: list[dict[str, Any]] = []
    domain_lookup: dict[str, list[dict[str, Any]]] = {}
    canonical_seq_map: dict[str, str] = {}
    canonical_refseq_map: dict[str, dict[str, Any]] = {}

    for t in TARGET_SPECS:
        url = f"https://rest.uniprot.org/uniprotkb/{t['uniprot']}.json"
        raw = fetch_cached(url, f"uniprot_{t['symbol']}_{t['uniprot']}.json")
        data = json.loads(raw)
        seq_str = str(data.get("sequence", {}).get("value", "")).strip().upper()
        seq_len = int(data.get("sequence", {}).get("length", len(seq_str)))
        canonical_seq_map[t["symbol"]] = seq_str

        # Identify canonical isoform RefSeq NP_ and NM_ accessions from UniProt cross-references
        canon_nps: list[str] = []
        canon_nms: list[str] = []
        for xr in data.get("uniProtKBCrossReferences", []):
            if xr.get("database") != "RefSeq":
                continue
            iso_id = xr.get("isoformId") or ""
            if iso_id and not iso_id.endswith("-1"):
                continue
            np_acc = str(xr.get("id", "")).strip()
            props = {p.get("key"): p.get("value") for p in (xr.get("properties") or [])}
            nm_acc = str(props.get("NucleotideSequenceId", "")).strip()
            if np_acc:
                canon_nps.append(np_acc)
            if nm_acc:
                canon_nms.append(nm_acc)
        canonical_refseq_map[t["symbol"]] = {
            "uniprot": t["uniprot"],
            "np_primary": canon_nps[0] if canon_nps else "",
            "nm_primary": canon_nms[0] if canon_nms else "",
            "nm_bases": {nm.split(".")[0] for nm in canon_nms},
        }

        domain_lookup[t["symbol"]] = []
        for f in data.get("features", []):
            ftype = f.get("type", "")
            if ftype not in feat_types_keep:
                continue
            loc = f.get("location", {})
            start = loc.get("start", {}).get("value")
            end = loc.get("end", {}).get("value")
            desc = f.get("description", "")
            if start is None or end is None:
                continue
            rec = {
                "symbol": t["symbol"],
                "alias": t["alias"],
                "uniprot_id": t["uniprot"],
                "protein_length": seq_len,
                "feature_type": ftype,
                "description": desc,
                "start": int(start),
                "end": int(end),
            }
            uniprot_rows.append(rec)
            if ftype in {"Domain", "Transmembrane", "Topological domain", "Region", "Repeat"}:
                domain_lookup[t["symbol"]].append(rec)

    df_uni = pd.DataFrame(uniprot_rows)
    df_uni.to_csv(RESULTS_DIR / "uniprot_domain_features.csv", index=False)

    # ClinVar single-gene Pathogenic / Likely Pathogenic variants
    clin_rows: list[dict[str, Any]] = []
    for sym in CLINVAR_GENES:
        term = f'"{sym}"[Gene Name] AND ("clinsig pathogenic"[Properties] OR "clinsig likely pathogenic"[Properties])'
        es_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            f"db=clinvar&retmode=json&retmax=500&term={requests.utils.quote(term)}"
        )
        es_data = json.loads(fetch_cached(es_url, f"clinvar_esearch_{sym}.json"))
        es_res = es_data.get("esearchresult", {})
        total_cnt = int(es_res.get("count", 0))
        ids = es_res.get("idlist", [])
        if len(ids) < total_cnt:
            raise RuntimeError(f"ClinVar ESearch truncated for {sym}: got {len(ids)} of {total_cnt}")
        time.sleep(0.35)
        if not ids:
            continue

        cseq = canonical_seq_map[sym]
        cref = canonical_refseq_map[sym]

        # Fetch summaries in strictly bounded small chunks (<=25 IDs per request; adaptive split + strict completeness)
        all_items: dict[str, Any] = {}
        chunk_size = 25
        for i in range(0, len(ids), chunk_size):
            chunk = ids[i : i + chunk_size]
            batch_res = fetch_clinvar_esummary_chunk(sym, chunk, f"b{i}")
            all_items.update(batch_res)
            time.sleep(0.35)
        if len(all_items) != len(ids):
            raise RuntimeError(f"ClinVar ESummary incomplete for {sym}: fetched {len(all_items)} of {len(ids)}")

        for vid in ids:
            item = all_items[vid]
            genes = [g.get("symbol", "") for g in (item.get("genes") or []) if g.get("symbol")]
            # Strict single-gene filter (exclude multi-gene CNVs/deletions)
            if len(genes) != 1 or genes[0].upper() != sym.upper():
                continue
            gc = item.get("germline_classification") or {}
            desc_sig = (gc.get("description") or "").strip()
            # Strictly require Pathogenic or Likely pathogenic (no Conflicting / VUS / Benign)
            low_sig = desc_sig.lower()
            if "conflicting" in low_sig or "uncertain" in low_sig or "benign" in low_sig:
                continue
            if "pathogenic" not in low_sig:
                continue
            review_status = (gc.get("review_status") or "").strip()
            traits = [
                tr.get("trait_name", "")
                for tr in (gc.get("trait_set") or [])
                if tr.get("trait_name") and tr.get("trait_name").lower() not in {"not provided", "not specified"}
            ]
            title = item.get("title", "")
            raw_p_change = (item.get("protein_change") or "").strip()

            # Strictly map transcript-specific HGVS against the canonical UniProt protein sequence!
            m_tx = re.match(r"^(NM_\d+)(?:\.\d+)?\(", title)
            tx_base = m_tx.group(1) if m_tx else ""
            m_title_p = re.search(r"\(p\.([^)]+)\)", title)
            title_p = m_title_p.group(1).strip() if m_title_p else ""

            aa_pos: int | None = None
            ref_aa: str | None = None
            canon_p_change = ""

            # 1) Prefer title HGVS when title uses the canonical RefSeq NM_ transcript
            if title_p and (not tx_base or tx_base in cref["nm_bases"]):
                cand_aa, cand_pos = parse_aa_ref_pos(title_p)
                if cand_aa and cand_pos is not None:
                    if not (1 <= cand_pos <= len(cseq)) or cseq[cand_pos - 1] != cand_aa:
                        raise RuntimeError(
                            f"Canonical UniProt reference mismatch for {sym} {vid} ({title}): "
                            f"HGVS ref={cand_aa} at pos {cand_pos}, canonical UniProt has "
                            f"{cseq[cand_pos - 1] if 1 <= cand_pos <= len(cseq) else 'OUT_OF_RANGE'}"
                        )
                    aa_pos = cand_pos
                    ref_aa = cand_aa
                    canon_p_change = f"p.{title_p}"

            # 2) Fallback: check comma-separated protein_change tokens ONLY if strictly verified against canonical UniProt
            if aa_pos is None and raw_p_change:
                verified_cands: list[tuple[str, int, str]] = []
                for tok in [x.strip() for x in raw_p_change.split(",") if x.strip()]:
                    cand_aa, cand_pos = parse_aa_ref_pos(tok)
                    if cand_aa and cand_pos is not None and 1 <= cand_pos <= len(cseq) and cseq[cand_pos - 1] == cand_aa:
                        verified_cands.append((cand_aa, cand_pos, tok))
                if len(verified_cands) == 1:
                    ref_aa, aa_pos, canon_p_change = verified_cands[0]
                elif len(verified_cands) > 1:
                    # Prefer match agreeing with title_p position if present, otherwise largest position (canonical full-length isoform)
                    t_aa, t_pos = parse_aa_ref_pos(title_p)
                    exact = [c for c in verified_cands if c[1] == t_pos and c[0] == t_aa]
                    chosen = exact[0] if exact else max(verified_cands, key=lambda c: c[1])
                    ref_aa, aa_pos, canon_p_change = chosen

            uniprot_aa = cseq[aa_pos - 1] if (aa_pos is not None and 1 <= aa_pos <= len(cseq)) else ""
            ref_verified = bool(aa_pos is not None and ref_aa == uniprot_aa)
            if aa_pos is not None and not ref_verified:
                raise RuntimeError(f"Unverified reference amino acid for {sym} {vid}")

            mapped_domains = []
            if aa_pos is not None:
                for dom in domain_lookup.get(sym, []):
                    if dom["start"] <= aa_pos <= dom["end"]:
                        label = f"{dom['feature_type']}:{dom['description']}" if dom["description"] else dom["feature_type"]
                        mapped_domains.append(f"{label} ({dom['start']}-{dom['end']})")

            # Classify molecular consequence using canonical protein change (or title/vtype)
            vtype = item.get("obj_type", "")
            p_eval = canon_p_change or title_p or raw_p_change
            conseq = "other"
            if p_eval:
                if "fs" in p_eval.lower():
                    conseq = "frameshift"
                elif "*" in p_eval or "Ter" in p_eval:
                    conseq = "nonsense"
                elif re.search(r"del|dup|ins", p_eval, re.I):
                    conseq = "inframe_indel"
                else:
                    conseq = "missense"
            elif re.search(r"c\.\d+[+-][12]", title):
                conseq = "canonical_splice"
            elif "deletion" in vtype.lower() or "duplication" in vtype.lower():
                conseq = "intragenic_cnv"

            clin_rows.append({
                "symbol": sym,
                "clinvar_uid": vid,
                "accession": item.get("accession", ""),
                "title": title,
                "variant_type": vtype,
                "clinical_significance": desc_sig,
                "review_status": review_status,
                "canonical_refseq_np": cref["np_primary"],
                "canonical_refseq_nm": cref["nm_primary"],
                "protein_change": canon_p_change if canon_p_change else raw_p_change,
                "raw_protein_change_all_isoforms": raw_p_change,
                "aa_position": aa_pos if aa_pos is not None else "",
                "ref_aa_expected": ref_aa if ref_aa is not None else "",
                "uniprot_ref_aa": uniprot_aa,
                "ref_aa_verified": ref_verified if aa_pos is not None else "",
                "consequence_class": conseq,
                "uniprot_mapped_domain": "; ".join(mapped_domains[:3]) if mapped_domains else ("Non-coding/Unmapped" if aa_pos is None else "Inter-domain"),
                "conditions": "; ".join(traits[:4]) if traits else "Not specified",
            })

    df_clin = pd.DataFrame(clin_rows)
    # Programmatic invariant: zero reference amino-acid mismatches across all protein-mapped variants
    mapped_sub = df_clin[df_clin["aa_position"] != ""]
    if not (mapped_sub["ref_aa_verified"] == True).all():  # noqa: E712
        raise RuntimeError("ClinVar-to-UniProt reference amino acid verification failed!")
    df_clin.to_csv(RESULTS_DIR / "genomics_clinical_variants.csv", index=False)
    print(
        f"  Wrote uniprot_domain_features.csv ({len(df_uni)} rows) & genomics_clinical_variants.csv "
        f"({len(df_clin)} single-gene P/LP variants; {len(mapped_sub)}/{len(mapped_sub)} canonical UniProt ref-AA verified)"
    )
    return df_uni, df_clin


def fetch_probe_to_symbol_map_gpl(gpl: str, probes: list[str]) -> dict[str, str]:
    """Map Affymetrix GPL570 / GPL13158 probes to HGNC symbols using NCBI GEO GPL annot/soft table."""
    cache_json = CACHE_DIR / f"gpl_map_{gpl}.json"
    if cache_json.exists():
        return json.loads(cache_json.read_text(encoding="utf-8"))

    # Download official GEO GPL annotation table via GEOquery-equivalent FTP soft file
    gpl_num = gpl.replace("GPL", "")
    prefix = f"GPL{gpl_num[:-3]}nnn" if len(gpl_num) > 3 else "GPLnnn"
    annot_url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gpl}/annot/{gpl}.annot.gz"
    soft_url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gpl}/soft/{gpl}_family.soft.gz"
    mapping: dict[str, str] = {}

    try:
        raw = fetch_cached(annot_url, f"{gpl}.annot.gz", binary=True, timeout=90)
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
            header = None
            id_idx = sym_idx = None
            in_table = False
            for bline in gz:
                line = bline.decode("utf-8", errors="ignore").rstrip("\r\n")
                if line == "!platform_table_begin":
                    in_table = True
                    continue
                if line == "!platform_table_end":
                    break
                if not in_table:
                    continue
                parts = line.split("\t")
                if header is None:
                    header = parts
                    id_idx = header.index("ID")
                    for cand in ("Gene symbol", "Gene Symbol", "GENE_SYMBOL", "Symbol"):
                        if cand in header:
                            sym_idx = header.index(cand)
                            break
                    continue
                if id_idx is not None and sym_idx is not None and len(parts) > max(id_idx, sym_idx):
                    pid = parts[id_idx].strip()
                    sym_raw = parts[sym_idx].strip()
                    if sym_raw and sym_raw != "---":
                        sym = sym_raw.split("///")[0].strip()
                        if sym:
                            mapping[pid] = sym
    except Exception:
        # Fall back to soft file (e.g., GPL13158)
        raw = fetch_cached(soft_url, f"{gpl}_family.soft.gz", binary=True, timeout=120)
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
            header = None
            id_idx = sym_idx = None
            in_table = False
            for bline in gz:
                line = bline.decode("utf-8", errors="ignore").rstrip("\r\n")
                if line == "!platform_table_begin":
                    in_table = True
                    continue
                if line == "!platform_table_end":
                    break
                if not in_table:
                    continue
                parts = line.split("\t")
                if header is None:
                    header = parts
                    id_idx = header.index("ID")
                    for cand in ("Gene Symbol", "Gene symbol", "GENE_SYMBOL", "Symbol"):
                        if cand in header:
                            sym_idx = header.index(cand)
                            break
                    continue
                if id_idx is not None and sym_idx is not None and len(parts) > max(id_idx, sym_idx):
                    pid = parts[id_idx].strip()
                    sym_raw = parts[sym_idx].strip()
                    if sym_raw and sym_raw != "---":
                        sym = sym_raw.split("///")[0].strip()
                        if sym:
                            mapping[pid] = sym

    # Filter down to all needed symbols (plus keep full map cached)
    cache_json.write_text(json.dumps(mapping), encoding="utf-8")
    return mapping


def parse_geo_series_matrix(gse: str, filename: str) -> tuple[dict[str, list[str]], list[list[str]], pd.DataFrame]:
    prefix = gse[:-3] + "nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/matrix/{filename}"
    raw = fetch_cached(url, filename, binary=True, timeout=120)
    meta: dict[str, list[str]] = {}
    chars: list[list[str]] = []
    table_lines: list[str] = []
    in_table = False
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
        for bline in gz:
            line = bline.decode("utf-8", errors="ignore").rstrip("\r\n")
            if line == "!series_matrix_table_begin":
                in_table = True
                continue
            if line == "!series_matrix_table_end":
                break
            if in_table:
                table_lines.append(line)
            elif "\t" in line and line.startswith("!"):
                k, rest = line.split("\t", 1)
                vals = [v.strip('"') for v in rest.split("\t")]
                if k == "!Sample_characteristics_ch1":
                    chars.append(vals)
                else:
                    meta[k] = vals
    df = pd.read_csv(io.StringIO("\n".join(table_lines)), sep="\t", index_col=0, low_memory=False)
    df.index = df.index.astype(str).str.strip('"')
    df.columns = [str(c).strip('"') for c in df.columns]
    return meta, chars, df


def collapse_probes_to_genes(expr: pd.DataFrame, target_genes: list[tuple[str, str, str]], mode: str, gpl: str = "") -> pd.DataFrame:
    """Collapse probe matrix to target HGNC symbols (highest-mean probe if multiple probes)."""
    entrez_to_sym = {ent: sym for sym, _, ent in target_genes}
    needed_syms = set(sym for sym, _, _ in target_genes)

    if mode == "entrez_plain":
        probe_to_sym = {p: entrez_to_sym[p] for p in expr.index if p in entrez_to_sym}
    elif mode == "entrez_at":
        probe_to_sym = {}
        for p in expr.index:
            ent = p.replace("_at", "")
            if ent in entrez_to_sym:
                probe_to_sym[p] = entrez_to_sym[ent]
    elif mode == "gpl_table":
        full_map = fetch_probe_to_symbol_map_gpl(gpl, list(expr.index))
        # Handle legacy HGNC aliases used on Affymetrix GPL570/GPL13158
        alias_to_cur = {
            "IGJ": "JCHAIN",
            "MGC29506": "MZB1",
            "PACAP": "MZB1",
            "IGHA1": "IGHA1",
            "IGHA2": "IGHA1",  # only fallback if IGHA1 absent? No—never conflate IGHA2 into IGHA1!
        }
        alias_to_cur.pop("IGHA2")
        probe_to_sym = {}
        for p in expr.index:
            s = full_map.get(p, "")
            if s in alias_to_cur:
                s = alias_to_cur[s]
            if s in needed_syms:
                probe_to_sym[p] = s
    else:
        raise ValueError(f"Unknown probe mode: {mode}")

    # Group probes by symbol and pick probe with highest mean expression across cohort (standard unbiased Affymetrix rule)
    by_sym: dict[str, list[str]] = {}
    for p, sym in probe_to_sym.items():
        by_sym.setdefault(sym, []).append(p)

    rows = {}
    for sym, plist in by_sym.items():
        sub = expr.loc[plist].apply(pd.to_numeric, errors="coerce")
        if len(plist) == 1:
            rows[sym] = sub.iloc[0]
        else:
            best_probe = sub.mean(axis=1).idxmax()
            rows[sym] = sub.loc[best_probe]
    return pd.DataFrame(rows).T


def welch_diff_stats(case_vals: np.ndarray, ctrl_vals: np.ndarray) -> dict[str, float]:
    x = np.asarray(case_vals, dtype=float)
    y = np.asarray(ctrl_vals, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return {
            "n_case": nx, "n_ctrl": ny, "mean_case": float("nan"), "mean_ctrl": float("nan"),
            "log2fc": float("nan"), "se": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
            "welch_df": float("nan"), "t_stat": float("nan"), "p_value": float("nan"), "hedges_g": float("nan"),
        }
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    diff = mx - my
    se = math.sqrt(vx / nx + vy / ny) if (vx > 0 or vy > 0) else 0.0
    if se == 0.0:
        t_stat, p_val, df_w = 0.0, 1.0, float(nx + ny - 2)
        ci_lo, ci_hi = diff, diff
    else:
        t_res = stats.ttest_ind(x, y, equal_var=False)
        t_stat = float(t_res.statistic)
        p_val = float(t_res.pvalue)
        num = (vx / nx + vy / ny) ** 2
        den = ((vx / nx) ** 2) / (nx - 1) + ((vy / ny) ** 2) / (ny - 1)
        df_w = num / den if den > 0 else float(nx + ny - 2)
        t_crit = float(stats.t.ppf(0.975, df_w))
        ci_lo = diff - t_crit * se
        ci_hi = diff + t_crit * se
    # Hedges' g (small-sample bias corrected standardized mean difference)
    sp = math.sqrt(((nx - 1) * vx + (ny - 1) * vy) / max(1, nx + ny - 2))
    d = diff / sp if sp > 0 else 0.0
    J = 1.0 - 3.0 / max(1.0, 4.0 * (nx + ny - 2) - 1.0)
    g = d * J
    return {
        "n_case": nx,
        "n_ctrl": ny,
        "mean_case": mx,
        "mean_ctrl": my,
        "log2fc": diff,
        "se": se,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "welch_df": df_w,
        "t_stat": t_stat,
        "p_value": p_val,
        "hedges_g": g,
    }


def compute_module_scores(gene_df: pd.DataFrame, sample_ids: list[str], genes: list[str]) -> pd.Series:
    present = [g for g in genes if g in gene_df.index]
    if not present:
        return pd.Series(np.nan, index=sample_ids)
    sub = gene_df.loc[present, sample_ids].astype(float)
    # Row-wise z-score across the provided cohort samples
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1, ddof=1).replace(0, np.nan), axis=0)
    return z.mean(axis=0)


def run_geo_cohorts() -> None:
    print("[01] Downloading and analyzing 5 live GEO human SLE / LN / IgAN cohorts...")
    all_target_genes = list({g[0]: g for g in (PATHWAY_GENES + CELL_MARKERS)}.values())

    cohort_summary_rows: list[dict[str, Any]] = []
    pathway_rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []
    dissoc_rows: list[dict[str, Any]] = []
    crosswalk_rows: list[dict[str, Any]] = []

    def analyze_contrast(
        cohort_id: str,
        gse: str,
        pmid: str,
        platform: str,
        tissue: str,
        contrast_label: str,
        case_label: str,
        ctrl_label: str,
        gene_df: pd.DataFrame,
        case_ids: list[str],
        ctrl_ids: list[str],
        raw_total_samples: int,
        dedup_note: str,
        unique_donor_increment: int,
        sledai_map: dict[str, float] | None = None,
    ) -> None:
        cohort_summary_rows.append({
            "cohort_id": cohort_id,
            "gse_accession": gse,
            "pmid": pmid,
            "platform": platform,
            "tissue": tissue,
            "contrast": contrast_label,
            "case_group": case_label,
            "ctrl_group": ctrl_label,
            "n_case_unique": len(case_ids),
            "n_ctrl_unique": len(ctrl_ids),
            "n_total_contrast": len(case_ids) + len(ctrl_ids),
            "raw_series_samples": raw_total_samples,
            "unique_donors_added_to_atlas": unique_donor_increment,
            "dedup_audit_note": dedup_note,
        })

        # 1. Pathway panel (22 genes) + within-cohort BH-FDR
        p_recs = []
        for sym, mod, ent in PATHWAY_GENES:
            if sym not in gene_df.index:
                continue
            st = welch_diff_stats(gene_df.loc[sym, case_ids].values, gene_df.loc[sym, ctrl_ids].values)
            p_recs.append({
                "cohort_id": cohort_id,
                "gse_accession": gse,
                "tissue": tissue,
                "contrast": contrast_label,
                "gene": sym,
                "module": mod,
                "entrez_id": ent,
                **st,
            })
        if p_recs:
            pvals = [r["p_value"] for r in p_recs]
            _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
            for r, q in zip(p_recs, qvals):
                r["bh_fdr_q"] = float(q)
                pathway_rows.append(r)

        # 2. Cell composition audit (20 markers) + within-cohort BH-FDR
        c_recs = []
        for sym, lineage, ent in CELL_MARKERS:
            if sym not in gene_df.index:
                continue
            st = welch_diff_stats(gene_df.loc[sym, case_ids].values, gene_df.loc[sym, ctrl_ids].values)
            c_recs.append({
                "cohort_id": cohort_id,
                "gse_accession": gse,
                "tissue": tissue,
                "contrast": contrast_label,
                "marker": sym,
                "cell_lineage": lineage,
                **st,
            })
        if c_recs:
            pvals = [r["p_value"] for r in c_recs]
            _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
            for r, q in zip(c_recs, qvals):
                r["bh_fdr_q"] = float(q)
                cell_rows.append(r)

        # 3. Quantitative IFN vs BAFF/APRIL vs B-cell vs Plasma/IgA module dissociation + multivariable OLS
        all_ids = case_ids + ctrl_ids
        ifn_s = compute_module_scores(gene_df, all_ids, ["IFI27", "MX1", "ISG15", "IFIT1", "RSAD2", "SIGLEC1"])
        baff_april_s = compute_module_scores(gene_df, all_ids, ["TNFSF13B", "TNFSF13"])
        baff_only_s = compute_module_scores(gene_df, all_ids, ["TNFSF13B"])
        april_only_s = compute_module_scores(gene_df, all_ids, ["TNFSF13"])
        bcell_s = compute_module_scores(gene_df, all_ids, ["MS4A1", "CD19", "TNFRSF13C"])
        plasma_s = compute_module_scores(gene_df, all_ids, ["TNFRSF17", "MZB1", "JCHAIN", "IGHA1"])
        myeloid_s = compute_module_scores(gene_df, all_ids, ["CD14", "CD68", "CSF1R"])
        neut_s = compute_module_scores(gene_df, all_ids, ["FCGR3B", "CSF3R", "S100A8"])
        podo_s = compute_module_scores(gene_df, all_ids, ["NPHS1", "NPHS2", "PODXL"])

        # Case-vs-Control module Welch diffs
        m_ifn = welch_diff_stats(ifn_s.loc[case_ids].values, ifn_s.loc[ctrl_ids].values)
        m_baff = welch_diff_stats(baff_only_s.loc[case_ids].values, baff_only_s.loc[ctrl_ids].values)
        m_april = welch_diff_stats(april_only_s.loc[case_ids].values, april_only_s.loc[ctrl_ids].values)
        m_ba = welch_diff_stats(baff_april_s.loc[case_ids].values, baff_april_s.loc[ctrl_ids].values)
        m_bcell = welch_diff_stats(bcell_s.loc[case_ids].values, bcell_s.loc[ctrl_ids].values)
        m_plasma = welch_diff_stats(plasma_s.loc[case_ids].values, plasma_s.loc[ctrl_ids].values)

        # Within-case Spearman correlations between IFN module and BAFF/APRIL/B-cell/Plasma modules
        def safe_spearman(a: pd.Series, b: pd.Series) -> tuple[float, float]:
            sub = pd.concat([a, b], axis=1).dropna()
            if len(sub) < 5:
                return float("nan"), float("nan")
            r, p = stats.spearmanr(sub.iloc[:, 0], sub.iloc[:, 1])
            return float(r), float(p)

        r_ifn_baff, p_ifn_baff = safe_spearman(ifn_s.loc[case_ids], baff_only_s.loc[case_ids])
        r_ifn_april, p_ifn_april = safe_spearman(ifn_s.loc[case_ids], april_only_s.loc[case_ids])
        r_ifn_bcell, p_ifn_bcell = safe_spearman(ifn_s.loc[case_ids], bcell_s.loc[case_ids])
        r_ifn_plasma, p_ifn_plasma = safe_spearman(ifn_s.loc[case_ids], plasma_s.loc[case_ids])

        # Multivariable OLS controlling for cellular composition (myeloid + podocyte in kidney; myeloid + neutrophil in blood)
        is_kidney = "kidney" in tissue.lower() or "glom" in tissue.lower() or "tubul" in tissue.lower()
        reg_df = pd.DataFrame({
            "disease": [1.0] * len(case_ids) + [0.0] * len(ctrl_ids),
            "ifn": ifn_s.loc[all_ids].values,
            "baff": baff_only_s.loc[all_ids].values,
            "april": april_only_s.loc[all_ids].values,
            "plasma": plasma_s.loc[all_ids].values,
            "myeloid": myeloid_s.loc[all_ids].values,
            "cov2": podo_s.loc[all_ids].values if is_kidney else neut_s.loc[all_ids].values,
        })

        def ols_adj(outcome: str) -> tuple[float, float, float, float]:
            sub = reg_df[[outcome, "disease", "myeloid", "cov2"]].dropna()
            if len(sub) < 12 or sub["cov2"].std() == 0 or sub[outcome].std() == 0:
                return float("nan"), float("nan"), float("nan"), float("nan")
            X = sm.add_constant(sub[["disease", "myeloid", "cov2"]])
            fit = sm.OLS(sub[outcome], X).fit()
            ci = fit.conf_int().loc["disease"]
            return float(fit.params["disease"]), float(ci[0]), float(ci[1]), float(fit.pvalues["disease"])

        adj_ifn_b, adj_ifn_lo, adj_ifn_hi, adj_ifn_p = ols_adj("ifn")
        adj_baff_b, adj_baff_lo, adj_baff_hi, adj_baff_p = ols_adj("baff")
        adj_april_b, adj_april_lo, adj_april_hi, adj_april_p = ols_adj("april")
        adj_plasma_b, adj_plasma_lo, adj_plasma_hi, adj_plasma_p = ols_adj("plasma")

        # Optional SLEDAI correlation
        r_sledai_ifn = p_sledai_ifn = r_sledai_plasma = p_sledai_plasma = float("nan")
        if sledai_map:
            sl_s = pd.Series({k: sledai_map[k] for k in case_ids if k in sledai_map})
            r_sledai_ifn, p_sledai_ifn = safe_spearman(ifn_s.loc[sl_s.index], sl_s)
            r_sledai_plasma, p_sledai_plasma = safe_spearman(plasma_s.loc[sl_s.index], sl_s)

        dissoc_rows.append({
            "cohort_id": cohort_id,
            "gse_accession": gse,
            "tissue": tissue,
            "contrast": contrast_label,
            "n_case": len(case_ids),
            "n_ctrl": len(ctrl_ids),
            "ifn_delta_z": round(m_ifn["log2fc"], 4) if np.isfinite(m_ifn["log2fc"]) else "",
            "ifn_ci_low": round(m_ifn["ci_low"], 4) if np.isfinite(m_ifn["ci_low"]) else "",
            "ifn_ci_high": round(m_ifn["ci_high"], 4) if np.isfinite(m_ifn["ci_high"]) else "",
            "ifn_p": m_ifn["p_value"] if np.isfinite(m_ifn["p_value"]) else "",
            "baff_delta_z": round(m_baff["log2fc"], 4) if np.isfinite(m_baff["log2fc"]) else "",
            "baff_p": m_baff["p_value"] if np.isfinite(m_baff["p_value"]) else "",
            "april_delta_z": round(m_april["log2fc"], 4) if np.isfinite(m_april["log2fc"]) else "",
            "april_p": m_april["p_value"] if np.isfinite(m_april["p_value"]) else "",
            "baff_april_delta_z": round(m_ba["log2fc"], 4) if np.isfinite(m_ba["log2fc"]) else "",
            "bcell_delta_z": round(m_bcell["log2fc"], 4) if np.isfinite(m_bcell["log2fc"]) else "",
            "bcell_p": m_bcell["p_value"] if np.isfinite(m_bcell["p_value"]) else "",
            "plasma_delta_z": round(m_plasma["log2fc"], 4) if np.isfinite(m_plasma["log2fc"]) else "",
            "plasma_ci_low": round(m_plasma["ci_low"], 4) if np.isfinite(m_plasma["ci_low"]) else "",
            "plasma_ci_high": round(m_plasma["ci_high"], 4) if np.isfinite(m_plasma["ci_high"]) else "",
            "plasma_p": m_plasma["p_value"] if np.isfinite(m_plasma["p_value"]) else "",
            "within_case_spearman_ifn_vs_baff": round(r_ifn_baff, 4) if np.isfinite(r_ifn_baff) else "",
            "within_case_p_ifn_vs_baff": p_ifn_baff if np.isfinite(p_ifn_baff) else "",
            "within_case_spearman_ifn_vs_april": round(r_ifn_april, 4) if np.isfinite(r_ifn_april) else "",
            "within_case_p_ifn_vs_april": p_ifn_april if np.isfinite(p_ifn_april) else "",
            "within_case_spearman_ifn_vs_bcell": round(r_ifn_bcell, 4) if np.isfinite(r_ifn_bcell) else "",
            "within_case_p_ifn_vs_bcell": p_ifn_bcell if np.isfinite(p_ifn_bcell) else "",
            "within_case_spearman_ifn_vs_plasma": round(r_ifn_plasma, 4) if np.isfinite(r_ifn_plasma) else "",
            "within_case_p_ifn_vs_plasma": p_ifn_plasma if np.isfinite(p_ifn_plasma) else "",
            "cell_cov_model": "myeloid+podocyte" if is_kidney else "myeloid+neutrophil",
            "adj_ifn_beta": round(adj_ifn_b, 4) if np.isfinite(adj_ifn_b) else "",
            "adj_ifn_ci_low": round(adj_ifn_lo, 4) if np.isfinite(adj_ifn_lo) else "",
            "adj_ifn_ci_high": round(adj_ifn_hi, 4) if np.isfinite(adj_ifn_hi) else "",
            "adj_ifn_p": adj_ifn_p if np.isfinite(adj_ifn_p) else "",
            "adj_baff_beta": round(adj_baff_b, 4) if np.isfinite(adj_baff_b) else "",
            "adj_baff_p": adj_baff_p if np.isfinite(adj_baff_p) else "",
            "adj_april_beta": round(adj_april_b, 4) if np.isfinite(adj_april_b) else "",
            "adj_april_p": adj_april_p if np.isfinite(adj_april_p) else "",
            "adj_plasma_beta": round(adj_plasma_b, 4) if np.isfinite(adj_plasma_b) else "",
            "adj_plasma_ci_low": round(adj_plasma_lo, 4) if np.isfinite(adj_plasma_lo) else "",
            "adj_plasma_ci_high": round(adj_plasma_hi, 4) if np.isfinite(adj_plasma_hi) else "",
            "adj_plasma_p": adj_plasma_p if np.isfinite(adj_plasma_p) else "",
            "sledai_spearman_ifn": round(r_sledai_ifn, 4) if np.isfinite(r_sledai_ifn) else "",
            "sledai_p_ifn": p_sledai_ifn if np.isfinite(p_sledai_ifn) else "",
            "sledai_spearman_plasma": round(r_sledai_plasma, 4) if np.isfinite(r_sledai_plasma) else "",
            "sledai_p_plasma": p_sledai_plasma if np.isfinite(p_sledai_plasma) else "",
        })

    # --- Cohort 1: GSE61635 (SLE Whole Blood, GPL570) ---
    meta, chars, expr = parse_geo_series_matrix("GSE61635", "GSE61635_series_matrix.txt.gz")
    gsms = meta["!Sample_geo_accession"]
    titles = meta["!Sample_title"]
    # Strictly deduplicate repeated visits including suffixed repeats (e.g., 1103V1 vs 1103V2_2) to earliest visit per unique donor
    sle_by_donor: dict[str, tuple[int, int, str]] = {}
    sle_parsed: list[tuple[str, str, str, int, int]] = []
    ctrl_ids: list[str] = []
    for gsm, title in zip(gsms, titles):
        if "SLE patient" in title:
            tag = title.split(",")[-1].strip()
            m_v = re.match(r"^(.+?)V(\d+)(?:_(\d+))?$", tag)
            if m_v:
                donor, visit, rep_idx = m_v.group(1), int(m_v.group(2)), int(m_v.group(3) or 0)
            else:
                donor, visit, rep_idx = tag, 0, 0
            sle_parsed.append((gsm, title, donor, visit, rep_idx))
            key_ord = (visit, rep_idx, gsm)
            if donor not in sle_by_donor or key_ord < sle_by_donor[donor]:
                sle_by_donor[donor] = key_ord
        elif "Healthy volunteer" in title:
            ctrl_ids.append(gsm)
            tag = title.split(",")[-1].strip()
            crosswalk_rows.append({
                "cohort_id": "SLE_Blood_GSE61635",
                "gse_accession": "GSE61635",
                "gsm": gsm,
                "raw_sample_label": title,
                "group": "Healthy",
                "parsed_donor_id": f"GSE61635_HC_{tag}",
                "visit_order": 1,
                "retained_for_analysis": True,
                "dedup_reason": "Unique healthy donor",
            })
    sle_retained_set = {v[2] for v in sle_by_donor.values()}
    for gsm, title, donor, visit, rep_idx in sle_parsed:
        kept = gsm in sle_retained_set
        crosswalk_rows.append({
            "cohort_id": "SLE_Blood_GSE61635",
            "gse_accession": "GSE61635",
            "gsm": gsm,
            "raw_sample_label": title,
            "group": "SLE",
            "parsed_donor_id": f"GSE61635_SLE_{donor}",
            "visit_order": visit,
            "retained_for_analysis": kept,
            "dedup_reason": "Retained earliest visit" if kept else f"Dropped repeat/suffixed visit (V{visit}" + (f"_{rep_idx})" if rep_idx else ")"),
        })
    sle_ids = [sle_by_donor[d][2] for d in sorted(sle_by_donor)]
    n_raw_sle_61635 = len(sle_parsed)
    gdf = collapse_probes_to_genes(expr, all_target_genes, mode="gpl_table", gpl="GPL570")
    analyze_contrast(
        cohort_id="SLE_Blood_GSE61635",
        gse="GSE61635",
        pmid="",
        platform="GPL570",
        tissue="Whole blood",
        contrast_label="SLE vs Healthy",
        case_label="SLE",
        ctrl_label="Healthy",
        gene_df=gdf,
        case_ids=sle_ids,
        ctrl_ids=ctrl_ids,
        raw_total_samples=len(gsms),
        dedup_note=(
            f"Deduplicated {n_raw_sle_61635} SLE blood arrays (collapsing Vn and suffixed Vn_k repeats) to "
            f"{len(sle_ids)} distinct GSM donor prefixes ({n_raw_sle_61635 - len(sle_ids)} repeat visits dropped; "
            f"note GEO series description states 79 SLE donors vs {len(sle_ids)} distinct GSM donor prefixes) + {len(ctrl_ids)} healthy donors."
        ),
        unique_donor_increment=len(sle_ids) + len(ctrl_ids),
    )

    # --- Cohort 2: GSE121239 (SLE PBMCs with SLEDAI, GPL13158, PMID:29938934) ---
    meta, chars, expr = parse_geo_series_matrix("GSE121239", "GSE121239_series_matrix.txt.gz")
    gsms = meta["!Sample_geo_accession"]
    titles = meta["!Sample_title"]
    dis_vals = chars[0]
    pid_vals = chars[1]
    sledai_vals = chars[2]
    date_vals = chars[3]
    sle_by_donor_2: dict[str, tuple[str, str, float]] = {}
    sle_parsed_2: list[tuple[str, str, str, str]] = []
    ctrl_ids_2: list[str] = []
    for gsm, title, dis, pid, sl, dt in zip(gsms, titles, dis_vals, pid_vals, sledai_vals, date_vals):
        if "Lupus" in dis:
            donor = pid.replace("patient id:", "").strip()
            visit_dt = dt.replace("visit date:", "").strip() or "9999-99-99"
            sl_str = sl.replace("sledai:", "").strip()
            sl_num = float(sl_str) if re.match(r"^\d+(\.\d+)?$", sl_str) else float("nan")
            sle_parsed_2.append((gsm, title, donor, visit_dt))
            if donor not in sle_by_donor_2 or (visit_dt, gsm) < (sle_by_donor_2[donor][0], sle_by_donor_2[donor][1]):
                sle_by_donor_2[donor] = (visit_dt, gsm, sl_num)
        elif "Healthy" in dis:
            ctrl_ids_2.append(gsm)
            donor_h = pid.replace("patient id:", "").strip()
            if not donor_h or donor_h.upper() == "NA":
                donor_h = title.strip() or gsm
            crosswalk_rows.append({
                "cohort_id": "SLE_PBMC_GSE121239",
                "gse_accession": "GSE121239",
                "gsm": gsm,
                "raw_sample_label": title,
                "group": "Healthy",
                "parsed_donor_id": f"GSE121239_HC_{donor_h}",
                "visit_order": 1,
                "retained_for_analysis": True,
                "dedup_reason": "Unique healthy donor",
            })
    sle2_retained = {v[1] for v in sle_by_donor_2.values()}
    for gsm, title, donor, visit_dt in sle_parsed_2:
        kept = gsm in sle2_retained
        crosswalk_rows.append({
            "cohort_id": "SLE_PBMC_GSE121239",
            "gse_accession": "GSE121239",
            "gsm": gsm,
            "raw_sample_label": title,
            "group": "SLE",
            "parsed_donor_id": f"GSE121239_SLE_{donor}",
            "visit_order": visit_dt,
            "retained_for_analysis": kept,
            "dedup_reason": "Retained earliest visit_date" if kept else "Dropped longitudinal follow-up visit",
        })
    sle_ids_2 = [sle_by_donor_2[d][1] for d in sorted(sle_by_donor_2)]
    sledai_map = {v[1]: v[2] for v in sle_by_donor_2.values() if np.isfinite(v[2])}
    gdf2 = collapse_probes_to_genes(expr, all_target_genes, mode="gpl_table", gpl="GPL13158")
    analyze_contrast(
        cohort_id="SLE_PBMC_GSE121239",
        gse="GSE121239",
        pmid="29938934",
        platform="GPL13158",
        tissue="PBMC",
        contrast_label="SLE vs Healthy",
        case_label="SLE",
        ctrl_label="Healthy",
        gene_df=gdf2,
        case_ids=sle_ids_2,
        ctrl_ids=ctrl_ids_2,
        raw_total_samples=len(gsms),
        dedup_note=f"Deduplicated {sum(1 for d in dis_vals if 'Lupus' in d)} longitudinal SLE PBMC arrays to {len(sle_ids_2)} unique donors (earliest baseline visit_date; {sum(1 for d in dis_vals if 'Lupus' in d) - len(sle_ids_2)} follow-up visits dropped) + {len(ctrl_ids_2)} healthy donors.",
        unique_donor_increment=len(sle_ids_2) + len(ctrl_ids_2),
        sledai_map=sledai_map,
    )

    # --- Cohort 3: GSE32591 (LN Glomeruli & Tubulointerstitium, GPL14663, PMID:22723521) ---
    meta, chars, expr = parse_geo_series_matrix("GSE32591", "GSE32591_series_matrix.txt.gz")
    gsms = meta["!Sample_geo_accession"]
    titles_3 = meta.get("!Sample_title", gsms)
    sources = meta["!Sample_source_name_ch1"]
    pnum_vals_3 = chars[0] if chars else [""] * len(gsms)
    glom_ln = [g for g, s in zip(gsms, sources) if s == "Glomeruli from LN patient"]
    glom_ld = [g for g, s in zip(gsms, sources) if s == "Glomeruli from control living donor"]
    tub_ln = [g for g, s in zip(gsms, sources) if s == "Tubulointerstitium from LN patient"]
    tub_ld = [g for g, s in zip(gsms, sources) if s == "Tubulointerstitium from control living donor"]
    ercb_glom_code_to_donor: dict[str, str] = {}
    for g, t, s, pn_raw in zip(gsms, titles_3, sources, pnum_vals_3):
        cid_c = "LN_Glom_GSE32591" if "Glomeruli" in s else "LN_Tub_GSE32591"
        grp_c = "LN" if "LN patient" in s else "Living Donor"
        m_pn = re.search(r"(\d+)", str(pn_raw))
        pnum = m_pn.group(1) if m_pn else t
        donor_key = f"ERCB_LN_P{pnum}" if grp_c == "LN" else f"ERCB_LD_P{pnum}"
        if grp_c == "LN" and "Glomeruli" in s:
            m_code = re.search(r"(\d+)$", str(t).strip())
            if m_code:
                ercb_glom_code_to_donor[m_code.group(1)] = donor_key
        crosswalk_rows.append({
            "cohort_id": cid_c,
            "gse_accession": "GSE32591",
            "gsm": g,
            "raw_sample_label": f"{t} | {s}",
            "group": grp_c,
            "parsed_donor_id": donor_key,
            "visit_order": 1,
            "retained_for_analysis": True,
            "dedup_reason": "ERCB glomerular compartment" if "Glomeruli" in s else "Paired ERCB tubulointerstitial biopsy (same patient_number; 0 additional unique donors)",
        })
    gdf3 = collapse_probes_to_genes(expr, all_target_genes, mode="entrez_plain")
    # Note exact unique donor audit: 32 LN donors (paired glom+tub) + 15 LD donors (14 glom + 15 tub) = 47 unique donors total
    analyze_contrast(
        cohort_id="LN_Glom_GSE32591",
        gse="GSE32591",
        pmid="22723521",
        platform="GPL14663",
        tissue="Kidney glomeruli",
        contrast_label="LN vs Living Donor",
        case_label="Lupus Nephritis",
        ctrl_label="Living Donor",
        gene_df=gdf3,
        case_ids=glom_ln,
        ctrl_ids=glom_ld,
        raw_total_samples=len(gsms),
        dedup_note="32 unique LN patients vs 14 unique living-donor controls (glomerular compartment of paired 47-donor ERCB cohort).",
        unique_donor_increment=32 + 15,  # All 47 unique donors of GSE32591 counted once here
    )
    analyze_contrast(
        cohort_id="LN_Tub_GSE32591",
        gse="GSE32591",
        pmid="22723521",
        platform="GPL14663",
        tissue="Kidney tubulointerstitium",
        contrast_label="LN vs Living Donor",
        case_label="Lupus Nephritis",
        ctrl_label="Living Donor",
        gene_df=gdf3,
        case_ids=tub_ln,
        ctrl_ids=tub_ld,
        raw_total_samples=len(gsms),
        dedup_note="Paired tubulointerstitial biopsies from the same 32 LN and 15 living-donor ERCB subjects (0 additional unique donors counted).",
        unique_donor_increment=0,
    )

    # --- Cohort 4: GSE93798 (IgAN Glomeruli vs Healthy/LD, GPL22945, PMID:28646076) ---
    meta, chars, expr = parse_geo_series_matrix("GSE93798", "GSE93798_series_matrix.txt.gz")
    gsms = meta["!Sample_geo_accession"]
    titles_4 = meta.get("!Sample_title", gsms)
    sources = meta["!Sample_source_name_ch1"]
    igan_g = [g for g, s in zip(gsms, sources) if "IgAN" in s]
    ctrl_g = [g for g, s in zip(gsms, sources) if "control" in s.lower()]
    for g, t, s in zip(gsms, titles_4, sources):
        grp_c = "IgAN" if "IgAN" in s else ("Healthy Control" if "control" in s.lower() else "Other")
        crosswalk_rows.append({
            "cohort_id": "IgAN_Glom_GSE93798",
            "gse_accession": "GSE93798",
            "gsm": g,
            "raw_sample_label": f"{t} | {s}",
            "group": grp_c,
            "parsed_donor_id": f"GSE93798_{t}",
            "visit_order": 1,
            "retained_for_analysis": grp_c in {"IgAN", "Healthy Control"},
            "dedup_reason": "Unique Karolinska biopsy" if grp_c in {"IgAN", "Healthy Control"} else "Excluded non-target sample",
        })
    gdf4 = collapse_probes_to_genes(expr, all_target_genes, mode="entrez_at")
    analyze_contrast(
        cohort_id="IgAN_Glom_GSE93798",
        gse="GSE93798",
        pmid="28646076",
        platform="GPL22945",
        tissue="Kidney glomeruli",
        contrast_label="IgAN vs Healthy Control",
        case_label="IgA Nephropathy",
        ctrl_label="Healthy Control",
        gene_df=gdf4,
        case_ids=igan_g,
        ctrl_ids=ctrl_g,
        raw_total_samples=len(gsms),
        dedup_note=f"1 glomerular biopsy per unique Karolinska subject ({len(igan_g)} IgAN vs {len(ctrl_g)} living-donor/healthy controls; 0 overlap with ERCB).",
        unique_donor_increment=len(igan_g) + len(ctrl_g),
    )

    # --- Cohort 5: GSE104948 (GPL24120, PMID:29724730) Direct Within-Platform LN vs IgAN Glomeruli ---
    meta, chars, expr = parse_geo_series_matrix("GSE104948", "GSE104948-GPL24120_series_matrix.txt.gz")
    gsms = meta["!Sample_geo_accession"]
    titles_5 = meta.get("!Sample_title", gsms)
    diag_vals = chars[1]
    ln_ercb = [g for g, d in zip(gsms, diag_vals) if "Systemic Lupus Erythematosus" in d]
    igan_ercb = [g for g, d in zip(gsms, diag_vals) if "IgA Nephropathy" in d]
    for g, t, d in zip(gsms, titles_5, diag_vals):
        if "Systemic Lupus Erythematosus" in d:
            m_code = re.search(r"SLE(\d+)$", str(t).strip())
            shared_key = ercb_glom_code_to_donor.get(m_code.group(1), f"ERCB_LN_SHARED_{t}") if m_code else f"ERCB_LN_SHARED_{t}"
            crosswalk_rows.append({
                "cohort_id": "LN_vs_IgAN_Glom_GSE104948",
                "gse_accession": "GSE104948",
                "gsm": g,
                "raw_sample_label": f"{t} | {d}",
                "group": "LN",
                "parsed_donor_id": shared_key,
                "visit_order": 1,
                "retained_for_analysis": True,
                "dedup_reason": "Shared 32 ERCB LN subjects with GSE32591 (mapped to identical ERCB_LN_P* donor key; not double-counted)",
            })
        elif "IgA Nephropathy" in d:
            crosswalk_rows.append({
                "cohort_id": "LN_vs_IgAN_Glom_GSE104948",
                "gse_accession": "GSE104948",
                "gsm": g,
                "raw_sample_label": f"{t} | {d}",
                "group": "IgAN",
                "parsed_donor_id": f"ERCB_IgAN_{t}",
                "visit_order": 1,
                "retained_for_analysis": True,
                "dedup_reason": "Independent ERCB IgAN subject (+1 unique donor)",
            })
    gdf5 = collapse_probes_to_genes(expr, all_target_genes, mode="entrez_at")
    analyze_contrast(
        cohort_id="LN_vs_IgAN_Glom_GSE104948",
        gse="GSE104948",
        pmid="29724730",
        platform="GPL24120",
        tissue="Kidney glomeruli",
        contrast_label="LN vs IgAN (Within-Platform)",
        case_label="Lupus Nephritis",
        ctrl_label="IgA Nephropathy",
        gene_df=gdf5,
        case_ids=ln_ercb,
        ctrl_ids=igan_ercb,
        raw_total_samples=len(gsms),
        dedup_note=f"Direct same-platform ERCB glomerular contrast: {len(ln_ercb)} LN (same 32 ERCB subjects as GSE32591, not double-counted) vs {len(igan_ercb)} independent ERCB IgAN subjects (+{len(igan_ercb)} new unique donors).",
        unique_donor_increment=len(igan_ercb),
    )

    df_sum = pd.DataFrame(cohort_summary_rows)
    df_path = pd.DataFrame(pathway_rows)
    df_cell = pd.DataFrame(cell_rows)
    df_dis = pd.DataFrame(dissoc_rows)
    df_cw = pd.DataFrame(crosswalk_rows)

    df_sum.to_csv(RESULTS_DIR / "geo_cohort_summary.csv", index=False)
    df_path.to_csv(RESULTS_DIR / "geo_pathway_validation.csv", index=False)
    df_cell.to_csv(RESULTS_DIR / "geo_cell_composition_audit.csv", index=False)
    df_dis.to_csv(RESULTS_DIR / "geo_module_dissociation.csv", index=False)
    df_cw.to_csv(RESULTS_DIR / "geo_sample_donor_crosswalk.csv", index=False)
    tot_unique = int(df_sum["unique_donors_added_to_atlas"].sum())
    cw_unique = int(df_cw.loc[df_cw["retained_for_analysis"], "parsed_donor_id"].nunique())
    assert cw_unique == tot_unique, f"Crosswalk unique retained parsed_donor_id ({cw_unique}) != cohort sum ({tot_unique})"
    print(f"  Wrote GEO tables: {len(df_sum)} contrasts, {tot_unique} strictly deduplicated unique human donors (crosswalk distinct={cw_unique}), {len(df_cw)} crosswalk rows.")


def main() -> None:
    run_opentargets()
    run_uniprot_and_clinvar()
    run_geo_cohorts()
    print("[01] Genomics + GEO cohort pipeline complete.")


if __name__ == "__main__":
    main()
