#!/usr/bin/env python3
"""Cycle 7 Script 04: Live PubChem/ChEMBL Benchmarking of 12 Oral SLE/LN/IgAN Clinical Small Molecules,
Cross-Modality Biophysical Ladder, and 6 Programmatically IUPAC-Verified Single-Edit Enpatoran MMP Hypotheses.

Strictly labeled as unmeasured in-silico physicochemical benchmarks (no measured potency/IC50 claims).
Every MMP edit is applied directly to the verified Enpatoran RDKit RWMol graph at exact IUPAC locants
and programmatically checked for:
- Lipinski Ro5 compliance (0 violations)
- Veber oral compliance (TPSA <= 140 A^2, RotB <= 10)
- Zero PAINS alerts & zero Brenk structural alerts
- Complete stereochemical assignment (n_unassigned_chiral == 0)
- Core scaffold substructure preservation (SMARTS match).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, FilterCatalog, QED, rdFingerprintGenerator, rdMolDescriptors

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "pubchem"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "B-Cell-IFNAR1-Lupus-IgAN-Atlas/1.0 (academic-research)"}

COMPOUND_SPECS = [
    {"name": "Voclosporin", "cid": 6918486, "target": "PPP3CA/CypA (Calcineurin)", "modality": "Oral bRo5 macrocyclic peptide", "clinical_status": "FDA-approved LN (2021)", "cyp3a4_ddi": "Contraindicated with strong CYP3A4 inhibitors; dose-reduce with moderate"},
    {"name": "Tacrolimus", "cid": 445643, "target": "PPP3CA/FKBP12 (Calcineurin)", "modality": "Oral bRo5 macrolide", "clinical_status": "Standard LN (off-label/Asia)", "cyp3a4_ddi": "Major CYP3A4/P-gp substrate"},
    {"name": "Cyclosporine", "cid": 5284373, "target": "PPP3CA/CypA (Calcineurin)", "modality": "Oral bRo5 macrocyclic peptide", "clinical_status": "Legacy LN/autoimmune", "cyp3a4_ddi": "Major CYP3A4/P-gp substrate & inhibitor"},
    {"name": "Mycophenolate mofetil", "cid": 5281078, "target": "IMPDH1/2 (Prodrug)", "modality": "Oral Ro5 small molecule", "clinical_status": "Standard-of-care LN/SLE", "cyp3a4_ddi": "UGT/enterohepatic (low CYP3A4)"},
    {"name": "Mycophenolic acid", "cid": 446541, "target": "IMPDH1/2 (Active)", "modality": "Oral Ro5 small molecule", "clinical_status": "Active metabolite (LN/SLE)", "cyp3a4_ddi": "UGT glucuronidation (low CYP3A4)"},
    {"name": "Hydroxychloroquine", "cid": 3652, "target": "Endosomal TLR7/9 / Lysosome", "modality": "Oral Ro5 small molecule", "clinical_status": "FDA-approved SLE anchor", "cyp3a4_ddi": "CYP2C8/3A4/2D6 + QT monitor"},
    {"name": "Enpatoran", "cid": 129240620, "target": "TLR7/8 antagonist", "modality": "Oral Ro5 small molecule", "clinical_status": "Phase 2 WILLOW Cohort A CLE/SLE", "cyp3a4_ddi": "Clinical CYP/AO profiling ongoing"},
    {"name": "Afimetoran", "cid": 132271862, "target": "TLR7/8 antagonist", "modality": "Oral Ro5 small molecule", "clinical_status": "Phase 2 SLE/CLE", "cyp3a4_ddi": "Clinical DDI profiling ongoing"},
    {"name": "Iptacopan", "cid": 90467622, "target": "Complement Factor B (CFB)", "modality": "Oral Ro5 small molecule", "clinical_status": "FDA-approved IgAN (2024)", "cyp3a4_ddi": "CYP2C8/OATP1B1 substrate"},
    {"name": "Sparsentan", "cid": 10257882, "target": "Dual ETAR / AT1R antagonist", "modality": "Oral bRo5 small molecule", "clinical_status": "FDA-approved IgAN (2023/2024)", "cyp3a4_ddi": "Avoid strong CYP3A inhibitors (not boxed contraindication)"},
    {"name": "Atrasentan", "cid": 159594, "target": "Selective ETAR antagonist", "modality": "Oral bRo5 small molecule", "clinical_status": "FDA-approved IgAN (2025)", "cyp3a4_ddi": "CYP3A/OATP1B1 substrate"},
    {"name": "Finerenone", "cid": 60150535, "target": "Non-steroidal MRA (NR3C2)", "modality": "Oral Ro5 small molecule", "clinical_status": "FDA-approved CKD; IgAN/LN adjunct", "cyp3a4_ddi": "Major CYP3A4 substrate (strong CYP3A4i contraindicated)"},
]


def fetch_chembl_id(name: str, cid: int, inchi_key: str = "") -> str:
    """Query EBI ChEMBL REST API (cached), matching exact PubChem InChIKey first so anhydrous SMILES pairs with the exact anhydrous ChEMBL ID."""
    cp = CACHE_DIR / f"chembl_{cid}.json"
    if cp.exists():
        data = json.loads(cp.read_text(encoding="utf-8"))
        if data.get("chembl_id") and (not inchi_key or data.get("standard_inchi_key") == inchi_key):
            return str(data["chembl_id"])
    chosen = None
    if inchi_key:
        r_ik = requests.get(
            "https://www.ebi.ac.uk/chembl/api/data/molecule.json",
            params={"molecule_structures__standard_inchi_key": inchi_key, "limit": 5},
            headers=HEADERS,
            timeout=30,
        )
        if r_ik.status_code == 200:
            mols_ik = r_ik.json().get("molecules", [])
            if mols_ik:
                chosen = mols_ik[0]
    if chosen is None:
        r = requests.get(
            "https://www.ebi.ac.uk/chembl/api/data/molecule/search.json",
            params={"q": name, "limit": 10},
            headers=HEADERS,
            timeout=30,
        )
        r.raise_for_status()
        mols = r.json().get("molecules", [])
        for m in mols:
            pn = (m.get("pref_name") or "").strip().upper()
            if pn == name.upper():
                chosen = m
                break
        if chosen is None and mols:
            chosen = mols[0]
    if not chosen or not chosen.get("molecule_chembl_id"):
        raise RuntimeError(f"Failed resolving live ChEMBL ID for {name} (CID {cid})")
    out = {
        "name": name,
        "cid": cid,
        "chembl_id": chosen["molecule_chembl_id"],
        "pref_name": chosen.get("pref_name", ""),
        "standard_inchi_key": (chosen.get("molecule_structures") or {}).get("standard_inchi_key", ""),
    }
    cp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    time.sleep(0.15)
    return str(out["chembl_id"])


def fetch_pubchem_props(cid: int) -> dict[str, Any]:
    cp = CACHE_DIR / f"cid_{cid}.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/Title,IUPACName,SMILES,ConnectivitySMILES,MolecularFormula,MolecularWeight/JSON"
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()["PropertyTable"]["Properties"][0]
    cp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    time.sleep(0.2)
    return data


def build_filter_catalogs() -> tuple[Any, Any]:
    p_params = FilterCatalog.FilterCatalogParams()
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    b_params = FilterCatalog.FilterCatalogParams()
    b_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(p_params), FilterCatalog.FilterCatalog(b_params)


def compute_rdkit_metrics(mol: Chem.Mol, pains_cat: Any, brenk_cat: Any) -> dict[str, Any]:
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(Descriptors.NumHDonors(mol))
    hba = int(Descriptors.NumHAcceptors(mol))
    rotb = int(Descriptors.NumRotatableBonds(mol))
    fsp3 = float(Descriptors.FractionCSP3(mol))
    qed = float(QED.qed(mol))
    ro5_v = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    veber_ok = (tpsa <= 140.0) and (rotb <= 10)
    pains_n = len(pains_cat.GetMatches(mol))
    brenk_matches = [m.GetDescription() for m in brenk_cat.GetMatches(mol)]
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    n_unassigned = sum(1 for _, code in chiral if code == "?")
    return {
        "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rotb": rotb,
        "fsp3": round(fsp3, 3),
        "qed": round(qed, 3),
        "ro5_violations": ro5_v,
        "ro5_pass": ro5_v == 0,
        "veber_pass": veber_ok,
        "pains_alerts": pains_n,
        "brenk_alerts": len(brenk_matches),
        "brenk_notes": "; ".join(brenk_matches) if brenk_matches else "None",
        "n_chiral_centers": len(chiral),
        "n_unassigned_chiral": n_unassigned,
        "chiral_config": "; ".join(f"{idx}:{c}" for idx, c in chiral) if chiral else "Achiral",
    }


def verify_enpatoran_iupac_atoms(mol: Chem.Mol) -> dict[str, int]:
    """Programmatically locate and assert exact IUPAC quinoline & piperidine atom indices on Enpatoran."""
    # Quinoline-8-carbonitrile SMARTS: [n:1]1[cH:2][cH:3][cH:4][c:5]2[c:6](N3CCCCC3)[cH:7][cH:8][c:9](C#N)[c:10]12
    q_smarts = Chem.MolFromSmarts("[n]1[cH][cH][cH][c]2[c](N3CC(N)CC(C(F)(F)F)C3)[cH][cH][c](C#N)[c]12")
    match = mol.GetSubstructMatch(q_smarts)
    if not match:
        raise RuntimeError("Failed to match Enpatoran quinoline-8-carbonitrile + 3-amino-5-CF3-piperidine core!")
    # Pattern atom order:
    # 0=N1, 1=C2, 2=C3, 3=C4, 4=C4a, 5=C5, 6=N1'(pip), 7=C2', 8=C3'(NH2), 9=NH2, 10=C4', 11=C5'(CF3),
    # 12=CF3_C, 13=F1, 14=F2, 15=F3, 16=C6', 17=C6, 18=C7, 19=C8, 20=CN_C, 21=CN_N, 22=C8a
    locants = {
        "N1": match[0],
        "C2": match[1],
        "C3": match[2],
        "C4": match[3],
        "C4a": match[4],
        "C5": match[5],
        "N1_pip": match[6],
        "C3_pip": match[8],
        "C5_pip": match[11],
        "CF3_C": match[12],
        "CF3_F1": match[13],
        "C6": match[17],
        "C7": match[18],
        "C8": match[19],
        "C8a": match[22],
    }
    # Assert exact IUPAC connectivity invariants
    assert mol.GetAtomWithIdx(locants["N1"]).GetSymbol() == "N"
    assert locants["N1"] in [n.GetIdx() for n in mol.GetAtomWithIdx(locants["C2"]).GetNeighbors()]
    assert locants["C5"] in [n.GetIdx() for n in mol.GetAtomWithIdx(locants["C6"]).GetNeighbors()]
    assert locants["C8"] in [n.GetIdx() for n in mol.GetAtomWithIdx(locants["C7"]).GetNeighbors()]
    assert mol.GetAtomWithIdx(locants["C3_pip"]).GetProp("_CIPCode") == "R"
    assert mol.GetAtomWithIdx(locants["C5_pip"]).GetProp("_CIPCode") == "S"
    return locants


def build_single_edit_mmp(parent_mol: Chem.Mol, locants: dict[str, int], edit_type: str) -> Chem.Mol:
    rw = Chem.RWMol(parent_mol)
    if edit_type == "C2_CH3":
        c_idx = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(locants["C2"], c_idx, Chem.BondType.SINGLE)
    elif edit_type == "C2_OCH3":
        o_idx = rw.AddAtom(Chem.Atom(8))
        c_idx = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(locants["C2"], o_idx, Chem.BondType.SINGLE)
        rw.AddBond(o_idx, c_idx, Chem.BondType.SINGLE)
    elif edit_type == "C3_F":
        f_idx = rw.AddAtom(Chem.Atom(9))
        rw.AddBond(locants["C3"], f_idx, Chem.BondType.SINGLE)
    elif edit_type == "C6_F":
        f_idx = rw.AddAtom(Chem.Atom(9))
        rw.AddBond(locants["C6"], f_idx, Chem.BondType.SINGLE)
    elif edit_type == "C7_OCH3":
        o_idx = rw.AddAtom(Chem.Atom(8))
        c_idx = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(locants["C7"], o_idx, Chem.BondType.SINGLE)
        rw.AddBond(o_idx, c_idx, Chem.BondType.SINGLE)
    elif edit_type == "C5pip_CHF2":
        # Remove exactly one fluorine atom from the C5' -CF3 group -> -CHF2 (preserves (3R,5S) CIP!)
        rw.RemoveAtom(locants["CF3_F1"])
    else:
        raise ValueError(edit_type)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    Chem.AssignStereochemistry(out, force=True, cleanIt=True)
    return out


def main() -> None:
    print("[04] Fetching live PubChem SMILES for 12 oral SLE/LN/IgAN clinical compounds & designing 6 IUPAC-verified Enpatoran MMPs...")
    pains_cat, brenk_cat = build_filter_catalogs()
    ref_rows: list[dict[str, Any]] = []
    enp_mol: Chem.Mol | None = None

    for sp in COMPOUND_SPECS:
        props = fetch_pubchem_props(sp["cid"])
        smi = props.get("SMILES") or props.get("IsomericSMILES") or props.get("ConnectivitySMILES")
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise RuntimeError(f"RDKit failed parsing {sp['name']} SMILES: {smi}")
        inchi_key = Chem.MolToInchiKey(mol)
        chembl_id = fetch_chembl_id(sp["name"], sp["cid"], inchi_key=inchi_key)
        metrics = compute_rdkit_metrics(mol, pains_cat, brenk_cat)
        if sp["name"] == "Enpatoran":
            enp_mol = mol
        ref_rows.append({
            "compound": sp["name"],
            "pubchem_cid": sp["cid"],
            "chembl_id": chembl_id,
            "pubchem_iupac": props.get("IUPACName", ""),
            "target": sp["target"],
            "modality_class": sp["modality"],
            "clinical_status": sp["clinical_status"],
            "cyp3a4_ddi_profile": sp["cyp3a4_ddi"],
            **metrics,
        })

    df_ref = pd.DataFrame(ref_rows)
    df_ref.to_csv(RESULTS_DIR / "rdkit_reference_compounds.csv", index=False)

    # =========================================================================
    # Build 6 Programmatically IUPAC-Verified Single-Edit Enpatoran MMPs
    # =========================================================================
    assert enp_mol is not None
    Chem.AssignStereochemistry(enp_mol, force=True, cleanIt=True)
    locants = verify_enpatoran_iupac_atoms(enp_mol)
    mfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_parent = mfp_gen.GetFingerprint(enp_mol)
    parent_m = compute_rdkit_metrics(enp_mol, pains_cat, brenk_cat)

    # Core SMARTS for quinoline-8-carbonitrile + 3-amino-piperidin-1-yl verification
    core_smarts = Chem.MolFromSmarts("n1cccc2c(N3CC(N)CCC3)ccc(C#N)c12")

    mmp_specs = [
        ("ENP-MMP1", "C2_CH3", "Quinoline C2-CH3 (flanking N1)", "Steric shielding of quinoline C2 aldehyde-oxidase soft spot while preserving C8-CN & (3R,5S)-piperidine"),
        ("ENP-MMP2", "C2_OCH3", "Quinoline C2-OCH3 (flanking N1)", "Blocks C2 oxidation and adds +9.2 A^2 TPSA to tune basicity/lipophilicity window"),
        ("ENP-MMP3", "C3_F", "Quinoline C3-F (pyridine ring)", "Inductive modulation of quinoline N1 pKa and oxidative stability with minimal steric penalty"),
        ("ENP-MMP4", "C6_F", "Quinoline C6-F (ortho to C5-piperidine)", "Modulates C5-N1' torsional twist and attenuates benzenoid CYP oxidation"),
        ("ENP-MMP5", "C7_OCH3", "Quinoline C7-OCH3 (ortho to C8-CN)", "Explores C7 polar vector (+9.2 A^2 TPSA) adjacent to C8-carbonitrile hydrogen-bond acceptor"),
        ("ENP-MMP6", "C5pip_CHF2", "Piperidine (5S)-C5' CF3 -> CHF2", "Single-atom F->H edit modestly reducing lipophilicity while preserving exact (3R,5S) stereocenters"),
    ]

    mmp_rows: list[dict[str, Any]] = [
        {
            "analog_id": "Enpatoran (Parent)",
            "iupac_edit_locant": "Reference (CID 129240620)",
            "hypothesis_rationale": "Clinical oral TLR7/8 inhibitor (Phase 2 WILLOW SLE/CLE); unmeasured benchmark reference",
            "tanimoto_to_parent": 1.000,
            "core_smarts_preserved": True,
            "delta_mw": 0.0,
            "delta_clogp": 0.0,
            "delta_tpsa": 0.0,
            "measurement_status": "Clinical reference (in-silico RDKit descriptors)",
            **parent_m,
        }
    ]

    for aid, etype, loc_lbl, rat in mmp_specs:
        mmol = build_single_edit_mmp(enp_mol, locants, etype)
        mm = compute_rdkit_metrics(mmol, pains_cat, brenk_cat)
        tc = float(DataStructs.TanimotoSimilarity(fp_parent, mfp_gen.GetFingerprint(mmol)))
        core_ok = bool(mmol.HasSubstructMatch(core_smarts))
        # Strict programmatic compliance assertions
        assert mm["ro5_pass"], f"{aid} failed Ro5!"
        assert mm["veber_pass"], f"{aid} failed Veber!"
        assert mm["pains_alerts"] == 0, f"{aid} failed PAINS!"
        assert mm["brenk_alerts"] == 0, f"{aid} failed Brenk ({mm['brenk_notes']})!"
        assert mm["n_unassigned_chiral"] == 0, f"{aid} has unassigned chiral center!"
        assert core_ok, f"{aid} broke core SMARTS!"
        assert "R" in mm["chiral_config"] and "S" in mm["chiral_config"], f"{aid} altered (3R,5S) stereochemistry!"

        mmp_rows.append({
            "analog_id": aid,
            "iupac_edit_locant": loc_lbl,
            "hypothesis_rationale": rat,
            "tanimoto_to_parent": round(tc, 3),
            "core_smarts_preserved": core_ok,
            "delta_mw": round(mm["mw"] - parent_m["mw"], 2),
            "delta_clogp": round(mm["clogp"] - parent_m["clogp"], 2),
            "delta_tpsa": round(mm["tpsa"] - parent_m["tpsa"], 2),
            "measurement_status": "Unmeasured in-silico physicochemical hypothesis",
            **mm,
        })

    df_mmp = pd.DataFrame(mmp_rows)
    df_mmp.to_csv(RESULTS_DIR / "rdkit_enpatoran_mmp_hypotheses.csv", index=False)

    # =========================================================================
    # Cross-Modality Biophysical Ladder (pulling exact BSA from Script 03 CSV!)
    # =========================================================================
    sasa_csv = RESULTS_DIR / "pdb_interface_sasa_summary.csv"
    sasa_map = {}
    if sasa_csv.exists():
        sasa_df = pd.read_csv(sasa_csv)
        sasa_map = dict(zip(sasa_df["interface_id"], sasa_df["bsa_with_glycan_a2"]))

    ref_mw = dict(zip(df_ref["compound"], df_ref["mw"]))
    ref_tpsa = dict(zip(df_ref["compound"], df_ref["tpsa"]))
    ladder_rows = [
        {"agent": "Enpatoran", "modality_tier": "Oral Ro5 small molecule", "target": "TLR7/8", "mw_da": ref_mw["Enpatoran"], "tpsa_a2": ref_tpsa["Enpatoran"], "route_dosing": "Oral BID (Phase 2)", "target_interface_bsa_a2": "", "bsa_source_note": "No public PDB co-crystal", "cyp3a4_ddi_risk": "Low/under clinical study", "primary_indication": "SLE / CLE"},
        {"agent": "Hydroxychloroquine", "modality_tier": "Oral Ro5 small molecule", "target": "Endosomal TLR7/9", "mw_da": ref_mw["Hydroxychloroquine"], "tpsa_a2": ref_tpsa["Hydroxychloroquine"], "route_dosing": "Oral QD", "target_interface_bsa_a2": "", "bsa_source_note": "Lysosomotropic/endosomal", "cyp3a4_ddi_risk": "Moderate (CYP2C8/3A4/2D6)", "primary_indication": "SLE"},
        {"agent": "Iptacopan", "modality_tier": "Oral Ro5 small molecule", "target": "Complement Factor B", "mw_da": ref_mw["Iptacopan"], "tpsa_a2": ref_tpsa["Iptacopan"], "route_dosing": "Oral BID", "target_interface_bsa_a2": "", "bsa_source_note": "Catalytic pocket (prior atlas)", "cyp3a4_ddi_risk": "Low (CYP2C8)", "primary_indication": "IgAN"},
        {"agent": "Sparsentan", "modality_tier": "Oral bRo5 small molecule", "target": "ETAR / AT1R", "mw_da": ref_mw["Sparsentan"], "tpsa_a2": ref_tpsa["Sparsentan"], "route_dosing": "Oral QD", "target_interface_bsa_a2": "", "bsa_source_note": "GPCR orthosteric pocket", "cyp3a4_ddi_risk": "High (avoid strong CYP3A inhibitors)", "primary_indication": "IgAN"},
        {"agent": "Tacrolimus", "modality_tier": "Oral bRo5 macrocycle", "target": "Calcineurin / FKBP12", "mw_da": ref_mw["Tacrolimus"], "tpsa_a2": ref_tpsa["Tacrolimus"], "route_dosing": "Oral BID (TDM)", "target_interface_bsa_a2": "", "bsa_source_note": "FKBP12 molecular glue", "cyp3a4_ddi_risk": "High (CYP3A4/P-gp)", "primary_indication": "LN"},
        {"agent": "Voclosporin", "modality_tier": "Oral bRo5 macrocycle", "target": "Calcineurin / CypA", "mw_da": ref_mw["Voclosporin"], "tpsa_a2": ref_tpsa["Voclosporin"], "route_dosing": "Oral BID (eGFR-titrated)", "target_interface_bsa_a2": sasa_map.get("3ODI_CypA_Voclosporin_E", ""), "bsa_source_note": "Direct complex (3ODI copy A/B)", "cyp3a4_ddi_risk": "High (strong CYP3A4i CI; dose-reduce mod.)", "primary_indication": "LN"},
        {"agent": "Atacicept (TRUTAKNA)", "modality_tier": "SC TACI-Fc fusion (~73 kDa)", "target": "BAFF + APRIL", "mw_da": 73400.0, "tpsa_a2": "", "route_dosing": "SC weekly", "target_interface_bsa_a2": sasa_map.get("1XU1_APRIL_TACI", ""), "bsa_source_note": "TACI CRD2-APRIL complex (1XU1)", "cyp3a4_ddi_risk": "None (proteolytic catabolism)", "primary_indication": "IgAN (2026)"},
        {"agent": "Belimumab (BENLYSTA)", "modality_tier": "IV/SC IgG1 mAb (~147 kDa)", "target": "Soluble BAFF", "mw_da": 147000.0, "tpsa_a2": "", "route_dosing": "IV q4w / SC weekly", "target_interface_bsa_a2": sasa_map.get("5Y9J_BAFF_Belimumab", ""), "bsa_source_note": "Direct complex (5Y9J)", "cyp3a4_ddi_risk": "None (proteolytic catabolism)", "primary_indication": "SLE / LN"},
        {"agent": "Anifrolumab (SAPHNELO)", "modality_tier": "IV/SC IgG1 mAb (~148 kDa)", "target": "IFNAR1 SD3", "mw_da": 148000.0, "tpsa_a2": "", "route_dosing": "IV q4w / SC weekly", "target_interface_bsa_a2": sasa_map.get("8Y31_IFNAR1_QX006N", ""), "bsa_source_note": "Proxy IFNAR1 SD3 mAb (8Y31 QX006N)", "cyp3a4_ddi_risk": "None (proteolytic catabolism)", "primary_indication": "SLE"},
        {"agent": "Obinutuzumab (GAZYVA)", "modality_tier": "IV Type II IgG1 mAb (~146 kDa)", "target": "CD20 (2:1 dimer)", "mw_da": 146100.0, "tpsa_a2": "", "route_dosing": "IV induction + q6m", "target_interface_bsa_a2": sasa_map.get("6Y97_CD20_Obinutuzumab", ""), "bsa_source_note": "Direct cryo-EM complex (6Y97)", "cyp3a4_ddi_risk": "None (proteolytic catabolism)", "primary_indication": "LN / CLL / FL"},
        {"agent": "Sibeprenlimab (VOYXACT)", "modality_tier": "SC IgG2 mAb (~146 kDa)", "target": "APRIL", "mw_da": 146000.0, "tpsa_a2": "", "route_dosing": "SC q4w", "target_interface_bsa_a2": sasa_map.get("1XU1_APRIL_TACI", ""), "bsa_source_note": "Proxy APRIL receptor cleft (1XU1)", "cyp3a4_ddi_risk": "None (proteolytic catabolism)", "primary_indication": "IgAN (2025/2026)"},
        {"agent": "Inebilizumab (UPLIZNA)", "modality_tier": "IV afucosylated IgG1 (~149 kDa)", "target": "CD19", "mw_da": 149000.0, "tpsa_a2": "", "route_dosing": "IV q6m", "target_interface_bsa_a2": "", "bsa_source_note": "No public Fab-CD19 PDB", "cyp3a4_ddi_risk": "None (proteolytic catabolism)", "primary_indication": "NMOSD / IgG4-RD / gMG"},
    ]
    df_lad = pd.DataFrame(ladder_rows)
    df_lad.to_csv(RESULTS_DIR / "modality_biophysical_ladder.csv", index=False)
    print(f"[04] Wrote rdkit_reference_compounds.csv ({len(df_ref)}), rdkit_enpatoran_mmp_hypotheses.csv ({len(df_mmp)}), modality_biophysical_ladder.csv ({len(df_lad)}).")


if __name__ == "__main__":
    main()
