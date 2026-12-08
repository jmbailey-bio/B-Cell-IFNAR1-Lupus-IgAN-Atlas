#!/usr/bin/env python3
"""Cycle 7 Script 03: Direct 3D RCSB PDB Structural Forensics Across 13 Experimental Structures
(BAFF/APRIL/BAFFR/TACI/BCMA, IFNAR1, Type II vs Type I CD20, and Cyclophilin A–Voclosporin E/Z Isomers).

Features:
- Live RCSB PDB mmCIF download (zero hardcoded local paths)
- Exact mmCIF _struct_ref_seq + _pdbx_poly_seq_scheme UniProt residue mapping
- Vectorized 960-point Fibonacci Shrake-Rupley SASA (probe = 1.40 A, Bondi radii)
- Explicit covalent mmCIF _struct_conn glycan ablation (BSA without vs with covalent glycans)
- Crystallization pH, resolution, mutation, missing-loop, and interface B-factor audit
- Multi-chain 3D Kabsch/SVD superposition, steric clash (<2.5 A / <3.5 A), Jaccard overlap,
  and Type II (6Y97 Obinutuzumab) vs Type I (6VJA Rituximab) Fab binding tilt angle calculation.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.PDB import MMCIFParser, Superimposer
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "pdb_cif"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "B-Cell-IFNAR1-Lupus-IgAN-Atlas/1.0 (academic-research)"}

PDB_IDS = [
    "8ZUJ", "8ZUK", "5Y9J", "1XU1", "1XU2", "4ZCH",
    "8Y31", "3SE3", "4QXG", "6Y97", "6VJA", "3ODI", "3ODL",
]

BONDI_RADII = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90,
    "ZN": 1.39, "MG": 1.73, "CA": 1.97, "FE": 1.56,
}
GLYCAN_RESNAMES = {"NAG", "BMA", "MAN", "FUC", "GAL", "SIA", "NDG", "GLC", "BGC", "A2G", "NGA"}


def fibonacci_sphere(n_points: int = 960) -> np.ndarray:
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_points)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.column_stack([x, y, z])


UNIT_SPHERE_960 = fibonacci_sphere(960)


def compute_sasa_960(coords: np.ndarray, radii: np.ndarray, probe: float = 1.40) -> np.ndarray:
    """Vectorized 960-point Fibonacci Shrake-Rupley SASA (A^2) per atom."""
    n = len(coords)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    eff_r = radii + probe
    tree = cKDTree(coords)
    max_r = float(np.max(eff_r))
    neighbors = tree.query_ball_point(coords, r=2.0 * max_r)
    area_per_pt = (4.0 * math.pi) / len(UNIT_SPHERE_960)
    sasa = np.zeros(n, dtype=np.float64)

    for i in range(n):
        nbrs = [j for j in neighbors[i] if j != i]
        r_i = eff_r[i]
        if not nbrs:
            sasa[i] = 4.0 * math.pi * r_i * r_i
            continue
        pts = coords[i] + r_i * UNIT_SPHERE_960  # (960, 3)
        nbr_arr = np.asarray(nbrs, dtype=int)
        nbr_c = coords[nbr_arr]
        nbr_r2 = eff_r[nbr_arr] ** 2
        # Quick prefilter: only neighbors within r_i + r_j of atom i
        d_ij = np.linalg.norm(nbr_c - coords[i], axis=1)
        keep = d_ij < (r_i + eff_r[nbr_arr])
        if not np.any(keep):
            sasa[i] = 4.0 * math.pi * r_i * r_i
            continue
        nbr_c = nbr_c[keep]
        nbr_r2 = nbr_r2[keep]
        # Pairwise squared distance from 960 sphere points to k neighbors
        diff = pts[:, None, :] - nbr_c[None, :, :]
        dist2 = np.einsum("ijk,ijk->ij", diff, diff)
        occluded = np.any(dist2 < nbr_r2[None, :], axis=1)
        exposed = int(len(UNIT_SPHERE_960) - np.sum(occluded))
        sasa[i] = exposed * area_per_pt * r_i * r_i
    return sasa


def as_list(d: dict[str, Any], key: str) -> list[str]:
    v = d.get(key)
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def download_cif(pid: str) -> Path:
    p = CACHE_DIR / f"{pid}.cif"
    if not p.exists() or p.stat().st_size < 1000:
        r = requests.get(f"https://files.rcsb.org/download/{pid}.cif", headers=HEADERS, timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def build_uniprot_map(d: dict[str, Any]) -> tuple[dict[tuple[str, int], tuple[str, int]], dict[str, set[str]], list[dict[str, Any]]]:
    """Build exact (auth_asym_id, auth_seq_id) -> (uniprot_acc, uniprot_resnum) and per-segment auth spans
    from mmCIF _struct_ref_seq + _pdbx_poly_seq_scheme.
    """
    s_ent = as_list(d, "_struct_ref.entity_id")
    s_id = as_list(d, "_struct_ref.id")
    s_db = as_list(d, "_struct_ref.db_name")
    s_acc = as_list(d, "_struct_ref.pdbx_db_accession")
    ref_to_unp = {rid: (ent, acc) for rid, ent, db, acc in zip(s_id, s_ent, s_db, s_acc) if db == "UNP"}

    q_ref = as_list(d, "_struct_ref_seq.ref_id")
    q_strand = as_list(d, "_struct_ref_seq.pdbx_strand_id")
    q_sb = as_list(d, "_struct_ref_seq.seq_align_beg")
    q_se = as_list(d, "_struct_ref_seq.seq_align_end")
    q_db = as_list(d, "_struct_ref_seq.db_align_beg")
    q_de = as_list(d, "_struct_ref_seq.db_align_end")
    q_acc = as_list(d, "_struct_ref_seq.pdbx_db_accession")

    # Map (strand, label_seq_id) -> auth_seq_id via _pdbx_poly_seq_scheme
    p_strand = as_list(d, "_pdbx_poly_seq_scheme.pdb_strand_id")
    p_lseq = as_list(d, "_pdbx_poly_seq_scheme.seq_id")
    p_aseq = as_list(d, "_pdbx_poly_seq_scheme.pdb_seq_num")
    label_to_auth: dict[tuple[str, int], int] = {}
    for st, lseq, aseq in zip(p_strand, p_lseq, p_aseq):
        try:
            label_to_auth[(st, int(lseq))] = int(aseq)
        except ValueError:
            continue

    label_to_unp: dict[tuple[str, int], tuple[str, int]] = {}
    chain_unp: dict[str, set[str]] = defaultdict(set)
    ref_segments: list[dict[str, Any]] = []
    for rid, strand, sb, se, db, de, acc in zip(q_ref, q_strand, q_sb, q_se, q_db, q_de, q_acc):
        if rid not in ref_to_unp:
            continue
        _, ref_acc = ref_to_unp[rid]
        use_acc = acc if acc not in {".", "?"} else ref_acc
        try:
            s0, s1, d0, d1 = int(sb), int(se), int(db), int(de)
        except ValueError:
            continue
        chain_unp[strand].add(use_acc)
        if (s1 - s0) == (d1 - d0):
            for k in range(s1 - s0 + 1):
                label_to_unp[(strand, s0 + k)] = (use_acc, d0 + k)
        auth_vals = [label_to_auth[(strand, li)] for li in range(s0, s1 + 1) if (strand, li) in label_to_auth]
        if auth_vals:
            ref_segments.append({
                "strand": strand,
                "uniprot_acc": use_acc,
                "label_beg": s0,
                "label_end": s1,
                "auth_beg": min(auth_vals),
                "auth_end": max(auth_vals),
                "unp_beg": d0,
                "unp_end": d1,
            })

    auth_to_unp: dict[tuple[str, int], tuple[str, int]] = {}
    for (st, li), ai in label_to_auth.items():
        if (st, li) in label_to_unp:
            auth_to_unp[(st, ai)] = label_to_unp[(st, li)]
    return auth_to_unp, chain_unp, ref_segments


def find_covalent_glycan_links(d: dict[str, Any]) -> dict[str, set[tuple[str, int]]]:
    """Traverse mmCIF _struct_conn covalent graph so branched separate-chain glycans attach to their parent protein chain."""
    c_type = as_list(d, "_struct_conn.conn_type_id")
    c1 = as_list(d, "_struct_conn.ptnr1_auth_asym_id")
    r1 = as_list(d, "_struct_conn.ptnr1_auth_comp_id")
    n1 = as_list(d, "_struct_conn.ptnr1_auth_seq_id")
    c2 = as_list(d, "_struct_conn.ptnr2_auth_asym_id")
    r2 = as_list(d, "_struct_conn.ptnr2_auth_comp_id")
    n2 = as_list(d, "_struct_conn.ptnr2_auth_seq_id")

    adj: dict[tuple[str, int, str], set[tuple[str, int, str]]] = defaultdict(set)
    seeds: list[tuple[str, tuple[str, int, str]]] = []
    for ct, a1, comp1, seq1, a2, comp2, seq2 in zip(c_type, c1, r1, n1, c2, r2, n2):
        if ct != "covale":
            continue
        try:
            s1, s2 = int(seq1), int(seq2)
        except ValueError:
            continue
        u = (a1, s1, comp1)
        v = (a2, s2, comp2)
        if comp1 in GLYCAN_RESNAMES or comp2 in GLYCAN_RESNAMES:
            adj[u].add(v)
            adj[v].add(u)
            if comp1 not in GLYCAN_RESNAMES and comp2 in GLYCAN_RESNAMES:
                seeds.append((a1, v))
            elif comp2 not in GLYCAN_RESNAMES and comp1 in GLYCAN_RESNAMES:
                seeds.append((a2, u))

    # BFS from each protein-linked glycan seed across branched sugar trees
    chain_glycans: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for prot_chain, start_node in seeds:
        visited = {start_node}
        queue = [start_node]
        while queue:
            cur = queue.pop(0)
            chain_glycans[prot_chain].add((cur[0], cur[1]))
            for nxt in adj.get(cur, set()):
                if nxt not in visited and nxt[2] in GLYCAN_RESNAMES:
                    visited.add(nxt)
                    queue.append(nxt)
    return chain_glycans


def extract_atoms(
    model: Any,
    chain_ids: list[str],
    include_het_polymer: bool = False,
    res_range: tuple[int, int] | None = None,
    glycan_links: dict[str, set[tuple[str, int]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Extract heavy atoms (coords, radii, metadata) for specified chains, optionally including covalent glycans."""
    coords = []
    radii = []
    meta = []
    seen_res: set[tuple[str, int, str]] = set()

    for cid in chain_ids:
        if cid not in model:
            continue
        ch = model[cid]
        for res in ch:
            hetflag, resseq, _ = res.id
            if res.resname == "HOH":
                continue
            if res_range is not None and not (res_range[0] <= resseq <= res_range[1]):
                continue
            is_std = hetflag == " "
            is_nonstd_poly = include_het_polymer and (res.resname not in GLYCAN_RESNAMES) and (hetflag != "W")
            if not (is_std or is_nonstd_poly):
                continue
            seen_res.add((cid, resseq, res.resname))
            for atom in res:
                el = (atom.element or atom.get_name()[0]).strip().upper()
                if el in {"H", "D"}:
                    continue
                coords.append(atom.get_coord().astype(np.float64))
                radii.append(BONDI_RADII.get(el, 1.70))
                meta.append({
                    "chain": cid,
                    "resseq": int(resseq),
                    "resname": res.resname.strip(),
                    "atom": atom.get_name().strip(),
                    "bfactor": float(atom.get_bfactor()),
                    "is_glycan": False,
                })

    if glycan_links:
        gly_targets: set[tuple[str, int]] = set()
        for cid in chain_ids:
            gly_targets |= glycan_links.get(cid, set())
        for g_ch, g_seq in sorted(gly_targets):
            if g_ch not in model:
                continue
            for res in model[g_ch]:
                if res.id[1] == g_seq and res.resname in GLYCAN_RESNAMES:
                    if res_range is not None and g_ch in chain_ids:
                        pass  # always keep covalently attached glycans for included chain
                    for atom in res:
                        el = (atom.element or atom.get_name()[0]).strip().upper()
                        if el in {"H", "D"}:
                            continue
                        coords.append(atom.get_coord().astype(np.float64))
                        radii.append(BONDI_RADII.get(el, 1.70))
                        meta.append({
                            "chain": g_ch,
                            "resseq": int(g_seq),
                            "resname": res.resname.strip(),
                            "atom": atom.get_name().strip(),
                            "bfactor": float(atom.get_bfactor()),
                            "is_glycan": True,
                        })

    if not coords:
        return np.zeros((0, 3)), np.zeros(0), []
    return np.vstack(coords), np.asarray(radii, dtype=np.float64), meta


def analyze_interface(
    model: Any,
    auth_to_unp: dict[tuple[str, int], tuple[str, int]],
    glycan_links: dict[str, set[tuple[str, int]]],
    group_a_chains: list[str],
    group_b_chains: list[str],
    include_het_a: bool = False,
    include_het_b: bool = False,
    res_range_a: tuple[int, int] | None = None,
    res_range_b: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compute exact 960-pt Shrake-Rupley BSA both WITHOUT and WITH covalent glycans + per-residue delta-SASA."""
    def run_once(use_gly: bool) -> tuple[float, float, float, list[dict[str, Any]]]:
        gl = glycan_links if use_gly else None
        ca, ra, ma = extract_atoms(model, group_a_chains, include_het_a, res_range_a, gl)
        cb, rb, mb = extract_atoms(model, group_b_chains, include_het_b, res_range_b, gl)
        if len(ca) == 0 or len(cb) == 0:
            return 0.0, 0.0, 0.0, []
        sa_iso = compute_sasa_960(ca, ra)
        sb_iso = compute_sasa_960(cb, rb)
        c_all = np.vstack([ca, cb])
        r_all = np.concatenate([ra, rb])
        s_all = compute_sasa_960(c_all, r_all)
        sa_cplx = s_all[: len(ca)]
        sb_cplx = s_all[len(ca) :]
        da = sa_iso - sa_cplx
        db = sb_iso - sb_cplx
        bsa_a = float(np.sum(da))
        bsa_b = float(np.sum(db))
        bsa_mean = 0.5 * (bsa_a + bsa_b)

        # Aggregate per-residue delta-SASA
        res_acc: dict[tuple[str, str, int, str, bool], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
        for side, mlist, dvec in (("A", ma, da), ("B", mb, db)):
            for m, dv in zip(mlist, dvec):
                key = (side, m["chain"], m["resseq"], m["resname"], m["is_glycan"])
                res_acc[key][0] += float(dv)
                res_acc[key][1] += m["bfactor"]
                res_acc[key][3] += 1
        res_list = []
        for (side, ch, rseq, rname, is_gly), (ds, bsum, _, nat) in res_acc.items():
            if ds >= 1.0:
                unp_acc, unp_num = auth_to_unp.get((ch, rseq), ("", -1))
                res_list.append({
                    "side": side,
                    "chain": ch,
                    "auth_resseq": rseq,
                    "resname": rname,
                    "uniprot_acc": unp_acc,
                    "uniprot_resnum": unp_num if unp_num >= 0 else "",
                    "is_glycan": is_gly,
                    "delta_sasa_a2": round(ds, 2),
                    "mean_bfactor": round(bsum / max(1, nat), 1),
                })
        res_list.sort(key=lambda x: (-x["delta_sasa_a2"], x["side"], x["auth_resseq"]))
        return bsa_mean, bsa_a, bsa_b, res_list

    bsa_nogly, bsa_a_ng, bsa_b_ng, res_ng = run_once(False)
    # Check if any covalent glycans exist on either side
    has_gly = any(glycan_links.get(c) for c in (group_a_chains + group_b_chains))
    if has_gly:
        bsa_gly, bsa_a_g, bsa_b_g, res_g = run_once(True)
    else:
        bsa_gly, bsa_a_g, bsa_b_g, res_g = bsa_nogly, bsa_a_ng, bsa_b_ng, res_ng

    iface_bf = [r["mean_bfactor"] for r in res_g if not r["is_glycan"]]
    return {
        "bsa_no_glycan_a2": round(bsa_nogly, 2),
        "bsa_with_glycan_a2": round(bsa_gly, 2),
        "delta_bsa_glycan_a2": round(bsa_gly - bsa_nogly, 2),
        "bsa_side_a_a2": round(bsa_a_g, 2),
        "bsa_side_b_a2": round(bsa_b_g, 2),
        "n_iface_res_a": sum(1 for r in res_g if r["side"] == "A" and not r["is_glycan"]),
        "n_iface_res_b": sum(1 for r in res_g if r["side"] == "B" and not r["is_glycan"]),
        "n_iface_glycans": sum(1 for r in res_g if r["is_glycan"]),
        "mean_iface_bfactor": round(float(np.mean(iface_bf)), 1) if iface_bf else "",
        "residues": res_g,
    }


def get_ca_by_uniprot(
    model: Any,
    chain_id: str,
    auth_to_unp: dict[tuple[str, int], tuple[str, int]],
    target_unp: str,
    res_range: tuple[int, int] | None = None,
) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for res in model[chain_id]:
        if res.id[0] != " " or "CA" not in res:
            continue
        rseq = res.id[1]
        if res_range and not (res_range[0] <= rseq <= res_range[1]):
            continue
        unp = auth_to_unp.get((chain_id, rseq))
        if unp and unp[0] == target_unp:
            out[unp[1]] = res["CA"].get_coord().astype(np.float64)
    return out


def kabsch_align(mobile_pts: np.ndarray, ref_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact SVD Kabsch rotation R and translation t mapping mobile_pts -> ref_pts, returning (R, t, rmsd)."""
    cm = mobile_pts.mean(axis=0)
    cr = ref_pts.mean(axis=0)
    M = mobile_pts - cm
    R0 = ref_pts - cr
    H = M.T @ R0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    rot = Vt.T @ D @ U.T
    trans = cr - cm @ rot.T
    aligned = mobile_pts @ rot.T + trans
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - ref_pts) ** 2, axis=1))))
    return rot, trans, rmsd


def count_clashes(coords_a: np.ndarray, coords_b: np.ndarray) -> tuple[int, int, float]:
    if len(coords_a) == 0 or len(coords_b) == 0:
        return 0, 0, float("nan")
    tree = cKDTree(coords_b)
    dists, _ = tree.query(coords_a, k=1)
    return int(np.sum(dists < 2.5)), int(np.sum(dists < 3.5)), round(float(np.min(dists)), 2)


def main() -> None:
    print("[03] Downloading & auditing 13 RCSB PDB experimental structures (960-pt SASA + glycan ablation + superpositions)...")
    parser = MMCIFParser(QUIET=True)
    structs: dict[str, Any] = {}
    dicts: dict[str, dict[str, Any]] = {}
    unp_maps: dict[str, dict[tuple[str, int], tuple[str, int]]] = {}
    gly_maps: dict[str, dict[str, set[tuple[str, int]]]] = {}
    seg_maps: dict[str, list[dict[str, Any]]] = {}

    struct_rows: list[dict[str, Any]] = []

    family_notes = {
        "8ZUJ": ("BAFF/APRIL", "Pentagonal 15:15 BAFF-BAFFR ectodomain signaling cluster (5 BAFF trimers x 3 BAFFR)"),
        "8ZUK": ("BAFF/APRIL", "TRAF3-bound flat hexagonal BAFF-BAFFR-TRAF3 signaling cluster (intracellular BAFFR tail 160-176 bound to TRAF3 trimers)"),
        "5Y9J": ("BAFF/APRIL", "Clinical anti-BAFF belimumab Fab bound to soluble human BAFF monomer (asymmetric unit; biological trimer by symmetry)"),
        "1XU1": ("BAFF/APRIL", "Murine APRIL homotrimer (Q9D777) bound to human TACI CRD2 (O14836; Atacicept/Povetacicept receptor)"),
        "1XU2": ("BAFF/APRIL", "Murine APRIL homotrimer (Q9D777) bound to human BCMA CRD (Q02223)"),
        "4ZCH": ("BAFF/APRIL", "Single-chain human APRIL-BAFF-BAFF heterotrimer (1 APRIL + 2 BAFF subunits; auth spans derived from mmCIF sequence scheme)"),
        "8Y31": ("IFNAR1", "Anti-IFNAR1 clinical mAb QX006N Fab bound to human IFNAR1 SD3 (228-329; SD1/SD2 disordered)"),
        "3SE3": ("IFNAR1", "Human IFNalpha2b (high-affinity H58Y/E59N/Q62S)-IFNAR1-IFNAR2 ternary complex with covalent IFNAR1 NAG 410"),
        "4QXG": ("IFNAR1", "Apo anti-IFNAR1 Fab (H/L only; no IFNAR1 chain present — audited strictly as apo control)"),
        "6Y97": ("CD20", "Type II anti-CD20 obinutuzumab Fab bound to full-length human CD20 homodimer (2:1 CD20:Fab stoichiometry)"),
        "6VJA": ("CD20", "Type I anti-CD20 rituximab Fab bound to full-length human CD20 homodimer (2:2 CD20:Fab stoichiometry)"),
        "3ODI": ("Calcineurin/CypA", "Human Cyclophilin A bound to Voclosporin trans-isomer E-ISA247 (10 ASU copies)"),
        "3ODL": ("Calcineurin/CypA", "Human Cyclophilin A bound to Voclosporin cis-isomer Z-ISA247 (10 ASU copies)"),
    }

    for pid in PDB_IDS:
        cif_p = download_cif(pid)
        d = MMCIF2Dict(str(cif_p))
        st = parser.get_structure(pid, str(cif_p))[0]
        auth_to_unp, chain_unp, ref_segs = build_uniprot_map(d)
        gly_links = find_covalent_glycan_links(d)
        structs[pid] = st
        dicts[pid] = d
        unp_maps[pid] = auth_to_unp
        gly_maps[pid] = gly_links
        seg_maps[pid] = ref_segs

        method = (as_list(d, "_exptl.method") or [""])[0]
        xr = [x for x in as_list(d, "_refine.ls_d_res_high") if x not in {".", "?"}]
        em = [x for x in as_list(d, "_em_3d_reconstruction.resolution") if x not in {".", "?"}]
        res_a = round(float(xr[0]), 2) if xr else (round(float(em[0]), 2) if em else "")
        ph_vals = [x for x in as_list(d, "_exptl_crystal_grow.pH") if x not in {".", "?"}]
        if ph_vals:
            ph = ph_vals[0]
        elif "MICROSCOPY" in method.upper():
            ph = "N/A (cryo-EM)"
        else:
            ph = "Unreported (X-ray)"
        rel = (as_list(d, "_pdbx_database_status.recvd_initial_deposition_date") or [""])[0]
        # Prefer actual initial release date if present in revision history
        rev_dts = as_list(d, "_pdbx_audit_revision_history.revision_date")
        rel_dt = rev_dts[0] if rev_dts else rel
        pmid = (as_list(d, "_citation.pdbx_database_id_PubMed") or [""])[0]
        if pmid in {".", "?"}:
            pmid = ""
        muts = [m for m in as_list(d, "_entity.pdbx_mutation") if m not in {".", "?", ""}]
        # Count internal missing residue gaps across standard protein chains
        missing_gaps = 0
        for ch in st:
            seqnums = sorted(r.id[1] for r in ch if r.id[0] == " ")
            for a, b in zip(seqnums, seqnums[1:]):
                if b - a > 1:
                    missing_gaps += (b - a - 1)
        tot_gly = sum(len(v) for v in gly_links.values())
        fam, note = family_notes[pid]
        all_unps = sorted({acc for accs in chain_unp.values() for acc in accs})
        struct_rows.append({
            "pdb_id": pid,
            "family": fam,
            "method": method,
            "resolution_a": res_a,
            "release_date": rel_dt,
            "pmid": pmid,
            "crystallization_ph": ph,
            "engineered_mutations": "; ".join(muts) if muts else "None reported",
            "n_chains": len(list(st.get_chains())),
            "uniprot_accessions": "; ".join(all_unps),
            "covalent_glycan_residues": tot_gly,
            "internal_missing_residues": missing_gaps,
            "assembly_and_construct_note": note,
        })

    # Derive exact 4ZCH chain A auth_seq_id spans directly from mmCIF _struct_ref_seq + _pdbx_poly_seq_scheme!
    segs_4zch_a = [s for s in seg_maps["4ZCH"] if s["strand"] == "A"]
    april_segs = [s for s in segs_4zch_a if s["uniprot_acc"] == "O75888"]
    baff_segs = sorted([s for s in segs_4zch_a if s["uniprot_acc"] == "Q9Y275"], key=lambda x: x["auth_beg"])
    if len(april_segs) != 1 or len(baff_segs) != 2:
        raise RuntimeError(f"Unexpected 4ZCH mmCIF sequence scheme segments: APRIL={april_segs}, BAFF={baff_segs}")
    rng_4zch_april = (april_segs[0]["auth_beg"], april_segs[0]["auth_end"])
    rng_4zch_baff1 = (baff_segs[0]["auth_beg"], baff_segs[0]["auth_end"])
    rng_4zch_baff2 = (baff_segs[1]["auth_beg"], baff_segs[1]["auth_end"])
    rng_4zch_baff12 = (rng_4zch_baff1[0], rng_4zch_baff2[1])
    print(f"  4ZCH mmCIF auth spans: APRIL={rng_4zch_april}, BAFF1={rng_4zch_baff1}, BAFF2={rng_4zch_baff2}")

    # =========================================================================
    # Compute 960-point Shrake-Rupley SASA Interfaces (with vs without glycans)
    # =========================================================================
    iface_specs = [
        # BAFF / APRIL family
        ("8ZUJ_BAFF_BAFFR", "8ZUJ", "BAFF/APRIL", "BAFF trimer (D,E,F) vs BAFFR (A)", ["D", "E", "F"], ["A"], False, False, None, None),
        ("8ZUJ_BAFF_Pentagon_Flap", "8ZUJ", "BAFF/APRIL", "BAFF trimer 1 (D,E,F) vs adjacent BAFF trimer 2 (J,K,L) flap", ["D", "E", "F"], ["J", "K", "L"], False, False, None, None),
        ("8ZUK_TRAF3_BAFFR", "8ZUK", "BAFF/APRIL", "TRAF3 trimer (A,B,C) vs BAFFR cytoplasmic tail (D)", ["A", "B", "C"], ["D"], False, False, None, None),
        ("5Y9J_BAFF_Belimumab", "5Y9J", "BAFF/APRIL", "Human BAFF (A) vs Belimumab Fab (H,L)", ["A"], ["H", "L"], False, False, None, None),
        ("1XU1_APRIL_TACI", "1XU1", "BAFF/APRIL", "APRIL trimer (A,B,D) vs human TACI CRD2 (R)", ["A", "B", "D"], ["R"], False, False, None, None),
        ("1XU2_APRIL_BCMA", "1XU2", "BAFF/APRIL", "APRIL trimer (A,B,D) vs human BCMA CRD (R)", ["A", "B", "D"], ["R"], False, False, None, None),
        ("4ZCH_APRIL_vs_BAFF12", "4ZCH", "BAFF/APRIL", f"Heterotrimer APRIL (A:{rng_4zch_april[0]}-{rng_4zch_april[1]}) vs BAFF1+BAFF2 (A:{rng_4zch_baff12[0]}-{rng_4zch_baff12[1]})", ["A"], ["A"], False, False, rng_4zch_april, rng_4zch_baff12),
        # IFNAR1 family
        ("8Y31_IFNAR1_QX006N", "8Y31", "IFNAR1", "Human IFNAR1 SD3 (E) vs anti-IFNAR1 QX006N Fab (A,B)", ["E"], ["A", "B"], False, False, None, None),
        ("3SE3_IFNAR1_IFNa2b", "3SE3", "IFNAR1", "Human IFNAR1 (A) vs IFNalpha2b (B)", ["A"], ["B"], False, False, None, None),
        ("3SE3_IFNAR2_IFNa2b", "3SE3", "IFNAR1", "Human IFNAR2 (C) vs IFNalpha2b (B)", ["C"], ["B"], False, False, None, None),
        # CD20 family (Type II vs Type I)
        ("6Y97_CD20_Obinutuzumab", "6Y97", "CD20", "CD20 homodimer (A,B) vs Type II Obinutuzumab Fab (H,L)", ["A", "B"], ["H", "L"], False, False, None, None),
        ("6VJA_CD20_Rituximab_Fab1", "6VJA", "CD20", "CD20 homodimer (C,D) vs Type I Rituximab Fab-1 (H,L)", ["C", "D"], ["H", "L"], False, False, None, None),
        ("6VJA_CD20_Rituximab_Fab2", "6VJA", "CD20", "CD20 homodimer (C,D) vs Type I Rituximab Fab-2 (I,M)", ["C", "D"], ["I", "M"], False, False, None, None),
        # Voclosporin E vs Z isomers on Cyclophilin A (include non-standard cyclic peptide HETATMs!)
        ("3ODI_CypA_Voclosporin_E", "3ODI", "Calcineurin/CypA", "Cyclophilin A (A) vs Voclosporin E-ISA247 (B)", ["A"], ["B"], False, True, None, None),
        ("3ODL_CypA_Voclosporin_Z", "3ODL", "Calcineurin/CypA", "Cyclophilin A (A) vs Voclosporin Z-ISA247 (B)", ["A"], ["B"], False, True, None, None),
    ]

    iface_rows: list[dict[str, Any]] = []
    epitope_rows: list[dict[str, Any]] = []
    iface_res_cache: dict[str, list[dict[str, Any]]] = {}

    for iid, pid, fam, label, ga, gb, ha, hb, ra, rb in iface_specs:
        res = analyze_interface(structs[pid], unp_maps[pid], gly_maps[pid], ga, gb, ha, hb, ra, rb)
        iface_res_cache[iid] = res["residues"]
        # For 3ODI and 3ODL, also verify across ALL 10 ASU copies (mean +/- SD)
        asu_note = ""
        if pid in {"3ODI", "3ODL"}:
            pairs = [("A", "B"), ("C", "D"), ("E", "F"), ("G", "H"), ("I", "J"), ("K", "L"), ("M", "N"), ("O", "P"), ("Q", "R"), ("S", "T")]
            copy_bsas = [
                analyze_interface(structs[pid], unp_maps[pid], gly_maps[pid], [p1], [p2], False, True)["bsa_no_glycan_a2"]
                for p1, p2 in pairs
            ]
            asu_note = f"10-copy ASU mean={np.mean(copy_bsas):.1f} +/- {np.std(copy_bsas, ddof=1):.1f} A^2"
        iface_rows.append({
            "interface_id": iid,
            "pdb_id": pid,
            "family": fam,
            "description": label,
            "group_a": ",".join(ga) + (f":{ra[0]}-{ra[1]}" if ra else ""),
            "group_b": ",".join(gb) + (f":{rb[0]}-{rb[1]}" if rb else ""),
            "bsa_no_glycan_a2": res["bsa_no_glycan_a2"],
            "bsa_with_glycan_a2": res["bsa_with_glycan_a2"],
            "delta_bsa_glycan_a2": res["delta_bsa_glycan_a2"],
            "bsa_side_a_a2": res["bsa_side_a_a2"],
            "bsa_side_b_a2": res["bsa_side_b_a2"],
            "n_iface_res_a": res["n_iface_res_a"],
            "n_iface_res_b": res["n_iface_res_b"],
            "n_iface_glycans": res["n_iface_glycans"],
            "mean_iface_bfactor": res["mean_iface_bfactor"],
            "note": asu_note,
        })
        for rr in res["residues"]:
            epitope_rows.append({"interface_id": iid, "pdb_id": pid, "family": fam, **rr})

    # Explicitly document 4QXG as apo Fab control in interface table? Keep 4QXG in pdb_structure_summary.csv (0 receptor interface)

    # =========================================================================
    # 3D Structural Superpositions, Steric Clashes, Jaccard Overlap & Fab Tilt Angles
    # =========================================================================
    sup_rows: list[dict[str, Any]] = []

    # 1. Superpose 5Y9J (Belimumab Fab-BAFF) onto 8ZUJ (BAFF-BAFFR pentagonal cluster)
    # Match UniProt Q9Y275 on 5Y9J chain A -> 8ZUJ chain D (and also test clash vs BAFFR chain A & adjacent BAFF trimer J,K,L)
    ca_5y9j = get_ca_by_uniprot(structs["5Y9J"], "A", unp_maps["5Y9J"], "Q9Y275")
    # Identify which BAFF chain in trimer (D,E,F) directly contacts BAFFR chain A most strongly
    baffr_a_coords, _, _ = extract_atoms(structs["8ZUJ"], ["A"])
    best_baff_ch = max(["D", "E", "F"], key=lambda ch: sum(1 for r in iface_res_cache["8ZUJ_BAFF_BAFFR"] if r["side"] == "A" and r["chain"] == ch))
    ca_8zuj = get_ca_by_uniprot(structs["8ZUJ"], best_baff_ch, unp_maps["8ZUJ"], "Q9Y275")
    common = sorted(set(ca_5y9j) & set(ca_8zuj))
    rot, tr, rmsd = kabsch_align(np.vstack([ca_5y9j[k] for k in common]), np.vstack([ca_8zuj[k] for k in common]))
    fab_5y9j_c, _, _ = extract_atoms(structs["5Y9J"], ["H", "L"])
    fab_5y9j_on_8zuj = fab_5y9j_c @ rot.T + tr
    c25_baffr, c35_baffr, md_baffr = count_clashes(fab_5y9j_on_8zuj, baffr_a_coords)
    # Also check steric clash of Belimumab Fab with the adjacent BAFF subunits in the same trimer & neighboring pentagon trimer!
    other_trimer_ch = [c for c in ["D", "E", "F"] if c != best_baff_ch]
    adj_trimer_c, _, _ = extract_atoms(structs["8ZUJ"], other_trimer_ch)
    c25_self, c35_self, md_self = count_clashes(fab_5y9j_on_8zuj, adj_trimer_c)
    # Also check ALL 15 BAFFR chains in the pentagon
    all_baffr_c, _, _ = extract_atoms(structs["8ZUJ"], ["A", "B", "C", "G", "H", "I", "M", "N", "O", "S", "T", "U", "Y", "Z", "a"])
    c25_all_r, c35_all_r, md_all_r = count_clashes(fab_5y9j_on_8zuj, all_baffr_c)
    # Jaccard epitope overlap on BAFF (Q9Y275) between Belimumab (5Y9J) and BAFFR (8ZUJ, on primary contact chain)
    ep_beli = {r["uniprot_resnum"] for r in iface_res_cache["5Y9J_BAFF_Belimumab"] if r["side"] == "A" and r["uniprot_resnum"] != ""}
    ep_baffr = {r["uniprot_resnum"] for r in iface_res_cache["8ZUJ_BAFF_BAFFR"] if r["side"] == "A" and r["chain"] == best_baff_ch and r["uniprot_resnum"] != ""}
    jac_beli_baffr = len(ep_beli & ep_baffr) / max(1, len(ep_beli | ep_baffr))
    sup_rows.append({
        "superposition_id": "5Y9J_Belimumab_onto_8ZUJ_BAFF_BAFFR",
        "family": "BAFF/APRIL",
        "mobile_pdb": "5Y9J",
        "reference_pdb": "8ZUJ",
        "aligned_target": f"BAFF Q9Y275 (5Y9J:A -> 8ZUJ:{best_baff_ch})",
        "n_aligned_ca": len(common),
        "ca_rmsd_a": round(rmsd, 2),
        "clash_target": "All BAFFR chains in pentagonal cluster",
        "clashes_lt_2p5a": c25_all_r,
        "clashes_lt_3p5a": c35_all_r,
        "min_heavy_dist_a": md_all_r,
        "jaccard_epitope_overlap": round(jac_beli_baffr, 3),
        "shared_epitope_residues": len(ep_beli & ep_baffr),
        "union_epitope_residues": len(ep_beli | ep_baffr),
        "geometric_metric_note": f"Primary BAFFR(A) clashes<2.5A={c25_baffr} (min={md_baffr}A); intra-trimer BAFF clashes<2.5A={c25_self} (min={md_self}A)",
    })

    # Also test Belimumab Fab on ALL 3 trimer subunits (D, E, F) vs adjacent pentagon BAFF trimers (J-d)
    # Flap-engaged subunits (E, F) directly contact neighboring trimers in the 5-trimer pentagonal signaling cluster!
    other_pent_baff_c, _, _ = extract_atoms(structs["8ZUJ"], ["J", "K", "L", "P", "Q", "R", "V", "W", "X", "b", "c", "d"])
    flap_results = []
    for fch in ["D", "E", "F"]:
        ca_f = get_ca_by_uniprot(structs["8ZUJ"], fch, unp_maps["8ZUJ"], "Q9Y275")
        cf_comm = sorted(set(ca_5y9j) & set(ca_f))
        rf, tf, rmsd_f = kabsch_align(np.vstack([ca_5y9j[k] for k in cf_comm]), np.vstack([ca_f[k] for k in cf_comm]))
        fab_f = fab_5y9j_c @ rf.T + tf
        c25_p, c35_p, md_p = count_clashes(fab_f, other_pent_baff_c)
        c25_r_f, _, _ = count_clashes(fab_f, all_baffr_c)
        flap_results.append((c25_p, c35_p, md_p, fch, rmsd_f, len(cf_comm), c25_r_f))
    best_flap = max(flap_results, key=lambda x: x[0])
    flap_summary = "; ".join(f"{x[3]}:pent<2.5A={x[0]}(min={x[2]}A)/BAFFR<2.5A={x[6]}" for x in flap_results)
    ep_flap_f = {
        r["uniprot_resnum"]
        for r in iface_res_cache["8ZUJ_BAFF_Pentagon_Flap"]
        if r["side"] == "A" and r["chain"] == best_flap[3] and r["uniprot_resnum"] != ""
    }
    jac_beli_flap = len(ep_beli & ep_flap_f) / max(1, len(ep_beli | ep_flap_f))
    sup_rows.append({
        "superposition_id": "5Y9J_Belimumab_vs_8ZUJ_Neighbor_Trimer",
        "family": "BAFF/APRIL",
        "mobile_pdb": "5Y9J",
        "reference_pdb": "8ZUJ",
        "aligned_target": f"BAFF Q9Y275 flap-engaged subunit (5Y9J:A -> 8ZUJ:{best_flap[3]})",
        "n_aligned_ca": best_flap[5],
        "ca_rmsd_a": round(best_flap[4], 2),
        "clash_target": "Neighboring BAFF trimers in pentagonal cluster (J-d)",
        "clashes_lt_2p5a": best_flap[0],
        "clashes_lt_3p5a": best_flap[1],
        "min_heavy_dist_a": best_flap[2],
        "jaccard_epitope_overlap": round(jac_beli_flap, 3),
        "shared_epitope_residues": len(ep_beli & ep_flap_f),
        "union_epitope_residues": len(ep_beli | ep_flap_f),
        "geometric_metric_note": f"3-subunit audit ({flap_summary}); counts distinct Fab heavy atoms <2.5A from any target heavy atom; subunit {best_flap[3]} BAFF-flap Jaccard={len(ep_beli & ep_flap_f)}/{len(ep_beli | ep_flap_f)} ({jac_beli_flap:.2f})",
    })

    # 2. Superpose 5Y9J (Belimumab) onto 4ZCH (APRIL-BAFF-BAFF heterotrimer using exact mmCIF auth spans)
    for bname, brng, other_baff_rng in [
        (f"BAFF1_{rng_4zch_baff1[0]}_{rng_4zch_baff1[1]}", rng_4zch_baff1, rng_4zch_baff2),
        (f"BAFF2_{rng_4zch_baff2[0]}_{rng_4zch_baff2[1]}", rng_4zch_baff2, rng_4zch_baff1),
    ]:
        ca_4zch = get_ca_by_uniprot(structs["4ZCH"], "A", unp_maps["4ZCH"], "Q9Y275", res_range=brng)
        comm4 = sorted(set(ca_5y9j) & set(ca_4zch))
        r4, t4, rmsd4 = kabsch_align(np.vstack([ca_5y9j[k] for k in comm4]), np.vstack([ca_4zch[k] for k in comm4]))
        fab_on_4 = fab_5y9j_c @ r4.T + t4
        april_c, _, _ = extract_atoms(structs["4ZCH"], ["A"], res_range=rng_4zch_april)
        obaff_c, _, _ = extract_atoms(structs["4ZCH"], ["A"], res_range=other_baff_rng)
        c25_ap, c35_ap, md_ap = count_clashes(fab_on_4, april_c)
        c25_ob, c35_ob, md_ob = count_clashes(fab_on_4, obaff_c)
        sup_rows.append({
            "superposition_id": f"5Y9J_Belimumab_onto_4ZCH_{bname}",
            "family": "BAFF/APRIL",
            "mobile_pdb": "5Y9J",
            "reference_pdb": "4ZCH",
            "aligned_target": f"BAFF Q9Y275 (5Y9J:A -> 4ZCH:A {brng[0]}-{brng[1]})",
            "n_aligned_ca": len(comm4),
            "ca_rmsd_a": round(rmsd4, 2),
            "clash_target": f"APRIL subunit (4ZCH:A {rng_4zch_april[0]}-{rng_4zch_april[1]})",
            "clashes_lt_2p5a": c25_ap,
            "clashes_lt_3p5a": c35_ap,
            "min_heavy_dist_a": md_ap,
            "jaccard_epitope_overlap": "",
            "shared_epitope_residues": "",
            "union_epitope_residues": "",
            "geometric_metric_note": f"Clashes vs other BAFF subunit ({other_baff_rng[0]}-{other_baff_rng[1]}): <2.5A={c25_ob}, <3.5A={c35_ob}, min={md_ob}A",
        })

    # 3. Compare conserved APRIL binding cleft: 1XU1 (APRIL-TACI) vs 1XU2 (APRIL-BCMA)
    ca_1xu1 = get_ca_by_uniprot(structs["1XU1"], "A", unp_maps["1XU1"], "Q9D777")
    ca_1xu2 = get_ca_by_uniprot(structs["1XU2"], "A", unp_maps["1XU2"], "Q9D777")
    comm_ap = sorted(set(ca_1xu1) & set(ca_1xu2))
    r_ap, t_ap, rmsd_ap = kabsch_align(np.vstack([ca_1xu1[k] for k in comm_ap]), np.vstack([ca_1xu2[k] for k in comm_ap]))
    taci_c, _, _ = extract_atoms(structs["1XU1"], ["R"])
    bcma_c, _, _ = extract_atoms(structs["1XU2"], ["R"])
    taci_on_bcma = taci_c @ r_ap.T + t_ap
    c25_tb, c35_tb, md_tb = count_clashes(taci_on_bcma, bcma_c)
    ep_taci = {(r["chain"], r["uniprot_resnum"]) for r in iface_res_cache["1XU1_APRIL_TACI"] if r["side"] == "A" and r["uniprot_resnum"] != ""}
    ep_bcma = {(r["chain"], r["uniprot_resnum"]) for r in iface_res_cache["1XU2_APRIL_BCMA"] if r["side"] == "A" and r["uniprot_resnum"] != ""}
    # Collapse to unique APRIL UniProt residue positions across trimer cleft
    ep_taci_u = {u for _, u in ep_taci}
    ep_bcma_u = {u for _, u in ep_bcma}
    jac_tb = len(ep_taci_u & ep_bcma_u) / max(1, len(ep_taci_u | ep_bcma_u))
    sup_rows.append({
        "superposition_id": "1XU1_TACI_vs_1XU2_BCMA_on_APRIL",
        "family": "BAFF/APRIL",
        "mobile_pdb": "1XU1",
        "reference_pdb": "1XU2",
        "aligned_target": "APRIL Q9D777 (1XU1:A -> 1XU2:A)",
        "n_aligned_ca": len(comm_ap),
        "ca_rmsd_a": round(rmsd_ap, 2),
        "clash_target": "Human BCMA CRD (1XU2:R) vs superposed TACI CRD2 (1XU1:R)",
        "clashes_lt_2p5a": c25_tb,
        "clashes_lt_3p5a": c35_tb,
        "min_heavy_dist_a": md_tb,
        "jaccard_epitope_overlap": round(jac_tb, 3),
        "shared_epitope_residues": len(ep_taci_u & ep_bcma_u),
        "union_epitope_residues": len(ep_taci_u | ep_bcma_u),
        "geometric_metric_note": "Direct competitive overlap of TACI-Fc (Atacicept) & BCMA binding cleft on APRIL",
    })

    # 4. Superpose 8Y31 (QX006N anti-IFNAR1 Fab + IFNAR1 SD3) onto 3SE3 (IFNalpha2b-IFNAR1-IFNAR2 ternary complex)
    ca_8y31 = get_ca_by_uniprot(structs["8Y31"], "E", unp_maps["8Y31"], "P17181")
    ca_3se3 = get_ca_by_uniprot(structs["3SE3"], "A", unp_maps["3SE3"], "P17181")
    comm_ifn = sorted(set(ca_8y31) & set(ca_3se3))
    r_ifn, t_ifn, rmsd_ifn = kabsch_align(np.vstack([ca_8y31[k] for k in comm_ifn]), np.vstack([ca_3se3[k] for k in comm_ifn]))
    qx_fab_c, _, _ = extract_atoms(structs["8Y31"], ["A", "B"])
    qx_on_3se3 = qx_fab_c @ r_ifn.T + t_ifn
    ifna2_c, _, _ = extract_atoms(structs["3SE3"], ["B"])
    ifnar2_c, _, _ = extract_atoms(structs["3SE3"], ["C"])
    c25_ifna, c35_ifna, md_ifna = count_clashes(qx_on_3se3, ifna2_c)
    c25_r2, c35_r2, md_r2 = count_clashes(qx_on_3se3, ifnar2_c)
    # Check IFNAR1 epitope overlap between QX006N (8Y31) and IFNalpha2b (3SE3) in UniProt P17181 coordinates
    ep_qx = {r["uniprot_resnum"] for r in iface_res_cache["8Y31_IFNAR1_QX006N"] if r["side"] == "A" and r["uniprot_resnum"] != ""}
    ep_ifna = {r["uniprot_resnum"] for r in iface_res_cache["3SE3_IFNAR1_IFNa2b"] if r["side"] == "A" and r["uniprot_resnum"] != ""}
    ep_ifna_sd3 = {u for u in ep_ifna if u >= 225}
    jac_ifn_all = len(ep_qx & ep_ifna) / max(1, len(ep_qx | ep_ifna))
    jac_ifn_sd3 = len(ep_qx & ep_ifna_sd3) / max(1, len(ep_qx | ep_ifna_sd3))
    sup_rows.append({
        "superposition_id": "8Y31_QX006N_onto_3SE3_IFNa2_IFNAR1",
        "family": "IFNAR1",
        "mobile_pdb": "8Y31",
        "reference_pdb": "3SE3",
        "aligned_target": "IFNAR1 SD3 P17181 (8Y31:E -> 3SE3:A)",
        "n_aligned_ca": len(comm_ifn),
        "ca_rmsd_a": round(rmsd_ifn, 2),
        "clash_target": "IFNalpha2b cytokine (3SE3:B)",
        "clashes_lt_2p5a": c25_ifna,
        "clashes_lt_3p5a": c35_ifna,
        "min_heavy_dist_a": md_ifna,
        "jaccard_epitope_overlap": round(jac_ifn_all, 3),
        "shared_epitope_residues": len(ep_qx & ep_ifna),
        "union_epitope_residues": len(ep_qx | ep_ifna),
        "geometric_metric_note": f"SD3-only Jaccard={jac_ifn_sd3:.3f} ({len(ep_qx & ep_ifna_sd3)}/{len(ep_qx | ep_ifna_sd3)}); vs IFNAR2(C) min={md_r2}A; 3SE3 NAG410 deltaBSA={iface_rows[8]['delta_bsa_glycan_a2']}A^2",
    })

    # 5. Superpose 6Y97 (Type II Obinutuzumab-CD20) onto 6VJA (Type I Rituximab-CD20) + compute Fab tilt angle!
    # Align CD20 homodimer (try both A->C, B->D and A->D, B->C to pick lowest RMSD dimer orientation!)
    ca_6y97_a = get_ca_by_uniprot(structs["6Y97"], "A", unp_maps["6Y97"], "P11836")
    ca_6y97_b = get_ca_by_uniprot(structs["6Y97"], "B", unp_maps["6Y97"], "P11836")
    ca_6vja_c = get_ca_by_uniprot(structs["6VJA"], "C", unp_maps["6VJA"], "P11836")
    ca_6vja_d = get_ca_by_uniprot(structs["6VJA"], "D", unp_maps["6VJA"], "P11836")

    def align_dimer(m1, m2, r1, r2):
        c1 = sorted(set(m1) & set(r1))
        c2 = sorted(set(m2) & set(r2))
        mp = np.vstack([m1[k] for k in c1] + [m2[k] for k in c2])
        rp = np.vstack([r1[k] for k in c1] + [r2[k] for k in c2])
        return kabsch_align(mp, rp), len(c1) + len(c2)

    (rot1, tr1, rmsd1), n1 = align_dimer(ca_6y97_a, ca_6y97_b, ca_6vja_c, ca_6vja_d)
    (rot2, tr2, rmsd2), n2 = align_dimer(ca_6y97_a, ca_6y97_b, ca_6vja_d, ca_6vja_c)
    if rmsd1 <= rmsd2:
        r_cd, t_cd, rmsd_cd, n_cd = rot1, tr1, rmsd1, n1
        dimer_map = "6Y97:A,B -> 6VJA:C,D"
    else:
        r_cd, t_cd, rmsd_cd, n_cd = rot2, tr2, rmsd2, n2
        dimer_map = "6Y97:A,B -> 6VJA:D,C"

    obi_fab_c, _, _ = extract_atoms(structs["6Y97"], ["H", "L"])
    obi_on_6vja = obi_fab_c @ r_cd.T + t_cd
    rtx_fab1_c, _, _ = extract_atoms(structs["6VJA"], ["H", "L"])
    rtx_fab2_c, _, _ = extract_atoms(structs["6VJA"], ["I", "M"])
    # Check clash vs closer Rituximab Fab and vs both Rituximab Fabs
    c25_r1, c35_r1, md_r1 = count_clashes(obi_on_6vja, rtx_fab1_c)
    c25_r2b, c35_r2b, md_r2b = count_clashes(obi_on_6vja, rtx_fab2_c)
    c25_rtx_all, c35_rtx_all, md_rtx_all = count_clashes(obi_on_6vja, np.vstack([rtx_fab1_c, rtx_fab2_c]))

    # Compute exact Fab binding tilt angle relative to CD20 transmembrane axis (and inter-Fab angle)
    # CD20 dimer TM axis = vector from intracellular/lower TM centroid to extracellular ECL2 centroid
    cd20_c_all = np.vstack([ca_6vja_c[k] for k in ca_6vja_c] + [ca_6vja_d[k] for k in ca_6vja_d])
    ecl2_pts = np.vstack([ca_6vja_c[k] for k in ca_6vja_c if 160 <= k <= 185] + [ca_6vja_d[k] for k in ca_6vja_d if 160 <= k <= 185])
    tm_axis = ecl2_pts.mean(axis=0) - cd20_c_all.mean(axis=0)
    tm_axis = tm_axis / np.linalg.norm(tm_axis)

    # Compare VH/VL principal long axis (from interface CDR centroid to Fv/Fab distal centroid) for Obinutuzumab vs closest Rituximab Fab
    def fab_axis(fab_pts: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        v = fab_pts.mean(axis=0) - anchor
        return v / np.linalg.norm(v)

    # Match Obinutuzumab to whichever Rituximab Fab shares the primary contact epitope
    rtx_near = rtx_fab1_c if c35_r1 >= c35_r2b else rtx_fab2_c
    v_obi = fab_axis(obi_on_6vja, ecl2_pts.mean(axis=0))
    v_rtx = fab_axis(rtx_near, ecl2_pts.mean(axis=0))
    # Restrict Rituximab Fab to VH+VL (residues 1-117) so length matches 6Y97 Fv (which resolves residues 1-117)!
    rtx_fv_chains = ["H", "L"] if c35_r1 >= c35_r2b else ["I", "M"]
    rtx_fv_c, _, _ = extract_atoms(structs["6VJA"], rtx_fv_chains, res_range=(1, 117))
    v_rtx_fv = fab_axis(rtx_fv_c, ecl2_pts.mean(axis=0))
    tilt_obi_deg = math.degrees(math.acos(np.clip(np.dot(v_obi, tm_axis), -1.0, 1.0)))
    tilt_rtx_deg = math.degrees(math.acos(np.clip(np.dot(v_rtx_fv, tm_axis), -1.0, 1.0)))
    inter_fab_deg = math.degrees(math.acos(np.clip(np.dot(v_obi, v_rtx_fv), -1.0, 1.0)))

    # CD20 ECL2 (strictly filtered to declared UniProt P11836 ECL2 interval 142-188; excludes ECL1 residues 76, 77!)
    ep_obi_ecl2 = {
        int(r["uniprot_resnum"])
        for r in iface_res_cache["6Y97_CD20_Obinutuzumab"]
        if r["side"] == "A" and r["uniprot_resnum"] != "" and 142 <= int(r["uniprot_resnum"]) <= 188
    }
    ep_rtx_ecl2 = {
        int(r["uniprot_resnum"])
        for r in iface_res_cache["6VJA_CD20_Rituximab_Fab1"]
        if r["side"] == "A" and r["uniprot_resnum"] != "" and 142 <= int(r["uniprot_resnum"]) <= 188
    }
    jac_cd20 = len(ep_obi_ecl2 & ep_rtx_ecl2) / max(1, len(ep_obi_ecl2 | ep_rtx_ecl2))
    sup_rows.append({
        "superposition_id": "6Y97_Obinutuzumab_vs_6VJA_Rituximab_on_CD20",
        "family": "CD20",
        "mobile_pdb": "6Y97",
        "reference_pdb": "6VJA",
        "aligned_target": f"CD20 homodimer P11836 ({dimer_map})",
        "n_aligned_ca": n_cd,
        "ca_rmsd_a": round(rmsd_cd, 2),
        "clash_target": "Rituximab Fabs (6VJA:H,L,I,M)",
        "clashes_lt_2p5a": c25_rtx_all,
        "clashes_lt_3p5a": c35_rtx_all,
        "min_heavy_dist_a": md_rtx_all,
        "jaccard_epitope_overlap": round(jac_cd20, 3),
        "shared_epitope_residues": len(ep_obi_ecl2 & ep_rtx_ecl2),
        "union_epitope_residues": len(ep_obi_ecl2 | ep_rtx_ecl2),
        "tilt_obi_deg": round(tilt_obi_deg, 1),
        "tilt_rtx_deg": round(tilt_rtx_deg, 1),
        "inter_fv_deg": round(inter_fab_deg, 1),
        "geometric_metric_note": (
            f"2:1 vs 2:2 stoichiometry; strict ECL2 (142-188) overlap={len(ep_obi_ecl2 & ep_rtx_ecl2)}/{len(ep_obi_ecl2 | ep_rtx_ecl2)} "
            f"(excluding non-ECL2 residues 76, 77); centroid-based Fv axis angle vs CD20 TM axis: "
            f"Obinutuzumab={tilt_obi_deg:.1f} deg, Rituximab={tilt_rtx_deg:.1f} deg, inter-Fv angle={inter_fab_deg:.1f} deg"
        ),
    })

    # 6. Superpose 3ODI (Voclosporin E-ISA247) onto 3ODL (Voclosporin Z-ISA247) via Cyclophilin A
    ca_3odi = get_ca_by_uniprot(structs["3ODI"], "A", unp_maps["3ODI"], "A8K220")
    ca_3odl = get_ca_by_uniprot(structs["3ODL"], "A", unp_maps["3ODL"], "A8K220")
    comm_cy = sorted(set(ca_3odi) & set(ca_3odl))
    r_cy, t_cy, rmsd_cy = kabsch_align(np.vstack([ca_3odi[k] for k in comm_cy]), np.vstack([ca_3odl[k] for k in comm_cy]))
    voc_e_c, _, voc_e_meta = extract_atoms(structs["3ODI"], ["B"], include_het_polymer=True)
    voc_z_c, _, voc_z_meta = extract_atoms(structs["3ODL"], ["B"], include_het_polymer=True)
    voc_e_on_z = voc_e_c @ r_cy.T + t_cy
    # Pocket overlap on Cyclophilin A
    ep_ve = {r["auth_resseq"] for r in iface_res_cache["3ODI_CypA_Voclosporin_E"] if r["side"] == "A"}
    ep_vz = {r["auth_resseq"] for r in iface_res_cache["3ODL_CypA_Voclosporin_Z"] if r["side"] == "A"}
    jac_voc = len(ep_ve & ep_vz) / max(1, len(ep_ve | ep_vz))
    # 6a. Exact residue-and-atom-ID-matched displacement across all 86 heavy atoms
    e_by_key = {(m["resseq"], m["atom"]): pt for m, pt in zip(voc_e_meta, voc_e_on_z)}
    z_by_key = {(m["resseq"], m["atom"]): pt for m, pt in zip(voc_z_meta, voc_z_c)}
    matched_keys = sorted(set(e_by_key) & set(z_by_key))
    if len(matched_keys) != len(voc_e_meta) or len(matched_keys) != len(voc_z_meta):
        raise RuntimeError(f"3ODI vs 3ODL atom-ID match incomplete: {len(matched_keys)} matched of {len(voc_e_meta)}/{len(voc_z_meta)}")
    matched_dists = np.array([float(np.linalg.norm(e_by_key[k] - z_by_key[k])) for k in matched_keys], dtype=float)
    max_idx = int(np.argmax(matched_dists))
    max_key = matched_keys[max_idx]
    exact_med = float(np.median(matched_dists))
    exact_max = float(np.max(matched_dists))
    # 6b. Nearest-neighbor heavy-atom shift (kept explicitly labeled alongside exact atom-matched displacement)
    d_ez_nn = cKDTree(voc_z_c).query(voc_e_on_z, k=1)[0]
    sup_rows.append({
        "superposition_id": "3ODI_VoclosporinE_vs_3ODL_VoclosporinZ",
        "family": "Calcineurin/CypA",
        "mobile_pdb": "3ODI",
        "reference_pdb": "3ODL",
        "aligned_target": "Cyclophilin A (3ODI:A -> 3ODL:A)",
        "n_aligned_ca": len(comm_cy),
        "ca_rmsd_a": round(rmsd_cy, 2),
        "clash_target": "Voclosporin Z-isomer (3ODL:B; occupancy overlap check)",
        "clashes_lt_2p5a": int(np.sum(d_ez_nn < 2.5)),
        "clashes_lt_3p5a": int(np.sum(d_ez_nn < 3.5)),
        "min_heavy_dist_a": round(float(np.min(d_ez_nn)), 2),
        "jaccard_epitope_overlap": round(jac_voc, 3),
        "shared_epitope_residues": len(ep_ve & ep_vz),
        "union_epitope_residues": len(ep_ve | ep_vz),
        "exact_atom_matched_median_shift_a": round(exact_med, 2),
        "exact_atom_matched_max_shift_a": round(exact_max, 2),
        "nearest_neighbor_max_shift_a": round(float(np.max(d_ez_nn)), 2),
        "geometric_metric_note": (
            f"Exact residue+atom-ID-matched shift across all {len(matched_keys)} heavy atoms: "
            f"median={exact_med:.2f}A, max={exact_max:.2f}A (res {max_key[0]} atom {max_key[1]} on calcineurin-facing Bmt1 diene effector arm); "
            f"nearest-neighbor heavy-atom shift: median={np.median(d_ez_nn):.2f}A, max={np.max(d_ez_nn):.2f}A"
        ),
    })

    pd.DataFrame(struct_rows).to_csv(RESULTS_DIR / "pdb_structure_summary.csv", index=False)
    pd.DataFrame(iface_rows).to_csv(RESULTS_DIR / "pdb_interface_sasa_summary.csv", index=False)
    pd.DataFrame(sup_rows).to_csv(RESULTS_DIR / "pdb_superposition_clashes.csv", index=False)
    pd.DataFrame(epitope_rows).to_csv(RESULTS_DIR / "pdb_residue_epitopes.csv", index=False)
    print(f"[03] Structural forensics complete: {len(struct_rows)} PDBs, {len(iface_rows)} interfaces, {len(sup_rows)} superpositions, {len(epitope_rows)} epitope residues.")


if __name__ == "__main__":
    main()
