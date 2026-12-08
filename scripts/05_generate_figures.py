#!/usr/bin/env python3
"""Cycle 7 Script 05: Generate 4 Print-Matched 400-DPI Publication Figures (7.7 x 4.95 in)
strictly from tracked CSV/JSON files in results/ (no temporary cache reads, zero hardcoded numbers).

Visual polish invariants:
- Print-matched 7.7 x 4.95 in canvas at 400 DPI (prints ~1:1 in letter PDF; >=6.5 pt final fonts)
- Single-line rotated x-tick labels on heatmaps (zero tick collision)
- External below-axis legend on DDI forest plot (zero marker clipping)
- Horizontally SVD-oriented RDKit depictions (rdCoordGen.AddCoords + fixedFontSize=30 + tight crop).
"""

from __future__ import annotations

import io
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdCoordGen, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 400,
    "savefig.dpi": 400,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.cal": "sans",
    "mathtext.tt": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "mathtext.default": "regular",
})

COL_NAVY = "#1e3a5f"
COL_TEAL = "#0f766e"
COL_CORAL = "#c2410c"
COL_AMBER = "#b45309"
COL_PURPLE = "#6d28d9"
COL_SLATE = "#475569"
COL_LIGHT = "#cbd5e1"
COL_RED = "#b91c1c"
COL_BLUE = "#1d4ed8"


def hu(val: float, nd: int = 1) -> str:
    """Exact decimal ROUND_HALF_UP formatting so figure labels match the manuscript tables."""
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def _add_panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.8, fontweight="bold", va="top", ha="left", color="#0f172a")


def build_enpatoran_core_template(parent_smiles: str) -> Chem.Mol:
    """Create ONE deterministic horizontally oriented 2D template from the shared Enpatoran core
    (quinoline-8-carbonitrile + 3-amino-5-difluoromethyl-piperidine, an exact substructure of parent and all 6 MMPs)
    so rdDepictor.GenerateDepictionMatching2DStructure prevents any 180-degree flips across the 6 cards.
    """
    parent = Chem.MolFromSmiles(parent_smiles)
    # Remove exactly one F from the C5' CF3 so the core is an exact substructure of parent AND ENP-MMP1..ENP-MMP6
    cf3_match = parent.GetSubstructMatch(Chem.MolFromSmarts("C(F)(F)F"))
    rw = Chem.RWMol(parent)
    if cf3_match:
        rw.RemoveAtom(cf3_match[1])
    tmpl = rw.GetMol()
    Chem.SanitizeMol(tmpl)
    rdCoordGen.AddCoords(tmpl)
    conf = tmpl.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(tmpl.GetNumAtoms())], dtype=float)
    center = pts.mean(axis=0)
    pts_c = pts - center
    # Orient longest molecular axis strictly horizontal via SVD
    _, _, vt = np.linalg.svd(pts_c, full_matrices=False)
    ang = math.atan2(vt[0, 1], vt[0, 0])
    ca, sa = math.cos(-ang), math.sin(-ang)
    rot = np.array([[ca, -sa], [sa, ca]])
    pts_rot = pts_c @ rot.T
    # Deterministically place the C#N carbonitrile on the LEFT (x < 0) and piperidine on the RIGHT (x > 0)
    cn_match = tmpl.GetSubstructMatch(Chem.MolFromSmarts("C#N"))
    if cn_match and pts_rot[cn_match[0], 0] > 0:
        pts_rot[:, 0] = -pts_rot[:, 0]
        pts_rot[:, 1] = -pts_rot[:, 1]
    # Deterministically place quinoline N1 below C#N (or consistent vertical sign)
    qn_match = tmpl.GetSubstructMatch(Chem.MolFromSmarts("c1ccc2ncccc2c1"))
    if qn_match and pts_rot[qn_match[4], 1] > 0:
        # Pure 180-deg flip not needed; keep proper rigid rotation (no reflection so stereo wedges stay intact!)
        pass
    for i in range(tmpl.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(pts_rot[i, 0]), float(pts_rot[i, 1]), 0.0))
    return tmpl


def render_aligned_mmp_png(
    smiles: str,
    template: Chem.Mol,
    width: int = 680,
    height: int = 275,
    target_aspect: float = 2.25,
) -> np.ndarray:
    """Render RDKit 2D depiction deterministically aligned to the horizontal Enpatoran template,
    with crisp wedged stereobonds, fixedFontSize=38, tight cropping, and symmetric white padding to 2.25:1.
    """
    mol = Chem.MolFromSmiles(smiles)
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    if not mol.HasSubstructMatch(template):
        raise RuntimeError(f"MMP SMILES failed substructure match to shared Enpatoran template: {smiles}")
    rdDepictor.GenerateDepictionMatching2DStructure(mol, template)
    Chem.WedgeMolBonds(mol, mol.GetConformer())

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.fixedFontSize = 38
    opts.bondLineWidth = 2.6
    opts.padding = 0.03
    opts.clearBackground = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")
    arr = np.asarray(img)
    # Tight-crop white borders with minimal 5px margin
    mask = np.any(arr < 248, axis=2)
    ys, xs = np.where(mask)
    if len(ys) and len(xs):
        y0, y1 = max(0, int(ys.min()) - 5), min(arr.shape[0], int(ys.max()) + 6)
        x0, x1 = max(0, int(xs.min()) - 5), min(arr.shape[1], int(xs.max()) + 6)
        arr = arr[y0:y1, x0:x1]
    # Symmetrically pad with white to uniform target_aspect (width / height = 2.25)
    h, w, _ = arr.shape
    cur_aspect = w / max(1, h)
    if cur_aspect < target_aspect:
        new_w = int(round(h * target_aspect))
        pad_tot = max(0, new_w - w)
        pl = pad_tot // 2
        pr = pad_tot - pl
        arr = np.pad(arr, ((0, 0), (pl, pr), (0, 0)), mode="constant", constant_values=255)
    elif cur_aspect > target_aspect:
        new_h = int(round(w / target_aspect))
        pad_tot = max(0, new_h - h)
        pt = pad_tot // 2
        pb = pad_tot - pt
        arr = np.pad(arr, ((pt, pb), (0, 0), (0, 0)), mode="constant", constant_values=255)
    return arr


# =============================================================================
# FIGURE 1: Genetics (Open Targets + ClinVar) & Multi-Cohort GEO Transcriptomics
# =============================================================================
def build_fig1() -> None:
    ot = pd.read_csv(RES / "genomics_opentargets.csv")
    cv = pd.read_csv(RES / "genomics_clinical_variants.csv")
    gp = pd.read_csv(RES / "geo_pathway_validation.csv")
    gd = pd.read_csv(RES / "geo_module_dissociation.csv")

    fig = plt.figure(figsize=(7.7, 4.95))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.22], height_ratios=[1.0, 1.12],
                           left=0.09, right=0.97, top=0.93, bottom=0.14, wspace=0.34, hspace=0.46)

    # Panel A: Open Targets Genetic Association vs Clinical Precedence across SLE, LN, IgAN, CVID
    ax_a = fig.add_subplot(gs[0, 0])
    _add_panel_label(ax_a, "A", x=-0.18, y=1.10)
    dis_colors = {"SLE": COL_NAVY, "LN": COL_BLUE, "IgAN": COL_CORAL, "CVID": COL_TEAL}
    dis_markers = {"SLE": "o", "LN": "s", "IgAN": "^", "CVID": "D"}
    sub_ot = ot[(ot["genetic_association_score"] > 0) | (ot["clinical_known_drug_score"] > 0)].copy()

    for dk in ("SLE", "LN", "IgAN", "CVID"):
        dsub = sub_ot[sub_ot["disease_key"] == dk]
        ax_a.scatter(
            dsub["genetic_association_score"],
            dsub["clinical_known_drug_score"],
            c=dis_colors[dk], marker=dis_markers[dk], s=30, alpha=0.88,
            edgecolors="white", linewidths=0.4, label=dk, zorder=3,
        )

    # Carefully placed non-overlapping callouts for key points (including CD20 CVID; >= 6.0 pt)
    callouts = [
        ("TNFSF13", "IgAN", "TNFSF13 (IgAN)", (-62, -16)),
        ("TLR7", "SLE", "TLR7 (SLE)", (-48, 8)),
        ("TNFRSF13B", "CVID", "TACI (CVID)", (-42, 13)),
        ("TNFRSF13B", "IgAN", "TACI (IgAN)", (-26, 26)),
        ("TNFRSF13B", "SLE", "TACI (SLE)", ("data", 0.255, 0.235)),
        ("MS4A1", "CVID", "CD20 (CVID)", ("data", 0.135, 0.085)),
        ("TNFSF13B", "SLE", "BAFF (SLE)", (8, 3)),
        ("PPP3CA", "LN", "PPP3CA (LN)", (8, -6)),
        ("IFNAR1", "SLE", "IFNAR1 (SLE)", (8, -16)),
        ("MS4A1", "LN", "CD20 (LN/SLE)", (8, -3)),
    ]
    for sym, dk, lbl, off in callouts:
        r = sub_ot[(sub_ot["symbol"] == sym) & (sub_ot["disease_key"] == dk)]
        if len(r):
            x, y = float(r.iloc[0]["genetic_association_score"]), float(r.iloc[0]["clinical_known_drug_score"])
            if off[0] == "data":
                xyt, tcoords = (off[1], off[2]), "data"
            else:
                xyt, tcoords = off, "offset points"
            ax_a.annotate(
                lbl, (x, y), xytext=xyt, textcoords=tcoords,
                fontsize=6.0, color="#1e293b", fontweight="normal",
                arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.45},
            )
    ax_a.set_xlim(-0.06, 0.92)
    ax_a.set_ylim(-0.08, 1.14)
    ax_a.set_xlabel("Open Targets Genetic Association Score")
    ax_a.set_ylabel("Clinical Precedence Score")
    ax_a.set_title("Human Genetic vs Clinical Anchors")
    ax_a.grid(True, linestyle=":", alpha=0.35)
    ax_a.legend(loc="center", bbox_to_anchor=(0.43, 0.56), frameon=True, facecolor="white", framealpha=0.92, ncol=1, borderpad=0.3, handletextpad=0.2, fontsize=6.1)

    # Panel B: ClinVar Single-Gene P/LP Immunodeficiency & Monogenic SLE Variants
    ax_b = fig.add_subplot(gs[0, 1])
    _add_panel_label(ax_b, "B", x=-0.16, y=1.10)
    g_order = cv["symbol"].value_counts().index.tolist()
    c_types = ["missense", "nonsense", "frameshift", "canonical_splice", "inframe_indel", "intragenic_cnv", "other"]
    c_cols = {
        "missense": COL_NAVY, "nonsense": "#dc2626", "frameshift": "#d97706",
        "canonical_splice": COL_TEAL, "inframe_indel": COL_PURPLE,
        "intragenic_cnv": "#0284c7", "other": COL_SLATE,
    }
    c_lbls = {
        "missense": "Missense", "nonsense": "Nonsense", "frameshift": "Frameshift",
        "canonical_splice": "Splice", "inframe_indel": "In-frame",
        "intragenic_cnv": "Intragenic CNV", "other": "Other",
    }
    tab = cv.groupby(["symbol", "consequence_class"]).size().unstack(fill_value=0).reindex(g_order)
    y_pos = np.arange(len(g_order))
    left = np.zeros(len(g_order))
    for ct in c_types:
        if ct not in tab.columns or tab[ct].sum() == 0:
            continue
        vals = tab[ct].values.astype(float)
        ax_b.barh(y_pos, vals, left=left, height=0.62, color=c_cols[ct], label=c_lbls[ct], edgecolor="white", linewidth=0.35)
        left += vals
    for i, tot in enumerate(left):
        ax_b.text(tot + 0.8, i, f"n={int(tot)}", va="center", ha="left", fontsize=6.4, color="#1e293b", fontweight="bold")
    gene_pheno = {
        "TNFRSF13B": "TNFRSF13B (TACI: CVID/IgAD)",
        "CD19": "CD19 (CVID3)",
        "IFNAR1": "IFNAR1 (Viral/Herpes)",
        "TNFRSF13C": "TNFRSF13C (BAFFR: CVID4)",
        "TLR7": "TLR7 (Monogenic SLE)",
        "MS4A1": "MS4A1 (CD20: CVID5)",
    }
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([gene_pheno.get(g, g) for g in g_order], fontsize=6.4)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, max(left) * 1.18)
    ax_b.set_xlabel("Single-Gene ClinVar P/LP Variants (n)")
    ax_b.set_title("Human Genetic Liability Phenotypes (ClinVar)")
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, ncol=2, fontsize=6.0, handlelength=1.0, columnspacing=0.6)
    ax_b.grid(axis="x", linestyle=":", alpha=0.35)

    # Panel C: Cross-Cohort Human Transcriptomic Heatmap (single-line rotated x-ticks!)
    ax_c = fig.add_subplot(gs[1, 0])
    _add_panel_label(ax_c, "C", x=-0.18, y=1.10)
    heat_genes = ["IFI27", "MX1", "ISG15", "IFIT1", "RSAD2", "SIGLEC1", "TNFSF13B", "MS4A1", "CD19", "JCHAIN", "TNFRSF17", "C1QA", "C3"]
    coh_order = [
        ("SLE_Blood_GSE61635", "SLE Blood"),
        ("SLE_PBMC_GSE121239", "SLE PBMC"),
        ("LN_Glom_GSE32591", "LN Glom"),
        ("LN_Tub_GSE32591", "LN Tub"),
        ("IgAN_Glom_GSE93798", "IgAN Glom"),
        ("LN_vs_IgAN_Glom_GSE104948", "LN vs IgAN"),
    ]
    mat = np.full((len(coh_order), len(heat_genes)), np.nan)
    sig = np.zeros((len(coh_order), len(heat_genes)), dtype=bool)
    for r_i, (cid, _) in enumerate(coh_order):
        sub = gp[gp["cohort_id"] == cid].set_index("gene")
        for c_i, g in enumerate(heat_genes):
            if g in sub.index:
                mat[r_i, c_i] = float(sub.loc[g, "log2fc"])
                sig[r_i, c_i] = float(sub.loc[g, "bh_fdr_q"]) < 0.05

    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad("#e2e8f0")
    im = ax_c.imshow(mat, cmap=cmap, vmin=-2.5, vmax=3.6, aspect="auto")
    for r_i in range(len(coh_order)):
        for c_i in range(len(heat_genes)):
            if np.isnan(mat[r_i, c_i]):
                ax_c.text(c_i, r_i, "·", ha="center", va="center", fontsize=7.0, color="#64748b")
            elif sig[r_i, c_i]:
                txt_col = "white" if abs(mat[r_i, c_i]) > 1.85 else "#0f172a"
                ax_c.text(c_i, r_i, "*", ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_col)
    ax_c.set_yticks(np.arange(len(coh_order)))
    ax_c.set_yticklabels([lbl for _, lbl in coh_order], fontsize=6.4)
    ax_c.set_xticks(np.arange(len(heat_genes)))
    ax_c.set_xticklabels(heat_genes, rotation=45, ha="right", fontsize=6.1)
    ax_c.set_title("Cross-Cohort Pathway Shifts (*q < 0.05)")
    cb = fig.colorbar(im, ax=ax_c, fraction=0.042, pad=0.02, extend="max")
    cb.set_label(r"$\log_2\mathrm{FC}$", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.0)

    # Panel D: Multivariable Cell-Adjusted IFN vs Plasma-Cell Module Dissociation
    ax_d = fig.add_subplot(gs[1, 1])
    _add_panel_label(ax_d, "D", x=-0.16, y=1.10)
    gd_idx = gd.set_index("cohort_id")
    y_c = np.arange(len(coh_order))
    h = 0.25
    ifn_raw = [float(gd_idx.loc[c, "ifn_delta_z"]) for c, _ in coh_order]
    ifn_adj = [float(gd_idx.loc[c, "adj_ifn_beta"]) for c, _ in coh_order]
    pls_raw = [float(gd_idx.loc[c, "plasma_delta_z"]) for c, _ in coh_order]
    pls_adj = [float(gd_idx.loc[c, "adj_plasma_beta"]) for c, _ in coh_order]

    ax_d.barh(y_c - 1.5 * h, ifn_raw, height=h, color=COL_NAVY, label="IFN module (crude Δz)")
    ax_d.barh(y_c - 0.5 * h, ifn_adj, height=h, color=COL_BLUE, alpha=0.75, label="IFN module (cell-adj β)")
    ax_d.barh(y_c + 0.5 * h, pls_raw, height=h, color=COL_CORAL, label="Plasma/IgA (crude Δz)")
    ax_d.barh(y_c + 1.5 * h, pls_adj, height=h, color="#fb923c", label="Plasma/IgA (cell-adj β)")
    ax_d.axvline(0, color="#334155", lw=0.7)
    ax_d.set_yticks(y_c)
    ax_d.set_yticklabels([lbl for _, lbl in coh_order], fontsize=6.4)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-0.35, 1.98)
    ax_d.set_xlabel("Standardized Module Shift (z-score / OLS β)")
    ax_d.set_title("IFN vs Plasma Dissociation (Cell-Adjusted)")
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.0, handlelength=1.1)
    ax_d.grid(axis="x", linestyle=":", alpha=0.35)

    out = FIGS / "fig1_genetics_and_transcriptomics.png"
    fig.savefig(out, dpi=400)
    plt.close(fig)
    print(f"  Saved {out.name}")


# =============================================================================
# FIGURE 2: Indication-Restricted FAERS Safety, 2026 Labels, IgAN Wave & DDIs
# =============================================================================
def build_fig2() -> None:
    h2h = pd.read_csv(RES / "faers_head_to_head_endpoints.csv")
    lbl = pd.read_csv(RES / "fda_label_warnings.csv")
    demo = pd.read_csv(RES / "faers_cohort_demographics.csv").set_index("cohort_id")
    trend = pd.read_csv(RES / "faers_quarterly_trend.csv")
    ddi = pd.read_csv(RES / "faers_ddi_forensics.csv")

    fig = plt.figure(figsize=(7.7, 4.95))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.18, 1.0], height_ratios=[1.08, 1.02],
                           left=0.22, right=0.97, top=0.93, bottom=0.15, wspace=0.44, hspace=0.50)

    # Panel A: Crude vs Region-MH & Reporter-MH Stratified Forest Plot (Core Contrasts + Simpson Paradox)
    ax_a = fig.add_subplot(gs[0, 0])
    _add_panel_label(ax_a, "A", x=-0.46, y=1.10)
    picks = [
        ("SLE_nonLN_Anifrolumab_vs_Belimumab", "herpes_zoster_pure", "SLE ANI vs BEL: Herpes Zoster"),
        ("SLE_nonLN_Anifrolumab_vs_Belimumab", "depression_suicidality", "SLE ANI vs BEL: Depression/Suic."),
        ("SLE_nonLN_Anifrolumab_vs_Belimumab", "fatal_outcome", "SLE ANI vs BEL: Fatal (Reg. Atten.)"),
        ("LN_Voclosporin_vs_Belimumab", "hypertension_crisis", "LN VOC vs BEL: Hypertension"),
        ("LN_Voclosporin_vs_Belimumab", "aki_nephrotoxicity", "LN VOC vs BEL: AKI / eGFR"),
        ("LN_Voclosporin_vs_Belimumab", "depression_suicidality", "LN VOC vs BEL: Depression/Suic."),
        ("LN_ONLY_Obinutuzumab_vs_Belimumab", "infusion_hypersensitivity", "LN OBI vs BEL: Infusion/Hypersens."),
        ("LN_ONLY_Obinutuzumab_vs_Voclosporin", "serious_opportunistic_infection", "LN OBI vs VOC: Severe Inf. PTs"),
        ("LN_ONLY_Obinutuzumab_vs_Voclosporin", "hypertension_crisis", "LN OBI vs VOC: Hypertension"),
    ]
    y_idx = np.arange(len(picks))
    for i, (cid, ep, _) in enumerate(picks):
        row = h2h[(h2h["contrast_id"] == cid) & (h2h["endpoint_key"] == ep)].iloc[0]
        cr, clo, chi = float(row["crude_or"]), float(row["crude_ci_low"]), float(row["crude_ci_high"])
        ax_a.errorbar(cr, i - 0.18, xerr=[[cr - clo], [chi - cr]], fmt="o", color=COL_NAVY, markersize=3.8, elinewidth=1.0, capsize=1.5, label="Crude OR" if i == 0 else None)
        if pd.notna(row["region_mh_or"]):
            mr, mlo, mhi = float(row["region_mh_or"]), float(row["region_mh_ci_low"]), float(row["region_mh_ci_high"])
            ax_a.errorbar(mr, i + 0.04, xerr=[[mr - mlo], [mhi - mr]], fmt="s", color=COL_CORAL, markersize=3.4, elinewidth=1.0, capsize=1.5, label="Region MH-OR" if i == 0 else None)
        if pd.notna(row["reporter_mh_or"]):
            rr, rlo, rhi = float(row["reporter_mh_or"]), float(row["reporter_mh_ci_low"]), float(row["reporter_mh_ci_high"])
            ax_a.errorbar(rr, i + 0.24, xerr=[[rr - rlo], [rhi - rr]], fmt="^", color=COL_TEAL, markersize=3.4, elinewidth=1.0, capsize=1.5, label="Reporter MH-OR" if i == 0 else None)
    ax_a.axvline(1.0, color="#475569", linestyle="--", lw=0.8)
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.08, 35.0)
    ax_a.set_yticks(y_idx)
    ax_a.set_yticklabels([p[2] for p in picks], fontsize=6.1)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Odds Ratio (95% CI, log scale)")
    ax_a.set_title("Disjoint Active-Comparator FAERS Signals", pad=13)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 0.99), frameon=False, ncol=3, fontsize=6.0, handletextpad=0.15, columnspacing=0.55)
    ax_a.grid(axis="x", linestyle=":", alpha=0.35)

    # Panel B: 2026 DailyMed SPL Safety Matrix (7 labels x 9 domains)
    ax_b = fig.add_subplot(gs[0, 1])
    _add_panel_label(ax_b, "B", x=-0.26, y=1.10)
    cols_lbl = [
        ("has_boxed_warning", "Boxed"),
        ("warn_herpes_zoster", "HZ"),
        ("warn_serious_infections", "Inf"),
        ("warn_pml", "PML"),
        ("warn_depression_suicidality", "Depr"),
        ("warn_nephrotoxicity", "Neph"),
        ("warn_hypertension", "HTN"),
        ("warn_hypogammaglobulinemia", "HypoIg"),
        ("ddi_cyp3a4", "CYP3A"),
    ]
    mat_l = np.zeros((len(lbl), len(cols_lbl)))
    for i, r in lbl.iterrows():
        for j, (ck, _) in enumerate(cols_lbl):
            mat_l[i, j] = 1.0 if bool(r[ck]) else 0.0
    ax_b.imshow(mat_l, cmap=matplotlib.colors.ListedColormap(["#f1f5f9", COL_NAVY]), aspect="auto", vmin=0, vmax=1)
    for i in range(len(lbl)):
        for j in range(len(cols_lbl)):
            ax_b.text(j, i, "●" if mat_l[i, j] > 0.5 else "–", ha="center", va="center", fontsize=7.0, color="white" if mat_l[i, j] > 0.5 else "#94a3b8")
    ax_b.set_yticks(np.arange(len(lbl)))
    ax_b.set_yticklabels([f"{r['brand']} ({str(r['initial_marketing_date'])[:4]})" for _, r in lbl.iterrows()], fontsize=6.2)
    ax_b.set_xticks(np.arange(len(cols_lbl)))
    ax_b.set_xticklabels([x[1] for x in cols_lbl], rotation=40, ha="right", fontsize=6.2)
    ax_b.set_title("2026 DailyMed HL7 SPL Warnings Matrix")
    for k in np.arange(-0.5, len(lbl), 1):
        ax_b.axhline(k, color="white", lw=0.8)
    for k in np.arange(-0.5, len(cols_lbl), 1):
        ax_b.axvline(k, color="white", lw=0.8)

    # Panel C: Quarterly Trajectory — Dynamically pull cohort n from faers_cohort_demographics.csv!
    ax_c = fig.add_subplot(gs[1, 0])
    _add_panel_label(ax_c, "C", x=-0.46, y=1.10)
    qs = ["2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]
    x_q = np.arange(len(qs))
    c_specs = [
        ("SIBEPRENLIMAB_POSTLAUNCH_ALL", "Sibeprenlimab all", COL_CORAL, "o"),
        ("ANIFROLUMAB_SLE_ALL", "Anifrolumab SLE", COL_NAVY, "s"),
        ("OBINUTUZUMAB_LN_SLE", "Obinutuzumab LN/SLE", COL_TEAL, "^"),
        ("INEBILIZUMAB_AUTOIMMUNE", "Inebilizumab NMOSD/IgG4", COL_PURPLE, "D"),
    ]
    for cid, base_lbl, col, mk in c_specs:
        n_tot = int(demo.loc[cid, "n_cases"])
        sub_t = trend[trend["cohort_id"] == cid].set_index("quarter").reindex(qs)["n_cases"].fillna(0).values
        ax_c.plot(x_q, sub_t, marker=mk, markersize=3.8, lw=1.5, color=col, label=f"{base_lbl} (n={n_tot:,})")
    voy_dt = str(lbl.set_index("brand").loc["VOYXACT", "initial_marketing_date"])
    voy_yr, voy_mo = int(voy_dt[:4]), int(voy_dt[5:7])
    voy_q = f"{voy_yr}Q{(voy_mo - 1) // 3 + 1}"
    voy_x = float(qs.index(voy_q))
    ax_c.set_ylim(-20, 740)
    ax_c.axvline(voy_x, color=COL_CORAL, linestyle=":", lw=0.85, alpha=0.8)
    ax_c.text(voy_x + 0.12, 700, f"VOYXACT\n({voy_q})", fontsize=6.0, color=COL_CORAL, va="top")
    ax_c.set_xticks(x_q)
    ax_c.set_xticklabels(qs, rotation=38, ha="right", fontsize=6.1)
    ax_c.set_ylabel("Deduplicated Cases / Quarter")
    ax_c.set_title("Quarterly Surveillance Wave (2024Q3–2026Q3)")
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.0, handlelength=1.1, borderpad=0.25)
    ax_c.grid(True, linestyle=":", alpha=0.35)

    # Panel D: >=2-Drug Polypharmacy DDI Forest Plot (Echo-Deduped) with EXTERNAL BELOW-AXIS LEGEND
    ax_d = fig.add_subplot(gs[1, 1])
    _add_panel_label(ax_d, "D", x=-0.26, y=1.10)
    ddi_picks = [
        (("BELIMUMAB", "SYSTEMIC_STEROID", "herpes_zoster_pure"), "BEL + Steroid: HZ"),
        (("BELIMUMAB", "SYSTEMIC_STEROID", "serious_opportunistic_infection"), "BEL + Steroid: Inf PTs"),
        (("VOCLOSPORIN", "MMF_MYCOPHENOLATE", "serious_opportunistic_infection"), "VOC + MMF: Inf PTs"),
        (("VOCLOSPORIN", "SYSTEMIC_STEROID", "serious_opportunistic_infection"), "VOC + Steroid: Inf PTs"),
        (("ANIFROLUMAB", "SYSTEMIC_STEROID", "serious_opportunistic_infection"), "ANI + Steroid: Inf PTs"),
        (("VOCLOSPORIN", "MMF_MYCOPHENOLATE", "aki_nephrotoxicity"), "VOC + MMF: AKI"),
        (("VOCLOSPORIN", "CYP3A4_INHIBITOR", "aki_nephrotoxicity"), "VOC + CYP3A4i: AKI"),
        (("BELIMUMAB", "LEVOTHYROXINE_NEGCTRL", "arthralgia_headache_negctrl"), "NegCtrl 1: BEL+LT4"),
        (("BELIMUMAB", "VITAMIN_D_NEGCTRL", "herpes_zoster_pure"), "NegCtrl 2: BEL+VitD"),
    ]
    ddi_idx = ddi.set_index(["index_drug", "comed_class", "endpoint_key"])
    y_d = np.arange(len(ddi_picks))
    for i, (key_t, _) in enumerate(ddi_picks):
        r = ddi_idx.loc[key_t]
        is_nc = "Negative_Control" in str(r["test_role"])
        is_sig = float(r["bh_fdr_q"]) < 0.05
        col = COL_SLATE if is_nc else (COL_CORAL if is_sig else COL_BLUE)
        mk = "D" if is_nc else ("o" if is_sig else "s")
        orv, lo, hi = float(r["ddi_or"]), float(r["ddi_ci_low"]), float(r["ddi_ci_high"])
        ax_d.errorbar(orv, i, xerr=[[orv - lo], [hi - orv]], fmt=mk, color=col, markersize=4.0, elinewidth=1.1, capsize=1.6)
    ax_d.axvline(1.0, color="#475569", linestyle="--", lw=0.8)
    ax_d.set_xscale("log")
    ax_d.set_xlim(0.025, 12.0)
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([p[1] for p in ddi_picks], fontsize=6.1)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Polypharmacy DDI OR (95% CI, ≥2 Drugs)")
    ax_d.set_title("Co-Therapy DDI & Negative Controls")
    ax_d.grid(axis="x", linestyle=":", alpha=0.35)

    # External below-axis legend for Panel D shifted to x=0.44 so it stays cleanly centered and >= 6.0 pt
    handles_d = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_CORAL, markersize=5, label="FDR q < 0.05"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=COL_BLUE, markersize=5, label="Exploratory (q ≥ 0.05)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=COL_SLATE, markersize=5, label="Negative Control"),
    ]
    ax_d.legend(handles=handles_d, loc="upper center", bbox_to_anchor=(0.44, -0.26), ncol=3, frameon=False, fontsize=6.0, handletextpad=0.2, columnspacing=0.55)

    out = FIGS / "fig2_faers_sle_ln_igan_safety.png"
    fig.savefig(out, dpi=400)
    plt.close(fig)
    print(f"  Saved {out.name}")


# =============================================================================
# FIGURE 3: 3D PDB Structural Forensics (960-pt SASA, Clashes, CD20 & BAFF Footprints)
# =============================================================================
def build_fig3() -> None:
    sasa = pd.read_csv(RES / "pdb_interface_sasa_summary.csv")
    sup = pd.read_csv(RES / "pdb_superposition_clashes.csv")
    ep = pd.read_csv(RES / "pdb_residue_epitopes.csv")

    fig = plt.figure(figsize=(7.7, 4.95))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.10, 1.05], height_ratios=[1.05, 1.0],
                           left=0.20, right=0.97, top=0.93, bottom=0.12, wspace=0.54, hspace=0.45)

    # Panel A: 960-pt Shrake-Rupley Interface BSA Across All 4 Target Families
    ax_a = fig.add_subplot(gs[0, 0])
    _add_panel_label(ax_a, "A", x=-0.46, y=1.10)
    fam_cols = {"BAFF/APRIL": COL_NAVY, "IFNAR1": COL_CORAL, "CD20": COL_TEAL, "Calcineurin/CypA": COL_PURPLE}
    pick_ifaces = [
        ("3SE3_IFNAR1_IFNa2b", "3SE3 IFNAR1–IFNα2b"),
        ("8ZUK_TRAF3_BAFFR", "8ZUK TRAF3–BAFFR"),
        ("8Y31_IFNAR1_QX006N", "8Y31 IFNAR1–QX006N"),
        ("5Y9J_BAFF_Belimumab", "5Y9J BAFF–Belimumab"),
        ("8ZUJ_BAFF_Pentagon_Flap", "8ZUJ BAFF–BAFF Flap"),
        ("1XU1_APRIL_TACI", "1XU1 APRIL–TACI"),
        ("1XU2_APRIL_BCMA", "1XU2 APRIL–BCMA"),
        ("6Y97_CD20_Obinutuzumab", "6Y97 CD20–Obinutuz. (2:1)"),
        ("6VJA_CD20_Rituximab_Fab1", "6VJA CD20–Rituximab Fab 1"),
        ("3ODI_CypA_Voclosporin_E", "3ODI CypA–Voclosporin E"),
        ("8ZUJ_BAFF_BAFFR", "8ZUJ BAFF–BAFFR"),
        ("3ODL_CypA_Voclosporin_Z", "3ODL CypA–Voclosporin Z"),
    ]
    s_idx = sasa.set_index("interface_id")
    vals = [float(s_idx.loc[k, "bsa_with_glycan_a2"]) for k, _ in pick_ifaces]
    cols = [fam_cols[s_idx.loc[k, "family"]] for k, _ in pick_ifaces]
    y_i = np.arange(len(pick_ifaces))
    ax_a.barh(y_i, vals, height=0.68, color=cols, edgecolor="white", linewidth=0.3)
    for i, v in enumerate(vals):
        ax_a.text(v + 12, i, hu(v, 1), va="center", ha="left", fontsize=6.0, color="#1e293b")
    ax_a.set_yticks(y_i)
    ax_a.set_yticklabels([lbl for _, lbl in pick_ifaces], fontsize=6.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 1260)
    ax_a.set_xlabel("Buried Surface Area (Å², 960-pt SASA)")
    ax_a.set_title("Experimental Interface Footprint Ladder")
    ax_a.grid(axis="x", linestyle=":", alpha=0.35)
    short_fam = {"BAFF/APRIL": "BAFF/APRIL", "IFNAR1": "IFNAR1", "CD20": "CD20", "Calcineurin/CypA": "CypA/CNI"}
    leg_h = [mpatches.Patch(color=c, label=short_fam[k]) for k, c in fam_cols.items()]
    ax_a.legend(handles=leg_h, loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.0, handlelength=0.85, borderpad=0.25)

    # Panel B: 3D Superposition Steric Clashes (<2.5 A) vs Jaccard Epitope Overlap
    ax_b = fig.add_subplot(gs[0, 1])
    _add_panel_label(ax_b, "B", x=-0.34, y=1.10)
    baff1_4zch_id = next(sid for sid in sup["superposition_id"] if str(sid).startswith("5Y9J_Belimumab_onto_4ZCH_BAFF1"))
    sup_picks = [
        ("6Y97_Obinutuzumab_vs_6VJA_Rituximab_on_CD20", "Obinutuz. vs Ritux."),
        ("8Y31_QX006N_onto_3SE3_IFNa2_IFNAR1", "QX006N vs IFNα2b"),
        ("1XU1_TACI_vs_1XU2_BCMA_on_APRIL", "TACI vs BCMA"),
        ("5Y9J_Belimumab_onto_8ZUJ_BAFF_BAFFR", "Belimumab vs BAFFR"),
        ("5Y9J_Belimumab_vs_8ZUJ_Neighbor_Trimer", "Belimumab vs Flap"),
        (baff1_4zch_id, "Belimumab vs APRIL"),
    ]
    sup_idx = sup.set_index("superposition_id")
    y_s = np.arange(len(sup_picks))
    clashes = [int(sup_idx.loc[k, "clashes_lt_2p5a"]) for k, _ in sup_picks]
    s_cols = [fam_cols[sup_idx.loc[k, "family"]] for k, _ in sup_picks]
    ax_b.barh(y_s, clashes, height=0.60, color=s_cols, alpha=0.9)
    for i, (k, _) in enumerate(sup_picks):
        cval = clashes[i]
        jac = sup_idx.loc[k, "jaccard_epitope_overlap"]
        jtxt = f" (J={float(jac):.2f})" if pd.notna(jac) else " (0 clashes)"
        ax_b.text(cval + 14, i, f"{cval}{jtxt}", va="center", ha="left", fontsize=6.0, color="#1e293b")
    ax_b.set_yticks(y_s)
    ax_b.set_yticklabels([lbl for _, lbl in sup_picks], fontsize=6.1)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 1320)
    ax_b.set_xlabel("Distinct Mobile Heavy Atoms < 2.5 Å of Target")
    ax_b.set_title("3D Competitive Blockade & Overlap")
    ax_b.grid(axis="x", linestyle=":", alpha=0.35)

    # Panel C: Type II Obinutuzumab (6Y97) vs Type I Rituximab (6VJA) CD20 ECL2 (142-188) Per-Residue ΔSASA
    ax_c = fig.add_subplot(gs[1, 0])
    _add_panel_label(ax_c, "C", x=-0.46, y=1.10)
    obi_ep = ep[(ep["interface_id"] == "6Y97_CD20_Obinutuzumab") & (ep["side"] == "A")].groupby("uniprot_resnum")["delta_sasa_a2"].sum()
    rtx_ep = ep[(ep["interface_id"] == "6VJA_CD20_Rituximab_Fab1") & (ep["side"] == "A")].groupby("uniprot_resnum")["delta_sasa_a2"].sum()
    cd20_res = [int(r) for r in (set(obi_ep.index) | set(rtx_ep.index)) if pd.notna(r) and 142 <= int(r) <= 188]
    # Keep top 12 ECL2 residues by max delta-SASA for clean readability
    cd20_res = sorted(cd20_res, key=lambda r: max(obi_ep.get(r, 0), rtx_ep.get(r, 0)), reverse=True)[:12]
    cd20_res.sort()
    xc = np.arange(len(cd20_res))
    w = 0.38
    cd20_sup_row = sup_idx.loc["6Y97_Obinutuzumab_vs_6VJA_Rituximab_on_CD20"]
    tilt_obi = float(cd20_sup_row["tilt_obi_deg"])
    tilt_rtx = float(cd20_sup_row["tilt_rtx_deg"])
    ax_c.bar(xc - w / 2, [obi_ep.get(r, 0.0) for r in cd20_res], width=w, color=COL_TEAL, label=f"Obinutuzumab (2:1, {tilt_obi:.1f}° tilt)")
    ax_c.bar(xc + w / 2, [rtx_ep.get(r, 0.0) for r in cd20_res], width=w, color=COL_AMBER, label=f"Rituximab (2:2, {tilt_rtx:.1f}° tilt)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([f"{r}" for r in cd20_res], rotation=40, ha="right", fontsize=6.1)
    ax_c.set_ylim(0, 140)
    ax_c.set_xlabel("CD20 ECL2 Residue (UniProt P11836, 142–188)")
    ax_c.set_ylabel("Buried ΔSASA (Å²)")
    ax_c.set_title("Type II vs Type I Anti-CD20 Epitope Shift")
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.0)
    ax_c.grid(axis="y", linestyle=":", alpha=0.35)

    # Panel D: BAFF (Q9Y275) Per-Residue ΔSASA — Belimumab (5Y9J) vs BAFFR (8ZUJ) Competitive Core
    ax_d = fig.add_subplot(gs[1, 1])
    _add_panel_label(ax_d, "D", x=-0.26, y=1.10)
    bel_ep = ep[(ep["interface_id"] == "5Y9J_BAFF_Belimumab") & (ep["side"] == "A")].groupby("uniprot_resnum")["delta_sasa_a2"].sum()
    bfr_ep = ep[(ep["interface_id"] == "8ZUJ_BAFF_BAFFR") & (ep["side"] == "A")].groupby("uniprot_resnum")["delta_sasa_a2"].sum()
    baff_res = [int(r) for r in (set(bel_ep.index) | set(bfr_ep.index)) if pd.notna(r)]
    baff_res = sorted(baff_res, key=lambda r: max(bel_ep.get(r, 0), bfr_ep.get(r, 0)), reverse=True)[:12]
    baff_res.sort()
    xd = np.arange(len(baff_res))
    baff_jac = float(sup_idx.loc["5Y9J_Belimumab_onto_8ZUJ_BAFF_BAFFR", "jaccard_epitope_overlap"])
    ax_d.bar(xd - w / 2, [bel_ep.get(r, 0.0) for r in baff_res], width=w, color=COL_NAVY, label="Belimumab Fab (5Y9J)")
    ax_d.bar(xd + w / 2, [bfr_ep.get(r, 0.0) for r in baff_res], width=w, color=COL_CORAL, label="BAFFR Receptor (8ZUJ)")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([f"{r}" for r in baff_res], rotation=40, ha="right", fontsize=6.1)
    ax_d.set_ylim(0, 125)
    ax_d.set_xlabel("BAFF Residue (UniProt Q9Y275)")
    ax_d.set_ylabel("Buried ΔSASA (Å²)")
    ax_d.set_title(f"Belimumab vs BAFFR Footprint (J = {baff_jac:.2f})")
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.0)
    ax_d.grid(axis="y", linestyle=":", alpha=0.35)

    out = FIGS / "fig3_pdb_structural_superposition.png"
    fig.savefig(out, dpi=400)
    plt.close(fig)
    print(f"  Saved {out.name}")


# =============================================================================
# FIGURE 4: Oral Small-Molecule Benchmark, Modality Ladder & 6 Enpatoran MMPs
# =============================================================================
def build_fig4() -> None:
    ref = pd.read_csv(RES / "rdkit_reference_compounds.csv")
    lad = pd.read_csv(RES / "modality_biophysical_ladder.csv")
    mmp = pd.read_csv(RES / "rdkit_enpatoran_mmp_hypotheses.csv")

    fig = plt.figure(figsize=(7.7, 4.95))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.98, 1.22], left=0.08, right=0.97, top=0.93, bottom=0.035, hspace=0.50)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.14, 1.0], wspace=0.30)

    # Panel A: Oral SLE/LN/IgAN Clinical Compounds (MW vs TPSA, colored by QED)
    # 3-segment broken MW x-axis resolves close pairs (MMF/Afimetoran, HCQ/Enpatoran, Cyclosporine/Voclosporin)
    # at exact verbatim CSV coordinates with zero marker overlap and zero crossing leader lines.
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=top_gs[0, 0], width_ratios=[2.52, 0.42, 0.68], wspace=0.06)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1], sharey=ax_a1)
    ax_a3 = fig.add_subplot(gs_a[0, 2], sharey=ax_a1)
    _add_panel_label(ax_a1, "A", x=-0.22, y=1.12)

    seg_bounds = [(182, 610), (780, 828), (1192, 1226)]
    axes_a = [ax_a1, ax_a2, ax_a3]
    sc = None
    for ax_s, (xlo, xhi) in zip(axes_a, seg_bounds):
        sub = ref[(ref["mw"] >= xlo) & (ref["mw"] <= xhi)]
        sc_i = ax_s.scatter(
            sub["mw"], sub["tpsa"], c=sub["qed"], cmap="viridis",
            vmin=0.1, vmax=0.95, s=9.5, edgecolors="#0f172a", linewidths=0.40, zorder=6,
        )
        if sc is None:
            sc = sc_i
        ax_s.axhline(140, color=COL_SLATE, linestyle="--", lw=0.75, zorder=2)
        ax_s.set_xlim(xlo, xhi)
        ax_s.set_ylim(0, 344)
        ax_s.grid(True, linestyle=":", alpha=0.35, zorder=0)

    # Ro5/Veber shaded oral zone on Segment 1
    ax_a1.axvline(500, color=COL_SLATE, linestyle="--", lw=0.75, zorder=2)
    ax_a1.fill_between([182, 500], 0, 140, color="#dcfce7", alpha=0.28, zorder=1)
    ax_a1.text(
        192, 332,
        "Ro5/Veber oral zone\n(MW ≤ 500 Da, TPSA ≤ 140 Å²)",
        fontsize=5.6, color="#166534", fontweight="bold", va="top", ha="left",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#f0fdf4", "edgecolor": "#86efac", "linewidth": 0.45, "alpha": 0.94},
        zorder=5,
    )

    # Clean broken-axis styling & diagonal break marks
    ax_a1.spines["right"].set_visible(False)
    ax_a2.spines["left"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    ax_a3.spines["left"].set_visible(False)
    plt.setp(ax_a2.get_yticklabels(), visible=False)
    plt.setp(ax_a3.get_yticklabels(), visible=False)
    ax_a2.tick_params(axis="y", left=False, length=0)
    ax_a3.tick_params(axis="y", left=False, length=0)

    ax_a1.set_xticks([200, 300, 400, 500, 600])
    ax_a2.set_xticks([800])
    ax_a3.set_xticks([1200, 1220])
    for ax_s in axes_a:
        ax_s.tick_params(axis="x", labelsize=5.8)

    d_kw = dict(color="#475569", lw=0.7, clip_on=False)
    for left_ax, right_ax in ((ax_a1, ax_a2), (ax_a2, ax_a3)):
        left_ax.plot((1 - 0.015, 1 + 0.015), (-0.018, 0.018), transform=left_ax.transAxes, **d_kw)
        right_ax.plot((-0.04, 0.04), (-0.018, 0.018), transform=right_ax.transAxes, **d_kw)

    # Explicit per-segment label placements guaranteeing ZERO text/marker/leader collisions
    lbl_pos = {
        "Finerenone": (ax_a1, 368, 182, "center", 0.0),
        "Mycophenolic acid": (ax_a1, 192, 118, "left", 0.0),
        "Enpatoran": (ax_a1, 192, 66, "left", 0.0),
        "Hydroxychloroquine": (ax_a1, 192, 26, "left", 0.0),
        "Iptacopan": (ax_a1, 355, 18, "center", 0.0),
        "Mycophenolate mofetil": (ax_a1, 434, 166, "center", 0.0),
        "Afimetoran": (ax_a1, 495, 42, "right", 0.0),
        "Atrasentan": (ax_a1, 514, 48, "left", 0.0),
        "Sparsentan": (ax_a1, 560, 172, "center", 0.0),
        "Tacrolimus": (ax_a2, 804, 224, "center", 0.0),
        "Cyclosporine": (ax_a3, 1203, 326, "center", 0.0),
        "Voclosporin": (ax_a3, 1224, 232, "right", 0.0),
    }
    short_n = {"Hydroxychloroquine": "HCQ", "Mycophenolate mofetil": "MMF", "Mycophenolic acid": "MPA"}
    for _, r in ref.iterrows():
        nm = r["compound"]
        target_ax, tx, ty, ha_val, rad_val = lbl_pos[nm]
        ap = {"arrowstyle": "-", "color": "#64748b", "lw": 0.45, "shrinkA": 2.5, "shrinkB": 7.5}
        if rad_val != 0.0:
            ap["connectionstyle"] = f"arc3,rad={rad_val}"
        target_ax.annotate(
            short_n.get(nm, nm), (float(r["mw"]), float(r["tpsa"])),
            xytext=(tx, ty), textcoords="data", ha=ha_val, va="center",
            fontsize=5.6, color="#0f172a", fontweight="bold" if nm in {"Enpatoran", "Voclosporin"} else "normal",
            arrowprops=ap, zorder=3,
        )

    ax_a1.set_ylabel("TPSA (Å²)")
    ax_a1.set_xlabel("Molecular Weight (Da, broken axis)", x=0.72)
    ax_a1.set_title(f"Oral SLE / LN / IgAN Chemical Space (n = {len(ref)})", x=0.72)
    cb = fig.colorbar(sc, ax=axes_a, fraction=0.044, pad=0.025)
    cb.set_label("QED", fontsize=6.4)
    cb.ax.tick_params(labelsize=6.0)

    # Panel B: Cross-Modality Biophysical Ladder (log10 MW & CYP3A4 DDI Risk)
    ax_b = fig.add_subplot(top_gs[0, 1])
    _add_panel_label(ax_b, "B", x=-0.16, y=1.12)
    lad_plot = lad[lad["agent"].isin(["Enpatoran", "Iptacopan", "Sparsentan", "Tacrolimus", "Voclosporin", "Atacicept (TRUTAKNA)", "Belimumab (BENLYSTA)", "Anifrolumab (SAPHNELO)", "Obinutuzumab (GAZYVA)", "Sibeprenlimab (VOYXACT)"])].copy()
    lad_plot["log_mw"] = np.log10(lad_plot["mw_da"].astype(float))
    ddi_col_map = {
        "High": COL_CORAL,
        "Low": COL_TEAL,
        "None": COL_NAVY,
        "Moderate": COL_AMBER,
    }
    def _dcol(txt: str) -> str:
        for k, c in ddi_col_map.items():
            if txt.startswith(k):
                return c
        return COL_SLATE
    y_l = np.arange(len(lad_plot))
    ax_b.barh(y_l, lad_plot["log_mw"], height=0.64, color=[_dcol(s) for s in lad_plot["cyp3a4_ddi_risk"]])
    for i, (_, r) in enumerate(lad_plot.iterrows()):
        mw_lbl = f"{r['mw_da']:.0f} Da" if r["mw_da"] < 2000 else f"{r['mw_da']/1000:.0f} kDa"
        ax_b.text(r["log_mw"] + 0.05, i, mw_lbl, va="center", ha="left", fontsize=6.0, color="#1e293b")
    ax_b.set_yticks(y_l)
    ax_b.set_yticklabels([a.split(" (")[0] for a in lad_plot["agent"]], fontsize=6.1)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 6.25)
    ax_b.set_xlabel(r"$\mathrm{log}_{10}$ (Molecular Weight, Da)")
    ax_b.set_title("Modality Ladder & CYP3A4 DDI Risk")
    ax_b.grid(axis="x", linestyle=":", alpha=0.35)
    lh = [
        mpatches.Patch(color=COL_TEAL, label="Low CYP3A4"),
        mpatches.Patch(color=COL_CORAL, label="High CYP3A4"),
        mpatches.Patch(color=COL_NAVY, label="Biologic (No CYP)"),
    ]
    ax_b.legend(handles=lh, loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.0, handlelength=0.85, borderpad=0.25)

    # Panel C: 2x3 Gallery of 6 Deterministically Template-Aligned Enpatoran MMP Hypotheses
    bot_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1], wspace=0.06, hspace=0.36)
    parent_row = mmp[mmp["analog_id"] == "Enpatoran (Parent)"].iloc[0]
    core_tmpl = build_enpatoran_core_template(str(parent_row["canonical_smiles"]))
    mmps = mmp[mmp["analog_id"] != "Enpatoran (Parent)"].reset_index(drop=True)

    title_math_map = {
        "ENP-MMP1": r"ENP-MMP1: Quinoline C2-$\mathbf{CH}_3$",
        "ENP-MMP2": r"ENP-MMP2: Quinoline C2-$\mathbf{OCH}_3$",
        "ENP-MMP3": "ENP-MMP3: Quinoline C3-F",
        "ENP-MMP4": "ENP-MMP4: Quinoline C6-F",
        "ENP-MMP5": r"ENP-MMP5: Quinoline C7-$\mathbf{OCH}_3$",
        "ENP-MMP6": r"ENP-MMP6: Pip (5S)-C5' $\mathbf{CF}_3 \rightarrow \mathbf{CHF}_2$",
    }

    first_ax = None
    for idx, r in mmps.iterrows():
        ax_m = fig.add_subplot(bot_gs[idx // 3, idx % 3])
        if idx == 0:
            first_ax = ax_m
        arr = render_aligned_mmp_png(str(r["canonical_smiles"]), core_tmpl, width=680, height=275, target_aspect=2.25)
        ax_m.imshow(arr)
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_visible(True)
            sp.set_color("#cbd5e1")
            sp.set_linewidth(0.7)
        aid = str(r["analog_id"])
        ax_m.set_title(title_math_map.get(aid, f"{aid}: {r['iupac_edit_locant']}"), fontsize=6.5, fontweight="bold", color=COL_NAVY, pad=2)
        ax_m.set_xlabel(f"MW {hu(r['mw'], 1)} | cLogP {hu(r['clogp'], 2)} | TPSA {hu(r['tpsa'], 1)} | QED {hu(r['qed'], 2)} | Tc {hu(r['tanimoto_to_parent'], 2)}",
                        fontsize=6.0, color="#334155", labelpad=2)
    if first_ax is not None:
        max_pains = int(mmps["pains_alerts"].max())
        max_brenk = int(mmps["brenk_alerts"].max())
        first_ax.text(-0.07, 1.24, f"C   IUPAC-Verified Single-Edit Enpatoran MMP Benchmarks (Unmeasured In-Silico; Ro5/Veber Pass, PAINS={max_pains}, Brenk={max_brenk})",
                      transform=first_ax.transAxes, fontsize=7.6, fontweight="bold", color="#0f172a", va="bottom", ha="left")

    out = FIGS / "fig4_oral_modality_and_mmp_benchmark.png"
    fig.savefig(out, dpi=400)
    plt.close(fig)
    print(f"  Saved {out.name}")


def main() -> None:
    print("[05] Generating 4 print-matched 400-DPI figures (7.7 x 4.95 in) from tracked results/...")
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("[05] All 4 publication figures generated.")


if __name__ == "__main__":
    main()
