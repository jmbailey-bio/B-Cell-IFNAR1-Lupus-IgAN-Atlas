# B-Cell Survival (BAFF/APRIL/CD20), Type I Interferon (IFNAR1), and Calcineurin Blockade in Lupus and IgA Nephropathy

Passed internal AI review (2026-12-08). The public PDF differs from the reviewed PDF only by a DOI band on page one.

[![Verified Reproducible](https://github.com/jmbailey-bio/B-Cell-IFNAR1-Lupus-IgAN-Atlas/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/B-Cell-IFNAR1-Lupus-IgAN-Atlas/actions/workflows/verify.yml)

**Author:** Jacob M. Bailey (Independent Researcher; ORCID [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))  
**Date:** 2026-12-07  
**DOI:** [10.5281/zenodo.24959057](https://doi.org/10.5281/zenodo.24959057)  
**Companion Page:** [https://jmbailey-bio.github.io/papers/sle-igan-baff-april-ifnar1-cd20.html](https://jmbailey-bio.github.io/papers/sle-igan-baff-april-ifnar1-cd20.html)  
**Preprint:** [`B_Cell_IFNAR1_Lupus_IgAN_Atlas_Preprint.pdf`](B_Cell_IFNAR1_Lupus_IgAN_Atlas_Preprint.pdf) | [`B_Cell_IFNAR1_Lupus_IgAN_Atlas_Preprint.md`](B_Cell_IFNAR1_Lupus_IgAN_Atlas_Preprint.md)

## Overview

This repository provides a fully reproducible, live-verified six-modality translational atlas comparing B-cell survival cytokine blockade (BAFF, APRIL), Type II vs Type I CD20 depletion, type I interferon receptor (IFNAR1) antagonism, and calcineurin inhibition across systemic lupus erythematosus (SLE), lupus nephritis (LN), and IgA nephropathy (IgAN).

### Key Empirical Findings
- **Human Genetics & ClinVar (97 single-gene P/LP alleles; 68/68 canonical UniProt verified):** IgAN anchors on *TNFSF13* (APRIL, Open Targets genetic score 0.77) and *TNFRSF13B* (TACI, 0.58), whereas SLE anchors on *TLR7* (0.76); germline loss-of-function variants in *TNFRSF13B* (*n* = 45, including 10 truncating CRD2 alleles), *IFNAR1* (*n* = 26), and *CD19* (*n* = 18) directly anticipate hypogammaglobulinemia and viral susceptibility.
- **Human Tissue Transcriptomics (5 GEO cohorts, 311 strictly deduplicated unique donors):** Cell-composition-adjusted type I interferon activation dominates SLE blood (β = +1.25) and LN glomeruli (β = +1.12, *p* = 1.4 × 10<sup>−5</sup>) and correlates tightly with *TNFSF13B* in SLE blood/PBMCs (*ρ* = 0.76–0.77) but not *TNFSF13*, whereas IgAN glomeruli show lower interferon than LN (*p* = 0.0017) with small, non-significant observed correlations with BAFF (*ρ* = +0.04) and plasma cells (*ρ* = +0.09).
- **9-Quarter FDA FAERS Pharmacovigilance (3,223,606 globally deduplicated unique cases, 2024Q3–2026Q3):** Hypothesis-generating disjoint indication-restricted contrasts with region/reporter Mantel–Haenszel stratification highlight higher herpes zoster reporting on anifrolumab (region MH-OR 1.61), higher depression/suicidality reporting on belimumab (region MH-OR 2.66 vs SLE anifrolumab; 4.55 vs LN voclosporin), hypertension (region MH-OR 10.87) and AKI (reporter MH-OR 3.81) with 0 QT reports on LN voclosporin, infusion/severe-infection PT excess on report-level LN obinutuzumab (zero oncology spillover), and a predominantly non-serious first-wave post-launch reporting profile for sibeprenlimab (*n* = 671; 642 explicitly coding IgAN; 84.5% non-serious / 15.5% serious).
- **3D Structural Forensics (13 RCSB PDB structures, 960-pt Shrake–Rupley SASA):** In static 3D overlays, belimumab (5Y9J) sterically clashes with both BAFFR (178–372 heavy-atom clashes < 2.5 Å across subunits D/E/F) and neighboring BAFF trimers (106–109 clashes on flap-engaged subunits E/F) in the pentagonal 8ZUJ cluster (vs the TRAF3-bound flat hexagonal 8ZUK cluster); obinutuzumab (6Y97) binds CD20 dimers at an upright 17.8° 2:1 centroid Fv tilt vs 47.8° 2:2 for rituximab (6VJA; strict ECL2 Jaccard 0.61); voclosporin E (3ODI) vs Z (3ODL) isomers share 100% CypA pocket overlap with a 1.25 Å exact atom-matched effector-arm shift (0.98 Å nearest-neighbor).
- **Oral Modality & Enpatoran MMP Benchmark:** 12 live PubChem/ChEMBL clinical oral drugs plus 6 programmatically IUPAC-verified, Ro5/Veber-compliant, PAINS=0, Brenk=0 unmeasured in-silico enpatoran hypotheses (QED 0.812–0.925).

## Reproduction

```bash
pip install -r requirements.txt
python3 scripts/01_genomics_and_geo_cohorts.py
python3 scripts/02b_faers_ascii_and_dailymed.py
python3 scripts/03_pdb_bcell_ifnar1_structural_forensics.py
python3 scripts/04_rdkit_sle_igan_small_mol_benchmark.py
python3 scripts/05_generate_figures.py
python3 scripts/06_compose_preprint.py
python3 build_pdf.py
pytest -v
```
