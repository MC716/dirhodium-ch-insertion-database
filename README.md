# Dirhodium(II) C(sp³)–H Insertion Database & NAC MD Benchmark Explorer

**Live interactive website:** https://peng-liu-group.github.io/dirhodium-ch-insertion-database/

Companion interactive web database for the manuscript:

> **Rapid Enantioselectivity Predictions for Conformationally Flexible Dirhodium Tetracarboxylate Catalysts via Molecular Dynamics**  
> Mithun C. Madhusudhanan, Shijia Li, Shengchun Wang, Binh Khanh Mai, Duc Ly, Djamaladdin G. Musaev\*, Huw M. L. Davies\*, and Peng Liu\*

---

## Features

- **Chemical Space Explorer (`343` reactions, `5` clusters, `0` noise):** Interactive zoom/pan map showing the exact multi-scale Morgan fingerprint `t-SNE + HDBSCAN` clustering (`sil = 0.667`), cosine `UMAP` spread display (`sil = 0.528`), and standalone cosine `UMAP` (`sil = 0.626`). Toggle color modes (`Cluster C1–C5`, `e.e.`, `Temperature`, `Yield`), `R1–R13` benchmark rings, and cosine medoids (`M1–M5`), and click any point to inspect all four reaction components rendered with ACS-style RDKit 2D SVGs.
- **Browse All 343 Reactions:** Full-text search, cluster/catalyst/solvent dropdowns, `|e.e.|` slider, temperature range filters, `R1–R13` / medoid toggles, paginated 2D structure card grid and sortable table views, detail modal with one-click `SMILES`/`InChI` copy, and filtered CSV export (`33` catalyst ligands, `51` carbenes, `131` distinct substrates by formula/connectivity, `11` solvent systems including `DCM/20% HFIP`).
- **NAC MD / MM-GBSA Benchmark (`R1–R13`):** Interactive parity plot and `50 → 1,000 ns` convergence plot with live switches for solvation (`implicit` vs. `aqueous`), GB model (`igb = 2, 5, 8`), and trajectory length, plus the full `ΔΔE_MM`, `ΔΔG_solv`, `ΔΔG*`, and `ΔΔG‡_exp` decomposition table (highlighting **R7**, *n*-BuOMe / **Rh-13**, where continuum DCM solvation restores the observed selectivity).
- **Analytics & 29-DOI Literature Directory:** Interactive histograms (`|e.e.|`, temperature), top-12 catalysts (click bar to filter), cluster/solvent breakdown, and the complete 29-publication DOI table.
- **Zero-CDN & Permanently Archived:** The entire site (`index.html`, ~2.2 MB) embeds all 343 reactions, 219 deduplicated RDKit 2D SVG depictions, and benchmark tables inline with zero external network dependencies. A permanent snapshot of `index.html`, `build_site.py`, and all source datasets is deposited on Zenodo (`06_web_explorer/`).

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `index.html` | Self-contained, zero-CDN interactive web application served via GitHub Pages |
| `build_site.py` | Reproducible Python generator (`rdkit`, `pandas`, `numpy`, `openpyxl`, `scikit-learn`, `scipy`) |
| `data/Dirhodium_C-Hinsertion_database_343.xlsx` | Curated 343-reaction literature dataset (29 unique DOIs; `R1–R13` tagged; experimental temperatures) |
| `data/MMGBSA_implicit_50_to_1000ns.xlsx` | Implicit-solvent & aqueous MM/GBSA benchmark data (`igb = 2, 8`; `50–1,000 ns`) |
| `data/MMGBSA_implicit_1000ns_igb5.csv` | Implicit-solvent MM/GBSA benchmark data (`igb = 5`; `1,000 ns`) |
| `data/all_variants_data.csv` | Verified 2D embedding coordinates, cluster assignments, and medoid flags |
| `.nojekyll` | Instructs GitHub Pages to serve static files directly |

---

## Rebuilding Locally

```bash
pip install rdkit numpy pandas openpyxl scikit-learn scipy
python build_site.py
```

Optional CLI overrides: `--db`, `--gbsa-xlsx`, `--gbsa-igb5`, `--embedding-csv`, and `--out`.

---

## License & Attribution

- **Website & Code (`index.html`, `build_site.py`):** Released under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Curated Reaction & Benchmark Data (`data/`):** Released under **CC BY 4.0**.
- **2D Structure Depictions:** Generated using **RDKit** (BSD 3-Clause License, https://www.rdkit.org).
