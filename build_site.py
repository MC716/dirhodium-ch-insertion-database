# -*- coding: utf-8 -*-
"""
Build a standalone, zero-CDN, publication-grade interactive website for the
343-reaction dirhodium(II) C(sp3)-H insertion database and R1-R13 NAC MD /
MM-GBSA benchmark (companion interactive database explorer).
"""

import argparse
import json
import math
import os
import random
import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import openpyxl

random.seed(42)
np.random.seed(42)
warnings.filterwarnings("ignore")

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, inchi, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from sklearn.metrics import silhouette_score
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")
rdDepictor.SetPreferCoordGen(True)

# ── Paths (portable relative defaults with CLI overrides) ─────────────────────
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(OUT_DIR, "data")

_parser = argparse.ArgumentParser(description="Build standalone Dirhodium(II) C-H insertion database explorer.")
_parser.add_argument("--db", default=os.path.join(DATA_DIR, "Dirhodium_C-Hinsertion_database_343.xlsx"), help="Path to Dirhodium_C-Hinsertion_database_343.xlsx")
_parser.add_argument("--gbsa-xlsx", default=os.path.join(DATA_DIR, "MMGBSA_implicit_50_to_1000ns.xlsx"), help="Path to MMGBSA_implicit_50_to_1000ns.xlsx")
_parser.add_argument("--gbsa-igb5", default=os.path.join(DATA_DIR, "MMGBSA_implicit_1000ns_igb5.csv"), help="Path to MMGBSA_implicit_1000ns_igb5.csv")
_parser.add_argument("--embedding-csv", default=os.path.join(DATA_DIR, "all_variants_data.csv"), help="Path to all_variants_data.csv")
_parser.add_argument("--out", default=os.path.join(OUT_DIR, "index.html"), help="Output HTML path")
_args = _parser.parse_args()

OUT_HTML = _args.out
DB_343 = _args.db
GBSA_XLSX = _args.gbsa_xlsx
GBSA_IGB5 = _args.gbsa_igb5
FIG6_EMB = _args.embedding_csv

R_GAS = 1.98720425864083e-3  # kcal mol-1 K-1

CLUSTER_META = {
    1: {"name": "Cluster 1", "desc": "Prolinates / DOSP / TBSP", "color": "#4878CF"},
    2: {"name": "Cluster 2", "desc": "Triarylcyclopropanecarboxylate (TPCP)", "color": "#6ACC65"},
    3: {"name": "Cluster 3", "desc": "Phthalimido / TPPTTL (TCE / ketone)", "color": "#D65F5F"},
    4: {"name": "Cluster 4", "desc": "Adamantyl / TCPTAD / TCPAD", "color": "#B47CC7"},
    5: {"name": "Cluster 5", "desc": "PTAD / TPPTTL (non-TCE / diaryl)", "color": "#C4AD66"},
}

def mol_to_responsive_svg(mol, width=260, height=175):
    """Render clean ACS-1996-style responsive SVG (no fixed width/height)."""
    m = Chem.Mol(mol)
    try:
        rdDepictor.Compute2DCoords(m)
    except Exception:
        pass
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 1.6
    opts.padding = 0.08
    opts.clearBackground = True
    opts.minFontSize = 9
    opts.maxFontSize = 14
    try:
        opts.useBWAtomPalette()
        # restore subtle heteroatom CPK colors for clarity
        opts.updateAtomPalette({
            6: (0.08, 0.09, 0.12),
            7: (0.12, 0.36, 0.78),
            8: (0.78, 0.14, 0.14),
            9: (0.10, 0.56, 0.36),
            14: (0.58, 0.44, 0.24),
            15: (0.85, 0.42, 0.08),
            16: (0.74, 0.58, 0.06),
            17: (0.09, 0.55, 0.20),
            35: (0.58, 0.14, 0.14),
            53: (0.42, 0.10, 0.56),
        })
    except Exception:
        pass
    drawer.DrawMolecule(m)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    # Clean header/XML declaration and remove fixed width/height attrs
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    svg = re.sub(r"(<svg[^>]*?)\swidth=['\"][^'\"]*['\"]", r"\1", svg, count=1)
    svg = re.sub(r"(<svg[^>]*?)\sheight=['\"][^'\"]*['\"]", r"\1", svg, count=1)
    # Remove redundant white rect background slightly or keep crisp white inside well
    svg = re.sub(r">\s+<", "><", svg).strip()
    return svg

# ── 1. Load & featurize 343 reactions ─────────────────────────────────────────
print("Loading DB343:", DB_343)
df = pd.read_excel(DB_343, sheet_name="Sheet1")
df["doi_ff"] = df["doi"].ffill().astype(str).str.strip()
inchi_cols = ["Catalyst-Ligand(InchI)", "Carbene (InchI)", "Substrate(InchI)", "Solvent(InchI)"]

def get_fp(smiles, radius, nBits):
    mol = Chem.MolFromSmiles(smiles)
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits) if mol else None

r1_list, r2_list = [], []
svg_map = {}
smi_to_svg_key = {}
mol_info = {}  # smi -> (formula, mw)
reactions = []

def register_mol(mol, smi):
    if smi not in smi_to_svg_key:
        key = f"m{len(smi_to_svg_key)}"
        smi_to_svg_key[smi] = key
        svg_map[key] = mol_to_responsive_svg(mol)
        mol_info[smi] = (
            rdMolDescriptors.CalcMolFormula(mol),
            round(float(Descriptors.MolWt(mol)), 1),
        )
    return smi_to_svg_key[smi], mol_info[smi][0], mol_info[smi][1]

for i, row in df.iterrows():
    inchis = [str(row[c]).strip() if pd.notna(row[c]) else "" for c in inchi_cols]
    mols = [inchi.MolFromInchi(x) if x else None for x in inchis]
    assert all(mols), f"Failed InChI parse on Excel row {i+2}"
    smis = [Chem.MolToSmiles(m, canonical=True) for m in mols]

    keys_meta = [register_mol(m, s) for m, s in zip(mols, smis)]
    ee = float(row["e.e."])
    y_val = float(row["Yield"]) if pd.notna(row["Yield"]) else None
    t_c = float(row["Temperature (°C)"])
    ee_clip = min(abs(ee), 99.5)
    er = (100.0 + ee_clip) / (100.0 - ee_clip)
    ddg_abs = R_GAS * (t_c + 273.15) * math.log(er)
    rid_raw = row["Reaction_ID"]
    rid = str(rid_raw).strip() if pd.notna(rid_raw) and str(rid_raw).strip().startswith("R") else ""

    reactions.append({
        "id": int(i),
        "row": int(i + 2),
        "rid": rid,
        "doi": row["doi_ff"],
        "cat": str(row["Catalyst"]).strip(),
        "enant": str(row["Catalyst enantiomer"]).strip() if pd.notna(row["Catalyst enantiomer"]) else "",
        "solv": str(row["Solvent"]).strip(),
        "yield": round(y_val, 1) if y_val is not None else None,
        "ee": round(ee, 1),
        "ee_abs": round(abs(ee), 1),
        "temp": int(round(t_c)) if t_c.is_integer() else round(t_c, 1),
        "ddg": round(ddg_abs, 2),
        "smi": smis,
        "inchi": inchis,
        "svg": [km[0] for km in keys_meta],
        "form": [km[1] for km in keys_meta],
        "mw": [km[2] for km in keys_meta],
    })

print(f"Loaded {len(reactions)} reactions | {len(svg_map)} unique SVGs")

# ── 2. Load verified Fig. 6a / S25 embedding & clusters (exact 5/5 solution) ──
print("Loading verified embedding CSV:", FIG6_EMB)
df_emb = pd.read_csv(FIG6_EMB).sort_values("Original_Index").reset_index(drop=True)
assert len(df_emb) == 343, f"Expected 343 rows in embedding CSV, got {len(df_emb)}"
assert list(df_emb["Original_Index"]) == list(range(343)), "Original_Index mismatch!"

labels_disp = df_emb["HDBSCAN_Cluster_tSNE"].astype(int).to_numpy()
assert sorted(set(labels_disp)) == [1, 2, 3, 4, 5], f"Unexpected clusters: {set(labels_disp)}"
X_tsne_clust = df_emb[["X1_tsne_clust", "X2_tsne_clust"]].to_numpy(dtype=float)
X_disp = df_emb[["X1_disp", "X2_disp"]].to_numpy(dtype=float)
X_umap = df_emb[["X1_umap", "X2_umap"]].to_numpy(dtype=float)

sil_clust = float(silhouette_score(X_tsne_clust, labels_disp, metric="euclidean"))
sil_disp = float(silhouette_score(X_disp, labels_disp, metric="euclidean"))
sil_umap = float(silhouette_score(X_umap, labels_disp, metric="euclidean"))
print(f"Silhouettes | clust={sil_clust:.3f} | spread={sil_disp:.3f} | umap={sil_umap:.3f}")

for i, rx in enumerate(reactions):
    cid = int(labels_disp[i])
    is_med = bool(df_emb.loc[i, "Is_Medoid_tSNE"])
    rx["cl"] = cid
    rx["med"] = f"M{cid}" if is_med else ""
    rx["xd"] = round(float(X_disp[i, 0]), 3)
    rx["yd"] = round(float(X_disp[i, 1]), 3)
    rx["xt"] = round(float(X_tsne_clust[i, 0]), 3)
    rx["yt"] = round(float(X_tsne_clust[i, 1]), 3)
    rx["xu"] = round(float(X_umap[i, 0]), 3)
    rx["yu"] = round(float(X_umap[i, 1]), 3)

# ── 3. Extract complete R1-R13 MM/GBSA benchmark matrix ───────────────────────
wb_g = openpyxl.load_workbook(GBSA_XLSX, data_only=True)
ws_g = wb_g["ddG_1000ns"]
r_meta = []
for r in range(6, 19):
    rid = str(ws_g.cell(r, 1).value).strip()
    sys_re = str(ws_g.cell(r, 3).value).strip()
    sys_si = str(ws_g.cell(r, 4).value).strip()
    solv_imp = str(ws_g.cell(r, 5).value).strip()
    ddg_exp = float(ws_g.cell(r, 6).value)
    match_idx = next(rx["id"] for rx in reactions if rx["rid"] == rid)
    r_meta.append({
        "rid": rid,
        "rxn_id": match_idx,
        "label": str(ws_g.cell(r, 2).value).strip(),
        "sys_re": sys_re,
        "sys_si": sys_si,
        "solv_imp": solv_imp,
        "ddg_exp": round(ddg_exp, 2),
        "temp": reactions[match_idx]["temp"],
        "ee": reactions[match_idx]["ee"],
        "cat": reactions[match_idx]["cat"],
    })

df_imp = pd.read_excel(GBSA_XLSX, sheet_name="raw_implicit")
df_wat = pd.read_excel(GBSA_XLSX, sheet_name="raw_water")
df_igb5 = pd.read_csv(GBSA_IGB5)

def calc_stats(xs, ys):
    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    r_val = float(np.corrcoef(x, y)[0, 1])
    r2 = r_val * r_val
    mae = float(np.mean(np.abs(x - y)))
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    rho = float(spearmanr(x, y).statistic)
    signs = int(np.sum(np.sign(x) == np.sign(y)))
    return {
        "r2": round(r2, 4), "slope": round(float(slope), 4),
        "intercept": round(float(intercept), 4),
        "mae": round(mae, 3), "rmse": round(rmse, 3),
        "rho": round(rho, 4), "signs": signs, "n": len(x),
    }

benchmark_matrix = {"implicit": {}, "water": {}}
timepoints = ["50ns", "100ns", "250ns", "500ns", "1000ns"]

for env, df_src in [("implicit", df_imp), ("water", df_wat)]:
    for igb in ["igb2", "igb8"]:
        benchmark_matrix[env][igb] = {}
        for tp in timepoints:
            sub = df_src[(df_src["tp"] == tp) & (df_src["igb"] == igb)].set_index("system")
            rows = []
            for rm in r_meta:
                re_r = sub.loc[rm["sys_re"]]
                si_r = sub.loc[rm["sys_si"]]
                ddE = float(si_r["dE_MM"] - re_r["dE_MM"])
                ddS = float(si_r["dG_solv"] - re_r["dG_solv"])
                ddG = float(si_r["dG_total"] - re_r["dG_total"])
                rows.append({
                    "rid": rm["rid"],
                    "ddE_MM": round(ddE, 2),
                    "ddG_solv": round(ddS, 2),
                    "ddG": round(ddG, 2),
                })
            stats = calc_stats([r["ddG"] for r in rows], [rm["ddg_exp"] for rm in r_meta])
            benchmark_matrix[env][igb][tp] = {"rows": rows, "stats": stats}

# Add igb5 at 1000ns (implicit)
sub5 = df_igb5.set_index("system")
rows5 = []
for rm in r_meta:
    re_r = sub5.loc[rm["sys_re"]]
    si_r = sub5.loc[rm["sys_si"]]
    rows5.append({
        "rid": rm["rid"],
        "ddE_MM": round(float(si_r["dE_MM"] - re_r["dE_MM"]), 2),
        "ddG_solv": round(float(si_r["dG_solv"] - re_r["dG_solv"]), 2),
        "ddG": round(float(si_r["dG_total"] - re_r["dG_total"]), 2),
    })
stats5 = calc_stats([r["ddG"] for r in rows5], [rm["ddg_exp"] for rm in r_meta])
benchmark_matrix["implicit"]["igb5"] = {"1000ns": {"rows": rows5, "stats": stats5}}

# Strict benchmark sanity assertions
chk2 = benchmark_matrix["implicit"]["igb2"]["1000ns"]
r7_chk = next(x for x in chk2["rows"] if x["rid"] == "R7")
print(f"Benchmark check (implicit igb2 1000ns): R2={chk2['stats']['r2']:.3f}, MAE={chk2['stats']['mae']:.2f}, rho={chk2['stats']['rho']:.2f}, signs={chk2['stats']['signs']}/13")
print(f"R7 check (implicit igb2 1000ns): ddE_MM={r7_chk['ddE_MM']}, ddG_solv={r7_chk['ddG_solv']}, ddG={r7_chk['ddG']}")
assert abs(chk2["stats"]["r2"] - 0.77) < 0.02, f"Unexpected R2: {chk2['stats']['r2']}"
assert chk2["stats"]["signs"] == 13, f"Expected 13/13 signs, got {chk2['stats']['signs']}"
assert abs(r7_chk["ddE_MM"] - 0.72) < 0.05 and abs(r7_chk["ddG_solv"] - (-1.83)) < 0.05, f"Unexpected R7: {r7_chk}"

# ── 4. Assemble literature table (29 unique DOIs) ─────────────────────────────
lit_rows = []
for doi, grp in df.groupby("doi_ff", sort=False):
    ids = grp.index.tolist()
    temps = sorted(set(reactions[k]["temp"] for k in ids))
    ees = [reactions[k]["ee_abs"] for k in ids]
    cats = sorted(set(reactions[k]["cat"] for k in ids))
    rids = sorted([reactions[k]["rid"] for k in ids if reactions[k]["rid"]], key=lambda s: int(s[1:]))
    lit_rows.append({
        "doi": doi,
        "n": len(ids),
        "cats": cats,
        "t_min": min(temps),
        "t_max": max(temps),
        "ee_min": round(min(ees), 1),
        "ee_max": round(max(ees), 1),
        "rids": rids,
        "clusters": sorted(set(reactions[k]["cl"] for k in ids)),
    })
assert len(lit_rows) == 29

# Summary metrics (matching Excel Summary sheet formula+connectivity & HFIP rules)
def _inchi_fc(s):
    s = str(s).strip()
    idx = s.find("/h")
    return s[:idx] if idx != -1 else s

unique_lig = len(set(_inchi_fc(rx["inchi"][0]) for rx in reactions))
unique_carb = len(set(_inchi_fc(rx["inchi"][1]) for rx in reactions))
unique_sub = len(set(_inchi_fc(rx["inchi"][2]) for rx in reactions))
unique_solv = len(set(rx["inchi"][3].strip() + ("|hfip" if "hfip" in rx["solv"].lower() else "") for rx in reactions))
assert (unique_lig, unique_carb, unique_sub, unique_solv) == (33, 51, 131, 11), (unique_lig, unique_carb, unique_sub, unique_solv)
cluster_counts = {str(c): int(np.sum(labels_disp == c)) for c in range(1, 6)}
cluster_rids = {
    str(c): sorted([rx["rid"] for rx in reactions if rx["cl"] == c and rx["rid"]], key=lambda s: int(s[1:]))
    for c in range(1, 6)
}

payload = {
    "meta": {
        "n_reactions": len(reactions),
        "n_dois": len(lit_rows),
        "n_ligands": unique_lig,
        "n_carbenes": unique_carb,
        "n_substrates": unique_sub,
        "n_solvents": unique_solv,
        "t_min": min(rx["temp"] for rx in reactions),
        "t_max": max(rx["temp"] for rx in reactions),
        "sil_clust": round(sil_clust, 3),
        "sil_disp": round(sil_disp, 3),
        "sil_umap": round(sil_umap, 3),
        "cluster_meta": CLUSTER_META,
        "cluster_counts": cluster_counts,
        "cluster_rids": cluster_rids,
    },
    "reactions": reactions,
    "svgs": svg_map,
    "r_meta": r_meta,
    "benchmark": benchmark_matrix,
    "literature": lit_rows,
}

# Compact JSON embedding (escape </script> safely)
json_str = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
print(f"Embedded JSON payload size: {len(json_str)/1024:.1f} KB")

# ── 5. Zero-CDN HTML/CSS/JS template ──────────────────────────────────────────
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Dirhodium(II) C–H Insertion Database &amp; NAC MD Benchmark Explorer</title>
<style>
  :root {
    --bg: #F7F6F2;
    --bg-elev: #FFFFFF;
    --bg-subtle: #EFECE5;
    --border: #DFDBD2;
    --border-strong: #C9C3B6;
    --ink: #141923;
    --ink-muted: #525B6B;
    --ink-soft: #7A8291;
    --accent: #2C5EA8;
    --accent-soft: #EBF1FA;
    --ok: #1E7E4E;
    --ok-soft: #E8F5EE;
    --warn: #9E5A14;
    --warn-soft: #FDF3E7;
    --bad: #B33B3B;
    --bad-soft: #FCECEC;
    --shadow-sm: 0 1px 2px rgba(20, 25, 35, 0.05);
    --shadow-md: 0 8px 24px rgba(20, 25, 35, 0.09);
    --radius: 10px;
    --serif: Georgia, "Times New Roman", "Palatino Linotype", serif;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    --mono: ui-monospace, SFMono-Regular, "Cascadia Mono", Consolas, monospace;
    --c1: #4878CF;
    --c2: #6ACC65;
    --c3: #D65F5F;
    --c4: #B47CC7;
    --c5: #C4AD66;
    --grid-line: #E8E5DC;
    --quad-bg: rgba(72, 120, 207, 0.075);
  }
  [data-theme="dark"] {
    --bg: #0F131A;
    --bg-elev: #171D26;
    --bg-subtle: #202836;
    --border: #2C3647;
    --border-strong: #3E4B61;
    --ink: #ECF0F6;
    --ink-muted: #A9B4C6;
    --ink-soft: #7E8BA0;
    --accent: #689CE8;
    --accent-soft: rgba(104, 156, 232, 0.14);
    --ok: #4EC286;
    --ok-soft: rgba(78, 194, 134, 0.14);
    --warn: #E5A256;
    --warn-soft: rgba(229, 162, 86, 0.14);
    --bad: #E37878;
    --bad-soft: rgba(227, 120, 120, 0.14);
    --shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.3);
    --shadow-md: 0 12px 32px rgba(0, 0, 0, 0.45);
    --grid-line: #273142;
    --quad-bg: rgba(104, 156, 232, 0.10);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg); color: var(--ink);
    font-family: var(--sans); font-size: 13.5px; line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  button, select, input {
    font-family: inherit; font-size: inherit; color: var(--ink);
  }
  .tabular { font-variant-numeric: tabular-nums; }

  /* ── Masthead ── */
  .masthead {
    background: var(--bg-elev);
    border-bottom: 1px solid var(--border);
    position: sticky; top: 0; z-index: 40;
    box-shadow: var(--shadow-sm);
  }
  .masthead-inner {
    max-width: 1420px; margin: 0 auto;
    padding: 14px 24px 0;
  }
  .top-row {
    display: flex; align-items: flex-start; justify-content: space-between;
    gap: 16px; flex-wrap: wrap;
  }
  .eyebrow {
    font-size: 10.5px; font-weight: 700; letter-spacing: 0.11em;
    text-transform: uppercase; color: var(--accent);
    display: flex; align-items: center; gap: 8px; margin-bottom: 3px;
  }
  .eyebrow-dot {
    width: 6px; height: 6px; border-radius: 50%; background: var(--accent); display: inline-block;
  }
  h1.title {
    margin: 0; font-family: var(--serif); font-size: 21px; font-weight: 700;
    letter-spacing: -0.015em; line-height: 1.2; color: var(--ink);
  }
  .subtitle {
    margin: 3px 0 0; font-size: 12px; color: var(--ink-muted);
  }
  .header-actions {
    display: flex; align-items: center; gap: 8px; flex-shrink: 0; padding-top: 2px;
  }
  .btn {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 12px; border-radius: 7px; font-size: 12px; font-weight: 600;
    border: 1px solid var(--border-strong); background: var(--bg-elev);
    color: var(--ink); cursor: pointer; transition: all 0.14s ease;
    white-space: nowrap;
  }
  .btn:hover { background: var(--bg-subtle); border-color: var(--ink-soft); }
  .btn-primary {
    background: var(--accent); color: #FFFFFF; border-color: var(--accent);
  }
  .btn-primary:hover { filter: brightness(0.93); background: var(--accent); border-color: var(--accent); }
  .btn-sm { padding: 4px 9px; font-size: 11.5px; border-radius: 6px; }
  .btn-ghost { border-color: transparent; background: transparent; color: var(--ink-muted); }
  .btn-ghost:hover { background: var(--bg-subtle); color: var(--ink); }

  /* ── Tabs ── */
  .tabs {
    display: flex; gap: 4px; margin-top: 12px; overflow-x: auto;
    scrollbar-width: none;
  }
  .tabs::-webkit-scrollbar { display: none; }
  .tab-btn {
    padding: 9px 14px 10px; border: none; background: transparent;
    color: var(--ink-muted); font-size: 12.5px; font-weight: 600;
    cursor: pointer; border-bottom: 2.5px solid transparent;
    white-space: nowrap; transition: color 0.14s, border-color 0.14s;
    display: inline-flex; align-items: center; gap: 6px;
  }
  .tab-btn:hover { color: var(--ink); }
  .tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }
  .tab-count {
    font-size: 10.5px; padding: 1px 6px; border-radius: 99px;
    background: var(--bg-subtle); color: var(--ink-muted); font-weight: 700;
  }
  .tab-btn.active .tab-count { background: var(--accent-soft); color: var(--accent); }

  /* ── Main container & KPIs ── */
  .wrap { max-width: 1420px; margin: 0 auto; padding: 18px 24px 48px; }
  .kpi-strip {
    display: grid; grid-template-columns: repeat(7, minmax(0, 1fr));
    gap: 10px; margin-bottom: 18px;
  }
  @media (max-width: 1120px) { .kpi-strip { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
  @media (max-width: 640px)  { .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .kpi {
    background: var(--bg-elev); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 10px 13px; box-shadow: var(--shadow-sm);
  }
  .kpi-val {
    font-family: var(--serif); font-size: 19px; font-weight: 700;
    color: var(--ink); line-height: 1.15; font-variant-numeric: tabular-nums;
  }
  .kpi-val.accent { color: var(--accent); }
  .kpi-lbl {
    font-size: 10.5px; font-weight: 600; color: var(--ink-soft);
    text-transform: uppercase; letter-spacing: 0.05em; margin-top: 2px;
  }
  .kpi-sub { font-size: 10.5px; color: var(--ink-muted); margin-top: 1px; }

  .tab-panel { display: none; }
  .tab-panel.active { display: block; animation: fadeIn 0.16s ease; }
  @keyframes fadeIn { from { opacity: 0.3; transform: translateY(3px); } to { opacity: 1; transform: none; } }

  /* ── Card / Surface ── */
  .card {
    background: var(--bg-elev); border: 1px solid var(--border);
    border-radius: var(--radius); box-shadow: var(--shadow-sm);
  }
  .card-head {
    padding: 12px 16px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    gap: 10px; flex-wrap: wrap;
  }
  .card-title {
    margin: 0; font-family: var(--serif); font-size: 15px; font-weight: 700; color: var(--ink);
  }
  .card-sub { font-size: 11.5px; color: var(--ink-muted); margin-top: 1px; }
  .card-body { padding: 14px 16px; }

  /* ── Chemical Space Layout ── */
  .space-grid {
    display: grid; grid-template-columns: minmax(0, 1.48fr) minmax(350px, 1fr);
    gap: 16px; align-items: start;
  }
  @media (max-width: 1040px) { .space-grid { grid-template-columns: 1fr; } }
  .ctrl-row {
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    padding: 10px 14px; border-bottom: 1px solid var(--border);
    background: var(--bg-subtle); font-size: 12px;
  }
  .ctrl-group { display: inline-flex; align-items: center; gap: 5px; }
  .ctrl-label { font-size: 11px; font-weight: 700; color: var(--ink-soft); text-transform: uppercase; letter-spacing: 0.04em; }
  select, input[type="text"], input[type="number"] {
    padding: 4px 8px; border-radius: 6px; border: 1px solid var(--border-strong);
    background: var(--bg-elev); color: var(--ink); font-size: 12px;
  }
  select:focus, input:focus { outline: 2px solid var(--accent-soft); border-color: var(--accent); }
  .plot-stage {
    position: relative; padding: 10px 12px 6px; user-select: none;
  }
  .plot-stage svg {
    width: 100%; height: auto; display: block;
    max-height: 540px; cursor: grab;
  }
  .plot-stage svg:active { cursor: grabbing; }
  .zoom-bar {
    position: absolute; top: 18px; right: 20px;
    display: flex; gap: 4px; background: var(--bg-elev);
    border: 1px solid var(--border); border-radius: 7px; padding: 3px;
    box-shadow: var(--shadow-sm);
  }
  .legend-pills {
    display: flex; gap: 6px; flex-wrap: wrap; padding: 10px 14px 12px;
    border-top: 1px solid var(--border);
  }
  .cl-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 99px; font-size: 11.5px; font-weight: 600;
    border: 1px solid var(--border); background: var(--bg-elev); color: var(--ink);
    cursor: pointer; transition: all 0.14s;
  }
  .cl-pill:hover { border-color: var(--ink-soft); }
  .cl-pill.dim { opacity: 0.4; }
  .cl-pill.active { border-color: var(--ink); box-shadow: 0 0 0 1px var(--ink) inset; }
  .cl-swatch { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
  .colorbar-wrap {
    display: flex; align-items: center; gap: 8px; padding: 0 14px 12px;
    font-size: 11px; color: var(--ink-muted);
  }
  .colorbar-bar { height: 10px; flex: 1; max-width: 240px; border-radius: 4px; border: 1px solid var(--border); }

  /* ── Structure Wells (always crisp white for ACS 1996 legibility) ── */
  .chem-svg-well {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 5px;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden;
  }
  .chem-svg-well svg {
    width: 100%; height: 100%; max-height: 132px; display: block;
  }
  .mol-grid-2 {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
  }
  .mol-box-lbl {
    font-size: 10px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.05em; color: var(--ink-soft); margin-bottom: 3px;
    display: flex; justify-content: space-between; align-items: center;
  }
  .mol-box-meta {
    font-size: 10.5px; color: var(--ink-muted); margin-top: 3px;
    display: flex; justify-content: space-between; align-items: center; gap: 4px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .copy-mini {
    border: none; background: transparent; color: var(--accent);
    font-size: 10px; font-weight: 700; cursor: pointer; padding: 0 2px;
  }
  .copy-mini:hover { text-decoration: underline; }

  /* ── Inspector ── */
  .inspector-head {
    display: flex; align-items: flex-start; justify-content: space-between; gap: 10px;
  }
  .badge {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 2px 7px; border-radius: 5px; font-size: 10.5px; font-weight: 700;
    letter-spacing: 0.02em; white-space: nowrap;
  }
  .badge-r { background: #141923; color: #FFFFFF; }
  [data-theme="dark"] .badge-r { background: #ECF0F6; color: #141923; }
  .badge-med { background: var(--warn-soft); color: var(--warn); border: 1px solid rgba(158, 90, 20, 0.25); }
  .badge-cl { color: #FFFFFF; }
  .stat-row-4 {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px;
    margin: 12px 0;
  }
  .mini-stat {
    background: var(--bg-subtle); border-radius: 7px; padding: 7px 8px;
    text-align: center;
  }
  .mini-stat-v { font-size: 14px; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--ink); }
  .mini-stat-k { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-soft); font-weight: 700; }
  .bmk-callout {
    margin-top: 12px; padding: 10px 12px; border-radius: 8px;
    background: var(--accent-soft); border: 1px solid rgba(44, 94, 168, 0.22);
    font-size: 12px;
  }
  .bmk-callout-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-top: 6px;
    text-align: center;
  }
  .bmk-callout-grid .v { font-weight: 700; font-size: 13px; font-variant-numeric: tabular-nums; }
  .bmk-callout-grid .k { font-size: 9.5px; color: var(--ink-muted); }

  /* ── Filter Bar & Browse Grid ── */
  .filter-bar {
    padding: 12px 14px; display: flex; flex-wrap: wrap; gap: 9px;
    align-items: flex-end; border-bottom: 1px solid var(--border);
    background: var(--bg-subtle); border-radius: var(--radius) var(--radius) 0 0;
  }
  .filter-field { display: flex; flex-direction: column; gap: 3px; }
  .filter-field label {
    font-size: 10px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.04em; color: var(--ink-soft);
  }
  .toggle-check {
    display: inline-flex; align-items: center; gap: 5px; font-size: 12px;
    font-weight: 600; cursor: pointer; padding: 4px 8px; border-radius: 6px;
    background: var(--bg-elev); border: 1px solid var(--border-strong);
    height: 29px;
  }
  .rxn-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(295px, 1fr));
    gap: 12px; padding: 14px;
  }
  .rxn-card {
    background: var(--bg-elev); border: 1px solid var(--border);
    border-radius: 9px; overflow: hidden; cursor: pointer;
    transition: transform 0.14s, box-shadow 0.14s, border-color 0.14s;
    display: flex; flex-direction: column;
  }
  .rxn-card:hover { transform: translateY(-2px); box-shadow: var(--shadow-md); border-color: var(--border-strong); }
  .rxn-card-bar { height: 4px; width: 100%; }
  .rxn-card-body { padding: 10px 11px 11px; flex: 1; display: flex; flex-direction: column; gap: 7px; }
  .rxn-card-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 6px; }
  .rxn-cat { font-weight: 700; font-size: 12.5px; color: var(--ink); line-height: 1.25; }
  .rxn-card-svgs {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 5px;
  }
  .rxn-card-svgs .chem-svg-well { padding: 3px; height: 74px; }
  .rxn-card-svgs .chem-svg-well svg { max-height: 66px; }
  .rxn-svg-cap { font-size: 9px; color: var(--ink-soft); text-align: center; margin-top: 2px; font-weight: 600; text-transform: uppercase; }
  .rxn-chips {
    display: flex; gap: 5px; flex-wrap: wrap; font-size: 11px;
    font-variant-numeric: tabular-nums; margin-top: auto;
  }
  .chip {
    background: var(--bg-subtle); border-radius: 5px; padding: 2px 6px;
    color: var(--ink); font-weight: 600;
  }
  .pager {
    display: flex; justify-content: space-between; align-items: center;
    padding: 12px 16px; border-top: 1px solid var(--border); flex-wrap: wrap; gap: 8px;
    font-size: 12px; color: var(--ink-muted);
  }

  /* ── Tables ── */
  .table-wrap { width: 100%; overflow-x: auto; }
  table {
    width: 100%; border-collapse: collapse; font-size: 12.2px;
    font-variant-numeric: tabular-nums;
  }
  th, td {
    padding: 8px 10px; border-bottom: 1px solid var(--border);
    text-align: left; vertical-align: middle;
  }
  th {
    background: var(--bg-subtle); font-size: 10.5px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-muted);
    position: sticky; top: 0; white-space: nowrap; user-select: none;
  }
  th.sortable { cursor: pointer; }
  th.sortable:hover { color: var(--ink); }
  tr.clickable { cursor: pointer; }
  tr.clickable:hover td { background: var(--accent-soft); }
  tr.highlight-r7 td { background: var(--warn-soft); }
  tr.highlight-r7:hover td { background: var(--accent-soft); }
  td.num, th.num { text-align: right; }

  /* ── Benchmark Layout ── */
  .bmk-grid {
    display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
    gap: 16px; margin-bottom: 16px;
  }
  @media (max-width: 980px) { .bmk-grid { grid-template-columns: 1fr; } }
  .bmk-metrics {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 9px; margin-bottom: 14px;
  }
  @media (max-width: 720px) { .bmk-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .bmk-m {
    background: var(--bg-elev); border: 1px solid var(--border); border-radius: 9px;
    padding: 9px 11px; text-align: center;
  }
  .bmk-m .v { font-family: var(--serif); font-size: 20px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .bmk-m .k { font-size: 10px; font-weight: 700; color: var(--ink-soft); text-transform: uppercase; letter-spacing: 0.04em; }

  /* ── Analytics Grid ── */
  .analytics-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px; margin-bottom: 16px;
  }
  @media (max-width: 900px) { .analytics-grid { grid-template-columns: 1fr; } }
  .chart-svg { width: 100%; height: auto; display: block; }

  /* ── Methods Grid ── */
  .methods-grid {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin-bottom: 16px;
  }
  @media (max-width: 960px) { .methods-grid { grid-template-columns: 1fr; } }
  .methods-grid h3 { margin: 0 0 6px; font-family: var(--serif); font-size: 15px; }
  .methods-grid p { margin: 0; font-size: 12.5px; color: var(--ink-muted); line-height: 1.55; }

  /* ── Tooltip ── */
  #tooltip {
    position: fixed; z-index: 120; pointer-events: none; display: none;
    background: var(--bg-elev); border: 1px solid var(--border-strong);
    border-radius: 8px; padding: 8px 11px; box-shadow: var(--shadow-md);
    font-size: 11.5px; max-width: 260px; color: var(--ink);
  }
  #tooltip strong { display: block; font-size: 12px; margin-bottom: 2px; }
  .tt-meta { color: var(--ink-muted); font-variant-numeric: tabular-nums; line-height: 1.4; }

  /* ── Modal ── */
  .modal-backdrop {
    position: fixed; inset: 0; z-index: 100;
    background: rgba(15, 19, 26, 0.58);
    display: none; align-items: center; justify-content: center; padding: 20px;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    background: var(--bg-elev); border: 1px solid var(--border);
    border-radius: 12px; max-width: 820px; width: 100%;
    max-height: 90vh; overflow-y: auto; box-shadow: var(--shadow-md);
  }
  .modal .chem-svg-well svg { max-height: 155px; }
  .toast {
    position: fixed; bottom: 20px; right: 20px; z-index: 200;
    background: #141923; color: #FFFFFF; padding: 8px 14px; border-radius: 8px;
    font-size: 12px; font-weight: 600; box-shadow: var(--shadow-md);
    opacity: 0; pointer-events: none; transition: opacity 0.18s;
  }
  .toast.show { opacity: 1; }
  .note-box {
    background: var(--warn-soft); border: 1px solid rgba(158, 90, 20, 0.25);
    border-radius: 8px; padding: 9px 12px; font-size: 12px; color: var(--ink);
    margin-top: 10px;
  }
  .foot {
    text-align: center; font-size: 11.5px; color: var(--ink-soft);
    padding: 20px 16px 32px; border-top: 1px solid var(--border);
    margin-top: 24px;
  }
</style>
</head>
<body>

<header class="masthead">
  <div class="masthead-inner">
    <div class="top-row">
      <div>
        <div class="eyebrow"><span class="eyebrow-dot"></span>Companion Interactive Database</div>
        <h1 class="title">Dirhodium(II) C(sp<sup>3</sup>)&ndash;H Insertion Database &amp; NAC MD Benchmark</h1>
        <p class="subtitle">Rapid Enantioselectivity Predictions for Conformationally Flexible Dirhodium Tetracarboxylate Catalysts via Molecular Dynamics &middot; Liu, Davies &amp; Musaev Groups</p>
      </div>
      <div class="header-actions">
        <button class="btn btn-sm" id="themeToggle" title="Toggle light / dark theme">&#9790; Dark</button>
        <button class="btn btn-primary btn-sm" id="btnDownloadAllCSV">&#8595; Export CSV (343)</button>
      </div>
    </div>
    <nav class="tabs" role="tablist">
      <button class="tab-btn active" data-tab="space">Chemical Space <span class="tab-count">5 clusters</span></button>
      <button class="tab-btn" data-tab="browse">Browse Reactions <span class="tab-count">343</span></button>
      <button class="tab-btn" data-tab="benchmark">NAC MD Benchmark <span class="tab-count">R1&ndash;R13</span></button>
      <button class="tab-btn" data-tab="analytics">Analytics &amp; Literature <span class="tab-count">29 DOIs</span></button>
      <button class="tab-btn" data-tab="methods">Methods &amp; Downloads</button>
    </nav>
  </div>
</header>

<main class="wrap">
  <section class="kpi-strip" id="kpiStrip"></section>

  <!-- ══ TAB 1: CHEMICAL SPACE EXPLORER ══ -->
  <section class="tab-panel active" id="tab-space">
    <div class="space-grid">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Chemical-Space Map of 343 Literature Reactions</h2>
            <div class="card-sub" id="spaceSubtitle">Multi-scale Morgan fingerprints &rarr; exact cosine t-SNE + HDBSCAN clustering (sil = 0.667) &rarr; cosine UMAP spread display (sil = 0.528)</div>
          </div>
        </div>
        <div class="ctrl-row">
          <div class="ctrl-group">
            <span class="ctrl-label">Layout</span>
            <select id="selLayout">
              <option value="disp">UMAP Spread Display (Default)</option>
              <option value="tsne">t-SNE Clustering (Stage 1)</option>
              <option value="umap">Standalone Cosine UMAP</option>
            </select>
          </div>
          <div class="ctrl-group">
            <span class="ctrl-label">Color</span>
            <select id="selColor">
              <option value="cluster">HDBSCAN Cluster (C1&ndash;C5)</option>
              <option value="ee">Enantiomeric Excess (RdBu)</option>
              <option value="temp">Temperature (&deg;C)</option>
              <option value="yield">Yield (%)</option>
            </select>
          </div>
          <label class="toggle-check"><input type="checkbox" id="chkR" checked> R1&ndash;R13</label>
          <label class="toggle-check"><input type="checkbox" id="chkMed"> Medoids (M1&ndash;M5)</label>
        </div>
        <div class="plot-stage">
          <div class="zoom-bar">
            <button class="btn btn-sm btn-ghost" id="zoomIn" title="Zoom in">+</button>
            <button class="btn btn-sm btn-ghost" id="zoomOut" title="Zoom out">&minus;</button>
            <button class="btn btn-sm btn-ghost" id="zoomReset" title="Reset view">Reset</button>
          </div>
          <svg id="spaceSvg" viewBox="-26 -26 52 52" preserveAspectRatio="xMidYMid meet"></svg>
        </div>
        <div class="colorbar-wrap" id="colorbarWrap" style="display:none;"></div>
        <div class="legend-pills" id="clusterPills"></div>
      </div>

      <div class="card" id="inspectorCard">
        <div class="card-head">
          <div>
            <h2 class="card-title">Selected Reaction Inspector</h2>
            <div class="card-sub">Click any point on the map to inspect all 4 reaction components</div>
          </div>
        </div>
        <div class="card-body" id="inspectorBody"></div>
      </div>
    </div>
  </section>

  <!-- ══ TAB 2: BROWSE ALL 343 REACTIONS ══ -->
  <section class="tab-panel" id="tab-browse">
    <div class="card">
      <div class="filter-bar">
        <div class="filter-field" style="flex:1.4; min-width:190px;">
          <label>Search (catalyst, DOI, R-ID, solvent, SMILES)</label>
          <input type="text" id="fSearch" placeholder="e.g. TPPTTL, R7, DCM, 10.1038...">
        </div>
        <div class="filter-field">
          <label>Cluster</label>
          <select id="fCluster"><option value="">All (C1&ndash;C5)</option></select>
        </div>
        <div class="filter-field">
          <label>Catalyst</label>
          <select id="fCat" style="max-width:195px;"><option value="">All catalysts</option></select>
        </div>
        <div class="filter-field">
          <label>Solvent</label>
          <select id="fSolv"><option value="">All solvents</option></select>
        </div>
        <div class="filter-field" style="min-width:110px;">
          <label>Min |e.e.|: <span id="fEeLbl" class="tabular">0%</span></label>
          <input type="range" id="fEe" min="0" max="98" step="2" value="0">
        </div>
        <div class="filter-field" style="width:68px;">
          <label>T min (&deg;C)</label>
          <input type="number" id="fTmin" placeholder="-20">
        </div>
        <div class="filter-field" style="width:68px;">
          <label>T max (&deg;C)</label>
          <input type="number" id="fTmax" placeholder="118">
        </div>
        <label class="toggle-check"><input type="checkbox" id="fOnlyR"> R1&ndash;R13</label>
        <label class="toggle-check"><input type="checkbox" id="fOnlyMed"> Medoids</label>
        <button class="btn btn-sm" id="fReset">Reset</button>
      </div>
      <div class="card-head">
        <div class="card-sub"><strong id="browseCount" class="tabular">343</strong> reactions matching filters &middot; click any card or row for full details</div>
        <div style="display:flex; gap:6px; align-items:center;">
          <button class="btn btn-sm" id="btnViewCards">Grid</button>
          <button class="btn btn-sm" id="btnViewTable">Table</button>
          <button class="btn btn-sm" id="btnExportFiltered">&#8595; Filtered CSV</button>
        </div>
      </div>
      <div id="browseGrid" class="rxn-grid"></div>
      <div id="browseTableWrap" class="table-wrap" style="display:none; max-height:620px; overflow-y:auto;">
        <table>
          <thead>
            <tr>
              <th class="sortable num" data-sort="row">Row</th>
              <th class="sortable" data-sort="rid">ID</th>
              <th class="sortable" data-sort="cat">Catalyst</th>
              <th class="sortable" data-sort="solv">Solvent</th>
              <th class="sortable num" data-sort="temp">T (&deg;C)</th>
              <th class="sortable num" data-sort="yield">Yield (%)</th>
              <th class="sortable num" data-sort="ee">e.e. (%)</th>
              <th class="sortable num" data-sort="ddg">|&Delta;&Delta;G<sup>&ddagger;</sup>|</th>
              <th class="sortable" data-sort="cl">Cluster</th>
              <th class="sortable" data-sort="doi">DOI</th>
            </tr>
          </thead>
          <tbody id="browseTbody"></tbody>
        </table>
      </div>
      <div class="pager" id="browsePager"></div>
    </div>
  </section>

  <!-- ══ TAB 3: NAC MD / MM-GBSA BENCHMARK ══ -->
  <section class="tab-panel" id="tab-benchmark">
    <div class="card" style="margin-bottom:16px;">
      <div class="ctrl-row" style="border-radius:var(--radius) var(--radius) 0 0;">
        <div class="ctrl-group">
          <span class="ctrl-label">Solvation</span>
          <select id="bEnv">
            <option value="implicit">Solvent-Matched Implicit Dielectric</option>
            <option value="water">Default Aqueous Dielectric (&epsilon; = 78.3, 0.1 M salt)</option>
          </select>
        </div>
        <div class="ctrl-group">
          <span class="ctrl-label">GB Model</span>
          <select id="bIgb">
            <option value="igb2">igb = 2 (OBC-I)</option>
            <option value="igb5">igb = 5 (OBC-II, 1000 ns)</option>
            <option value="igb8">igb = 8 (GBn2)</option>
          </select>
        </div>
        <div class="ctrl-group">
          <span class="ctrl-label">Simulation Length</span>
          <select id="bTp">
            <option value="50ns">50 ns</option>
            <option value="100ns">100 ns</option>
            <option value="250ns">250 ns</option>
            <option value="500ns">500 ns</option>
            <option value="1000ns" selected>1,000 ns</option>
          </select>
        </div>
      </div>
    </div>

    <div class="bmk-metrics" id="bmkMetrics"></div>

    <div class="bmk-grid">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Computed &Delta;&Delta;G*<sub>NAC-binding</sub> vs. Experimental &Delta;&Delta;G<sup>&ddagger;</sup><sub>exp</sub></h2>
            <div class="card-sub">No &minus;T&Delta;S term &middot; &Delta;&Delta;G* = &Delta;G(<em>Si</em>) &minus; &Delta;G(<em>Re</em>); &Delta;&Delta;G<sup>&ddagger;</sup><sub>exp</sub> = &minus;<em>RT</em> ln[(100 + ee)/(100 &minus; ee)] (kcal mol<sup>&minus;1</sup>; &gt;0 favors (<em>Re</em>), &lt;0 favors (<em>Si</em>))</div>
          </div>
        </div>
        <div class="card-body">
          <svg id="paritySvg" class="chart-svg" viewBox="0 0 460 400"></svg>
        </div>
      </div>
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Multi-Timepoint Convergence (50 &rarr; 1,000 ns)</h2>
            <div class="card-sub">Predictive R<sup>2</sup> and MAE across simulation lengths (solid = R<sup>2</sup>, dashed = MAE)</div>
          </div>
        </div>
        <div class="card-body">
          <svg id="convSvg" class="chart-svg" viewBox="0 0 460 320"></svg>
          <div class="note-box">
            <strong>Key physical insight (R7, <em>n</em>-BuOMe / Rh-13):</strong> The gas-phase molecular mechanics term alone favors the (<em>Re</em>)-face approach (&Delta;&Delta;E<sub>MM</sub> = <strong>+0.72</strong> kcal mol<sup>&minus;1</sup>). Switching to continuum DCM solvation (&epsilon; = 8.93) strongly stabilizes the (<em>Si</em>)-face approach (&Delta;&Delta;G<sub>solv</sub> = <strong>&minus;1.83</strong> kcal mol<sup>&minus;1</sup>), recovering the experimentally favored (<em>Si</em>)-face selectivity (&Delta;&Delta;G* = <strong>&minus;1.11</strong> vs. &Delta;&Delta;G<sup>&ddagger;</sup><sub>exp</sub> = <strong>&minus;1.50</strong> kcal mol<sup>&minus;1</sup> at igb = 2, 1,000 ns).
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">R1&ndash;R13 Energy Decomposition Table</h2>
          <div class="card-sub">Click any row to open the full 4-component structure card &middot; R7 highlighted in amber</div>
        </div>
        <button class="btn btn-sm" id="btnExportBmkCSV">&#8595; Export Benchmark CSV</button>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Catalyst</th>
              <th>Solvent</th>
              <th class="num">T (&deg;C)</th>
              <th class="num">e.e. (%)</th>
              <th class="num">&Delta;&Delta;E<sub>MM</sub></th>
              <th class="num">&Delta;&Delta;G<sub>solv</sub></th>
              <th class="num">&Delta;&Delta;G*<sub>calc</sub></th>
              <th class="num">&Delta;&Delta;G<sup>&ddagger;</sup><sub>exp</sub></th>
              <th class="num">|Error|</th>
              <th>Sign</th>
            </tr>
          </thead>
          <tbody id="bmkTbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ══ TAB 4: ANALYTICS & LITERATURE ══ -->
  <section class="tab-panel" id="tab-analytics">
    <div class="analytics-grid">
      <div class="card">
        <div class="card-head"><h2 class="card-title">Enantiomeric Excess (|e.e.|) Distribution</h2><span class="card-sub">n = 343 reactions</span></div>
        <div class="card-body"><svg id="chartEe" class="chart-svg" viewBox="0 0 460 250"></svg></div>
      </div>
      <div class="card">
        <div class="card-head"><h2 class="card-title">Experimental Reaction Temperature (&deg;C)</h2><span class="card-sub">Range: &minus;20 to 118 &deg;C</span></div>
        <div class="card-body"><svg id="chartTemp" class="chart-svg" viewBox="0 0 460 250"></svg></div>
      </div>
      <div class="card">
        <div class="card-head"><h2 class="card-title">Top 12 Catalysts by Reaction Count</h2><span class="card-sub">Click a bar to filter</span></div>
        <div class="card-body"><svg id="chartCat" class="chart-svg" viewBox="0 0 460 280"></svg></div>
      </div>
      <div class="card">
        <div class="card-head"><h2 class="card-title">Cluster &amp; Solvent Composition</h2><span class="card-sub">5 HDBSCAN clusters, 0 noise</span></div>
        <div class="card-body"><svg id="chartSolv" class="chart-svg" viewBox="0 0 460 280"></svg></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Curated Literature Sources (29 Unique Publications)</h2>
          <div class="card-sub">All reactions verified against primary manuscripts and Supporting Information</div>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>DOI</th>
              <th class="num">Reactions</th>
              <th>Cluster(s)</th>
              <th>T Range (&deg;C)</th>
              <th>|e.e.| Range (%)</th>
              <th>Benchmarks</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody id="litTbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ══ TAB 5: METHODS & DOWNLOADS ══ -->
  <section class="tab-panel" id="tab-methods">
    <div class="methods-grid">
      <div class="card"><div class="card-body">
        <h3>1. Database Curation</h3>
        <p>343 intermolecular donor/acceptor dirhodium(II)-catalyzed C(sp<sup>3</sup>)&ndash;H insertion reactions curated from 29 peer-reviewed publications (spanning 33 distinct catalyst ligand scaffolds, 51 carbenes, 131 distinct substrates by formula/connectivity, and 11 solvent systems including DCM/20% HFIP). Experimental reaction temperatures (&minus;20 to 118 &deg;C) were verified directly from primary papers and Supporting Information tables. The explorer displays unsigned magnitudes |&Delta;&Delta;G<sup>&ddagger;</sup>(<em>T</em>)| = <em>RT</em> ln[(100 + |e.e.|)/(100 &minus; |e.e.|)] for all 343 entries.</p>
      </div></div>
      <div class="card"><div class="card-body">
        <h3>2. Chemical-Space Mapping</h3>
        <p>Each reaction is represented by concatenated multi-scale Morgan fingerprints (radius 1, 512 bits + 0.5 &times; radius 2, 1,024 bits per component; 6,144 total features). Stage 1 applies exact cosine t-SNE (perplexity = 50, early exaggeration = 4, 3,000 iterations) followed by HDBSCAN (<code>min_cluster_size=15, min_samples=3</code>), yielding 5 chemically coherent clusters with 0 noise points (sil = <span id="mSilClust">__SIL_CLUST__</span>) covering all 13 benchmark reactions. Stage 2 initializes a cosine UMAP spread layout (<code>n_neighbors=30, min_dist=1.6, spread=2.8</code>; sil = <span id="mSilDisp">__SIL_DISP__</span>) for uncluttered visualization.</p>
      </div></div>
      <div class="card"><div class="card-body">
        <h3>3. NAC MD &amp; Implicit MM/GBSA</h3>
        <p>Explicit-solvent AMBER 24 near-attack conformation (NAC) molecular dynamics simulations employ a flat-bottom C&ndash;C distance restraint (2.4&ndash;2.6 &Aring;, <em>k</em> = 600 kcal mol<sup>&minus;1</sup> &Aring;<sup>&minus;2</sup>) across three replicas per enantiotopic face (<em>Re</em>/<em>Si</em>). End-state MM/GBSA rescoring uses solvent-matched continuum dielectrics (DCM &epsilon; = 8.93, cyclopentane &epsilon; = 1.9608, hydrocarbon &epsilon; = 1.8819; <code>saltcon = 0.0</code>) and scaled nonpolar surface tensions across 50, 100, 250, 500, and 1,000 ns. Benchmark energies use the signed convention &Delta;&Delta;G*<sub>NAC-binding</sub> = &Delta;G(<em>Si</em>) &minus; &Delta;G(<em>Re</em>) and &Delta;&Delta;G<sup>&ddagger;</sup><sub>exp</sub> = &minus;<em>RT</em> ln[(100 + e.e.)/(100 &minus; e.e.)] (&gt;0 favors (<em>Re</em>), &lt;0 favors (<em>Si</em>)).</p>
      </div></div>
    </div>

    <div class="card">
      <div class="card-head"><h2 class="card-title">Direct Data Downloads &amp; Licensing</h2></div>
      <div class="card-body" style="display:flex; gap:10px; flex-wrap:wrap; align-items:center;">
        <button class="btn btn-primary" id="dlCsvFull">&#8595; Dirhodium_343_database.csv</button>
        <button class="btn" id="dlJsonFull">&#8595; Dirhodium_343_full.json</button>
        <button class="btn" id="dlCsvBmk">&#8595; R1_R13_MMGBSA_benchmark.csv</button>
        <span style="font-size:12px; color:var(--ink-muted); margin-left:6px;">Data released under <strong>CC BY 4.0</strong> &middot; Code under <strong>MIT License</strong> &middot; 2D depictions rendered with <strong>RDKit</strong> (BSD 3-Clause). A permanent archived copy of this standalone HTML explorer, builder script, and source Excel/CSV datasets is deposited on Zenodo (<code>06_web_explorer/</code>) alongside the live GitHub Pages site.</span>
      </div>
    </div>
  </section>
</main>

<footer class="foot">
  Self-contained zero-CDN static explorer &middot; Generated reproducibly from <code>Dirhodium_C-Hinsertion_database_343.xlsx</code> &amp; <code>MMGBSA_implicit_50_to_1000ns.xlsx</code> &middot; All 343 reactions &amp; __SVG_COUNT__ unique molecular depictions embedded inline.
</footer>

<!-- ── Detail Modal ── -->
<div class="modal-backdrop" id="modalBackdrop">
  <div class="modal">
    <div class="card-head">
      <div>
        <h2 class="card-title" id="modalTitle">Reaction Details</h2>
        <div class="card-sub" id="modalSub"></div>
      </div>
      <button class="btn btn-sm" id="modalClose">&times; Close</button>
    </div>
    <div class="card-body" id="modalBody"></div>
  </div>
</div>

<div id="tooltip"></div>
<div class="toast" id="toast">Copied to clipboard</div>

<script>
const DATA = __PAYLOAD_JSON__;
const RXNS = DATA.reactions;
const SVGS = DATA.svgs;
const META = DATA.meta;
const CLMETA = META.cluster_meta;
const RMETA = DATA.r_meta;
const BMK = DATA.benchmark;
const LIT = DATA.literature;

const SVG_NS = "http://www.w3.org/2000/svg";
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
const fmt = (v, d=2) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d);
const fmtSign = (v, d=2) => (v === null || v === undefined) ? "—" : (v >= 0 ? "+" : "") + Number(v).toFixed(d);

function svgEl(tag, attrs={}, text=null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text !== null) el.textContent = text;
  return el;
}

function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(showToast._tid);
  showToast._tid = setTimeout(() => t.classList.remove("show"), 1600);
}

function copyText(txt, label="Value") {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(txt).then(() => showToast(label + " copied")).catch(() => fallbackCopy(txt, label));
  } else {
    fallbackCopy(txt, label);
  }
}
function fallbackCopy(txt, label) {
  const ta = document.createElement("textarea");
  ta.value = txt; document.body.appendChild(ta); ta.select();
  try { document.execCommand("copy"); showToast(label + " copied"); } catch(e) {}
  document.body.removeChild(ta);
}

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; document.body.appendChild(a); a.click();
  document.body.removeChild(a); URL.revokeObjectURL(url);
}

function reactionsToCSV(list) {
  const hdr = ["Excel_Row","Reaction_ID","DOI","Catalyst","Enantiomer","Solvent","Temp_C","Yield_pct","ee_pct","abs_ddG_kcal_mol","Cluster","Medoid","Catalyst_Ligand_SMILES","Carbene_SMILES","Substrate_SMILES","Solvent_SMILES"];
  const q = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const lines = [hdr.join(",")];
  for (const r of list) {
    lines.push([r.row, r.rid, r.doi, r.cat, r.enant, r.solv, r.temp, r.yield ?? "", r.ee, r.ddg, r.cl, r.med, r.smi[0], r.smi[1], r.smi[2], r.smi[3]].map(q).join(","));
  }
  return lines.join("\n");
}

// ── RdBu_r continuous color mapping ──
function lerpColor(c1, c2, t) {
  const r = Math.round(c1[0] + (c2[0]-c1[0])*t);
  const g = Math.round(c1[1] + (c2[1]-c1[1])*t);
  const b = Math.round(c1[2] + (c2[2]-c1[2])*t);
  return `rgb(${r},${g},${b})`;
}
function rdbuColor(val, vmin=-100, vmax=100) {
  const t = Math.max(0, Math.min(1, (val - vmin) / (vmax - vmin)));
  const stops = [[33,102,172],[103,169,207],[247,247,247],[239,138,98],[178,24,43]];
  const s = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  return lerpColor(stops[i], stops[i+1], s - i);
}
function viridisLike(val, vmin, vmax) {
  const t = Math.max(0, Math.min(1, (val - vmin) / Math.max(1e-9, vmax - vmin)));
  const stops = [[68,1,84],[49,104,142],[53,183,121],[253,231,37]];
  const s = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  return lerpColor(stops[i], stops[i+1], s - i);
}
function plasmaLike(val, vmin, vmax) {
  const t = Math.max(0, Math.min(1, (val - vmin) / Math.max(1e-9, vmax - vmin)));
  const stops = [[45,84,160],[92,167,138],[228,176,58],[198,66,66]];
  const s = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  return lerpColor(stops[i], stops[i+1], s - i);
}

function getPointColor(r, mode) {
  if (mode === "cluster") return CLMETA[r.cl].color;
  if (mode === "ee") return rdbuColor(r.ee, -100, 100);
  if (mode === "temp") return plasmaLike(r.temp, META.t_min, META.t_max);
  if (mode === "yield") return viridisLike(r.yield ?? 0, 0, 100);
  return CLMETA[r.cl].color;
}

// ── Theme toggle ──
document.getElementById("themeToggle").addEventListener("click", () => {
  const html = document.documentElement;
  const dark = html.getAttribute("data-theme") === "dark";
  html.setAttribute("data-theme", dark ? "light" : "dark");
  document.getElementById("themeToggle").innerHTML = dark ? "&#9790; Dark" : "&#9728; Light";
  renderSpace(); renderParity(); renderConvergence(); renderAnalytics();
});

// ── Tab switching ──
function switchTab(name) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
  if (name === "analytics") renderAnalytics();
  if (name === "benchmark") { renderParity(); renderConvergence(); }
}
document.querySelectorAll(".tab-btn").forEach(b => b.addEventListener("click", () => switchTab(b.dataset.tab)));

// ── KPI strip ──
const kpis = [
  { v: META.n_reactions, k: "Reactions", s: "100% InChI-verified", cls: "" },
  { v: META.n_dois, k: "Publications", s: "Unique curated DOIs", cls: "" },
  { v: META.n_ligands, k: "Catalyst Ligands", s: "R/S enantiomers tracked", cls: "" },
  { v: META.n_carbenes, k: "Carbenes", s: "Donor/acceptor scope", cls: "" },
  { v: META.n_substrates, k: "Substrates", s: `${META.n_solvents} solvent systems`, cls: "" },
  { v: `${META.t_min} to ${META.t_max}°C`, k: "Temperature", s: "Lit.-verified conditions", cls: "" },
  { v: `R² = ${BMK.implicit.igb2["1000ns"].stats.r2.toFixed(2)}`, k: "NAC MD Benchmark", s: `${BMK.implicit.igb2["1000ns"].stats.signs}/13 signs (igb=2)`, cls: "accent" },
];
document.getElementById("kpiStrip").innerHTML = kpis.map(x => `
  <div class="kpi"><div class="kpi-val ${x.cls}">${x.v}</div><div class="kpi-lbl">${x.k}</div><div class="kpi-sub">${x.s}</div></div>
`).join("");

document.getElementById("mSilClust").textContent = META.sil_clust.toFixed(3);
document.getElementById("mSilDisp").textContent = META.sil_disp.toFixed(3);

// ── Tooltip ──
const tooltip = document.getElementById("tooltip");
function showTooltip(ev, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  const x = Math.min(window.innerWidth - 275, ev.clientX + 14);
  const y = Math.min(window.innerHeight - 130, ev.clientY + 14);
  tooltip.style.left = Math.max(8, x) + "px";
  tooltip.style.top = Math.max(8, y) + "px";
}
function hideTooltip() { tooltip.style.display = "none"; }

// ── Structure HTML helper ──
function buildFourMolHTML(r, large=false) {
  const labels = ["Catalyst Ligand", "Carbene", "Substrate", "Solvent"];
  return `<div class="mol-grid-2">${labels.map((lbl, idx) => `
    <div>
      <div class="mol-box-lbl">
        <span>${lbl}</span>
        <span>
          <button class="copy-mini" data-copy="${esc(r.smi[idx])}" data-lbl="${lbl} SMILES">SMILES</button>
          &middot;
          <button class="copy-mini" data-copy="${esc(r.inchi[idx])}" data-lbl="${lbl} InChI">InChI</button>
        </span>
      </div>
      <div class="chem-svg-well" style="height:${large ? 162 : 126}px;">${SVGS[r.svg[idx]]}</div>
      <div class="mol-box-meta"><span>${esc(r.form[idx])}</span><span class="tabular">MW ${r.mw[idx]}</span></div>
    </div>
  `).join("")}</div>`;
}

function getBmkInfoForRid(rid) {
  if (!rid) return null;
  const meta = RMETA.find(x => x.rid === rid);
  const row2 = BMK.implicit.igb2["1000ns"].rows.find(x => x.rid === rid);
  return meta && row2 ? { meta, row2 } : null;
}

function renderReactionDetailHTML(r, large=false) {
  const cl = CLMETA[r.cl];
  const bi = getBmkInfoForRid(r.rid);
  const bmkBlock = bi ? `
    <div class="bmk-callout">
      <div><strong>NAC MD Benchmark (${esc(bi.meta.rid)})</strong> &middot; Implicit ${esc(bi.meta.solv_imp)}, <code>igb=2</code>, 1,000 ns</div>
      <div class="bmk-callout-grid">
        <div><div class="v">${fmtSign(bi.row2.ddE_MM)}</div><div class="k">&Delta;&Delta;E<sub>MM</sub></div></div>
        <div><div class="v">${fmtSign(bi.row2.ddG_solv)}</div><div class="k">&Delta;&Delta;G<sub>solv</sub></div></div>
        <div><div class="v">${fmtSign(bi.row2.ddG)}</div><div class="k">&Delta;&Delta;G*<sub>calc</sub></div></div>
        <div><div class="v">${fmtSign(bi.meta.ddg_exp)}</div><div class="k">&Delta;&Delta;G<sup>&ddagger;</sup><sub>exp</sub></div></div>
      </div>
    </div>` : "";
  return `
    <div class="inspector-head">
      <div>
        <div style="font-weight:700; font-size:${large ? 16 : 14.5}px; color:var(--ink);">${esc(r.cat)}</div>
        <div style="font-size:11.5px; color:var(--ink-muted); margin-top:2px;">
          Row ${r.row} &middot; ${esc(r.solv)} &middot; <a href="https://doi.org/${esc(r.doi)}" target="_blank" rel="noopener">${esc(r.doi)}</a>
        </div>
      </div>
      <div style="display:flex; gap:4px; flex-wrap:wrap; justify-content:flex-end;">
        ${r.rid ? `<span class="badge badge-r">${esc(r.rid)}</span>` : ""}
        ${r.med ? `<span class="badge badge-med">${esc(r.med)}</span>` : ""}
        <span class="badge badge-cl" style="background:${cl.color};">C${r.cl}</span>
      </div>
    </div>
    <div class="stat-row-4">
      <div class="mini-stat"><div class="mini-stat-v">${r.yield ?? "—"}%</div><div class="mini-stat-k">Yield</div></div>
      <div class="mini-stat"><div class="mini-stat-v">${r.ee}%</div><div class="mini-stat-k">e.e.</div></div>
      <div class="mini-stat"><div class="mini-stat-v">${r.temp}&deg;C</div><div class="mini-stat-k">Temp</div></div>
      <div class="mini-stat"><div class="mini-stat-v">${r.ddg.toFixed(2)}</div><div class="mini-stat-k">|&Delta;&Delta;G<sup>&ddagger;</sup>|</div></div>
    </div>
    ${buildFourMolHTML(r, large)}
    ${bmkBlock}
  `;
}

// Delegated copy button handler
document.addEventListener("click", ev => {
  const btn = ev.target.closest(".copy-mini");
  if (btn) {
    ev.stopPropagation();
    copyText(btn.dataset.copy, btn.dataset.lbl);
  }
});

// ── Modal ──
const modalBackdrop = document.getElementById("modalBackdrop");
function openModal(rxnId) {
  const r = RXNS[rxnId];
  if (!r) return;
  document.getElementById("modalTitle").textContent = (r.rid ? r.rid + " · " : "") + r.cat;
  document.getElementById("modalSub").textContent = `Excel Row ${r.row} · Cluster ${r.cl} (${CLMETA[r.cl].desc})`;
  document.getElementById("modalBody").innerHTML = renderReactionDetailHTML(r, true);
  modalBackdrop.classList.add("open");
}
document.getElementById("modalClose").addEventListener("click", () => modalBackdrop.classList.remove("open"));
modalBackdrop.addEventListener("click", ev => { if (ev.target === modalBackdrop) modalBackdrop.classList.remove("open"); });
document.addEventListener("keydown", ev => { if (ev.key === "Escape") modalBackdrop.classList.remove("open"); });

// ═══════════════════════════════════════════════════════════════════════════
//  TAB 1: CHEMICAL SPACE EXPLORER
// ═══════════════════════════════════════════════════════════════════════════
let selectedId = RXNS.find(r => r.rid === "R7").id;
let activeClusters = new Set([1, 2, 3, 4, 5]);
let spaceView = { cx: 0, cy: 0, half: 26 };

function getCoords(r, layout) {
  if (layout === "disp") return [r.xd, -r.yd];
  if (layout === "tsne") return [r.xt, -r.yt];
  return [r.xu, -r.yu];
}
function resetSpaceView() {
  const layout = document.getElementById("selLayout").value;
  let maxAbs = 0;
  for (const r of RXNS) {
    const [x, y] = getCoords(r, layout);
    maxAbs = Math.max(maxAbs, Math.abs(x), Math.abs(y));
  }
  spaceView = { cx: 0, cy: 0, half: Math.max(12, maxAbs * 1.12) };
  applyViewBox();
}
function applyViewBox() {
  const svg = document.getElementById("spaceSvg");
  const { cx, cy, half } = spaceView;
  svg.setAttribute("viewBox", `${(cx - half).toFixed(2)} ${(cy - half).toFixed(2)} ${(2*half).toFixed(2)} ${(2*half).toFixed(2)}`);
}

function renderSpace() {
  const svg = document.getElementById("spaceSvg");
  const layout = document.getElementById("selLayout").value;
  const colorMode = document.getElementById("selColor").value;
  const showR = document.getElementById("chkR").checked;
  const showMed = document.getElementById("chkMed").checked;
  const ink = getComputedStyle(document.documentElement).getPropertyValue("--ink").trim();
  const bgElev = getComputedStyle(document.documentElement).getPropertyValue("--bg-elev").trim();
  const gridCol = getComputedStyle(document.documentElement).getPropertyValue("--grid-line").trim();

  const subtitleMap = {
    disp: `Multi-scale Morgan fingerprints → exact cosine t-SNE + HDBSCAN (sil = ${META.sil_clust.toFixed(3)}) → cosine UMAP spread display (sil = ${META.sil_disp.toFixed(3)})`,
    tsne: `Stage 1 exact cosine t-SNE embedding (perplexity = 50, early exagg. = 4) + HDBSCAN (5 clusters, 0 noise, sil = ${META.sil_clust.toFixed(3)})`,
    umap: `Standalone cosine UMAP (n_neighbors = 25, min_dist = 0.90, spread = 2.0; colored by Stage 1 HDBSCAN clusters, sil = ${META.sil_umap.toFixed(3)})`,
  };
  document.getElementById("spaceSubtitle").textContent = subtitleMap[layout];

  svg.innerHTML = "";
  const halfRef = spaceView.half;
  const rBase = halfRef * 0.022;

  // Subtle crosshairs
  svg.appendChild(svgEl("line", { x1: -100, y1: 0, x2: 100, y2: 0, stroke: gridCol, "stroke-width": halfRef * 0.0025, "stroke-dasharray": `${halfRef*0.02} ${halfRef*0.02}` }));
  svg.appendChild(svgEl("line", { x1: 0, y1: -100, x2: 0, y2: 100, stroke: gridCol, "stroke-width": halfRef * 0.0025, "stroke-dasharray": `${halfRef*0.02} ${halfRef*0.02}` }));

  // Draw dots (non-selected first)
  for (const r of RXNS) {
    const [x, y] = getCoords(r, layout);
    const inCl = activeClusters.has(r.cl);
    const isSel = r.id === selectedId;
    const c = svgEl("circle", {
      cx: x, cy: y, r: isSel ? rBase * 1.38 : rBase,
      fill: getPointColor(r, colorMode),
      "fill-opacity": inCl ? 0.86 : 0.10,
      stroke: isSel ? ink : "none",
      "stroke-width": isSel ? rBase * 0.52 : 0,
      style: "cursor:pointer; transition: fill-opacity 0.15s;",
    });
    c.addEventListener("mousemove", ev => showTooltip(ev, `
      <strong>${r.rid ? r.rid + " · " : ""}${esc(r.cat)}</strong>
      <div class="tt-meta">
        Cluster ${r.cl}${r.med ? " · " + r.med : ""} &middot; ${esc(r.solv)}<br>
        Yield: ${r.yield ?? "—"}% &middot; e.e.: ${r.ee}% &middot; ${r.temp}&deg;C<br>
        |&Delta;&Delta;G<sup>&ddagger;</sup>|: ${r.ddg.toFixed(2)} kcal mol<sup>&minus;1</sup>
      </div>
    `));
    c.addEventListener("mouseleave", hideTooltip);
    c.addEventListener("click", ev => {
      ev.stopPropagation();
      selectedId = r.id;
      renderSpace();
      renderInspector();
    });
    svg.appendChild(c);
  }

  // Medoid rings
  if (showMed) {
    for (const r of RXNS) {
      if (!r.med) continue;
      const [x, y] = getCoords(r, layout);
      svg.appendChild(svgEl("polygon", {
        points: `${x},${y - rBase*2.0} ${x + rBase*2.0},${y} ${x},${y + rBase*2.0} ${x - rBase*2.0},${y}`,
        fill: "none", stroke: "#B45309", "stroke-width": rBase * 0.42, "pointer-events": "none",
      }));
    }
  }

  // R1-R13 rings + labels
  if (showR) {
    const rList = RXNS.filter(r => r.rid).sort((a,b) => parseInt(a.rid.slice(1)) - parseInt(b.rid.slice(1)));
    for (const r of rList) {
      const [x, y] = getCoords(r, layout);
      svg.appendChild(svgEl("circle", {
        cx: x, cy: y, r: rBase * 1.48,
        fill: "none", stroke: ink, "stroke-width": rBase * 0.36, "pointer-events": "none",
      }));
      const t = svgEl("text", {
        x: x, y: y - rBase * 2.05,
        "text-anchor": "middle", "font-size": (rBase * 2.05).toFixed(2),
        "font-weight": "700", fill: ink, stroke: bgElev,
        "stroke-width": (rBase * 0.58).toFixed(2), "paint-order": "stroke",
        "pointer-events": "none",
      }, r.rid);
      svg.appendChild(t);
    }
  }

  // Colorbar
  const cbWrap = document.getElementById("colorbarWrap");
  if (colorMode === "cluster") {
    cbWrap.style.display = "none";
  } else {
    cbWrap.style.display = "flex";
    if (colorMode === "ee") {
      cbWrap.innerHTML = `<span>&minus;100%</span><div class="colorbar-bar" style="background:linear-gradient(90deg, rgb(33,102,172), rgb(103,169,207), rgb(247,247,247), rgb(239,138,98), rgb(178,24,43));"></div><span>+100% e.e.</span>`;
    } else if (colorMode === "temp") {
      cbWrap.innerHTML = `<span>${META.t_min}&deg;C</span><div class="colorbar-bar" style="background:linear-gradient(90deg, rgb(45,84,160), rgb(92,167,138), rgb(228,176,58), rgb(198,66,66));"></div><span>${META.t_max}&deg;C</span>`;
    } else {
      cbWrap.innerHTML = `<span>0%</span><div class="colorbar-bar" style="background:linear-gradient(90deg, rgb(68,1,84), rgb(49,104,142), rgb(53,183,121), rgb(253,231,37));"></div><span>100% Yield</span>`;
    }
  }

  // Cluster filter pills
  const pills = document.getElementById("clusterPills");
  pills.innerHTML = [1,2,3,4,5].map(cid => {
    const cm = CLMETA[cid];
    const active = activeClusters.has(cid);
    const rs = META.cluster_rids[cid].join(", ");
    return `<button class="cl-pill ${active ? "" : "dim"}" data-cl="${cid}" title="${esc(cm.desc)} — Benchmarks: ${rs}">
      <span class="cl-swatch" style="background:${cm.color};"></span>
      <span><strong>C${cid}</strong> (n=${META.cluster_counts[cid]}) &middot; ${esc(rs)}</span>
    </button>`;
  }).join("") + `<button class="cl-pill" data-cl="all" style="margin-left:auto;">Show all</button>`;
  pills.querySelectorAll(".cl-pill").forEach(btn => btn.addEventListener("click", () => {
    const v = btn.dataset.cl;
    if (v === "all") activeClusters = new Set([1,2,3,4,5]);
    else {
      const cid = Number(v);
      if (activeClusters.size === 5) activeClusters = new Set([cid]);
      else if (activeClusters.has(cid)) { activeClusters.delete(cid); if (activeClusters.size === 0) activeClusters = new Set([1,2,3,4,5]); }
      else activeClusters.add(cid);
    }
    renderSpace();
  }));
  applyViewBox();
}

function renderInspector() {
  document.getElementById("inspectorBody").innerHTML = renderReactionDetailHTML(RXNS[selectedId], false);
}

// Zoom / pan
document.getElementById("zoomIn").addEventListener("click", () => { spaceView.half *= 0.78; renderSpace(); });
document.getElementById("zoomOut").addEventListener("click", () => { spaceView.half = Math.min(60, spaceView.half * 1.28); renderSpace(); });
document.getElementById("zoomReset").addEventListener("click", () => { resetSpaceView(); renderSpace(); });
["selLayout","selColor","chkR","chkMed"].forEach(id => {
  document.getElementById(id).addEventListener("change", () => {
    if (id === "selLayout") resetSpaceView();
    renderSpace();
  });
});

let dragState = null;
const spaceSvgEl = document.getElementById("spaceSvg");
spaceSvgEl.addEventListener("mousedown", ev => {
  dragState = { x: ev.clientX, y: ev.clientY, cx: spaceView.cx, cy: spaceView.cy };
});
window.addEventListener("mousemove", ev => {
  if (!dragState) return;
  const rect = spaceSvgEl.getBoundingClientRect();
  const scale = (2 * spaceView.half) / Math.max(1, Math.min(rect.width, rect.height));
  spaceView.cx = dragState.cx - (ev.clientX - dragState.x) * scale;
  spaceView.cy = dragState.cy - (ev.clientY - dragState.y) * scale;
  applyViewBox();
});
window.addEventListener("mouseup", () => { dragState = null; });
spaceSvgEl.addEventListener("wheel", ev => {
  ev.preventDefault();
  spaceView.half = Math.max(3, Math.min(65, spaceView.half * (ev.deltaY > 0 ? 1.12 : 0.89)));
  renderSpace();
}, { passive: false });

// ═══════════════════════════════════════════════════════════════════════════
//  TAB 2: BROWSE ALL 343 REACTIONS
// ═══════════════════════════════════════════════════════════════════════════
let browseView = "grid";
let browsePage = 1;
const PAGE_SIZE = 24;
let sortCol = "row";
let sortDir = 1;
let filteredList = [...RXNS];

// Populate dropdowns
const fCluster = document.getElementById("fCluster");
[1,2,3,4,5].forEach(c => fCluster.innerHTML += `<option value="${c}">C${c}: ${CLMETA[c].desc}</option>`);
const fCat = document.getElementById("fCat");
[...new Set(RXNS.map(r => r.cat))].sort().forEach(c => fCat.innerHTML += `<option value="${esc(c)}">${esc(c)}</option>`);
const fSolv = document.getElementById("fSolv");
[...new Set(RXNS.map(r => r.solv))].sort().forEach(s => fSolv.innerHTML += `<option value="${esc(s)}">${esc(s)}</option>`);

function applyFilters() {
  const q = document.getElementById("fSearch").value.trim().toLowerCase();
  const cl = document.getElementById("fCluster").value;
  const cat = document.getElementById("fCat").value;
  const solv = document.getElementById("fSolv").value;
  const eeMin = Number(document.getElementById("fEe").value);
  const tMinRaw = document.getElementById("fTmin").value;
  const tMaxRaw = document.getElementById("fTmax").value;
  const onlyR = document.getElementById("fOnlyR").checked;
  const onlyMed = document.getElementById("fOnlyMed").checked;
  document.getElementById("fEeLbl").textContent = eeMin + "%";

  filteredList = RXNS.filter(r => {
    if (cl && r.cl !== Number(cl)) return false;
    if (cat && r.cat !== cat) return false;
    if (solv && r.solv !== solv) return false;
    if (r.ee_abs < eeMin) return false;
    if (tMinRaw !== "" && r.temp < Number(tMinRaw)) return false;
    if (tMaxRaw !== "" && r.temp > Number(tMaxRaw)) return false;
    if (onlyR && !r.rid) return false;
    if (onlyMed && !r.med) return false;
    if (q) {
      const hay = `${r.cat} ${r.doi} ${r.rid} ${r.solv} ${r.med} ${r.smi.join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  filteredList.sort((a, b) => {
    let va = a[sortCol], vb = b[sortCol];
    if (sortCol === "rid") { va = va ? Number(va.slice(1)) : 999; vb = vb ? Number(vb.slice(1)) : 999; }
    if (va === null || va === undefined) return 1;
    if (vb === null || vb === undefined) return -1;
    if (typeof va === "string") return va.localeCompare(vb) * sortDir;
    return (va - vb) * sortDir;
  });

  browsePage = 1;
  renderBrowse();
}

function renderBrowse() {
  document.getElementById("browseCount").textContent = filteredList.length;
  const isGrid = browseView === "grid";
  document.getElementById("browseGrid").style.display = isGrid ? "grid" : "none";
  document.getElementById("browseTableWrap").style.display = isGrid ? "none" : "block";
  document.getElementById("btnViewCards").classList.toggle("btn-primary", isGrid);
  document.getElementById("btnViewTable").classList.toggle("btn-primary", !isGrid);

  const pages = Math.max(1, Math.ceil(filteredList.length / PAGE_SIZE));
  browsePage = Math.min(browsePage, pages);
  const start = (browsePage - 1) * PAGE_SIZE;
  const slice = isGrid ? filteredList.slice(start, start + PAGE_SIZE) : filteredList;

  if (isGrid) {
    document.getElementById("browseGrid").innerHTML = slice.length === 0
      ? `<div style="grid-column:1/-1; text-align:center; padding:32px; color:var(--ink-muted);">No reactions match your current filters.</div>`
      : slice.map(r => `
        <article class="rxn-card" data-id="${r.id}">
          <div class="rxn-card-bar" style="background:${CLMETA[r.cl].color};"></div>
          <div class="rxn-card-body">
            <div class="rxn-card-top">
              <div class="rxn-cat">${esc(r.cat)}</div>
              <div style="display:flex; gap:3px; flex-shrink:0;">
                ${r.rid ? `<span class="badge badge-r">${esc(r.rid)}</span>` : ""}
                ${r.med ? `<span class="badge badge-med">${esc(r.med)}</span>` : ""}
                <span class="badge badge-cl" style="background:${CLMETA[r.cl].color};">C${r.cl}</span>
              </div>
            </div>
            <div class="rxn-card-svgs">
              <div><div class="chem-svg-well">${SVGS[r.svg[0]]}</div><div class="rxn-svg-cap">Ligand</div></div>
              <div><div class="chem-svg-well">${SVGS[r.svg[1]]}</div><div class="rxn-svg-cap">Carbene</div></div>
              <div><div class="chem-svg-well">${SVGS[r.svg[2]]}</div><div class="rxn-svg-cap">Substrate</div></div>
            </div>
            <div class="rxn-chips">
              <span class="chip">${esc(r.solv)}</span>
              <span class="chip">${r.temp}&deg;C</span>
              <span class="chip">Y ${r.yield ?? "—"}%</span>
              <span class="chip">e.e. ${r.ee}%</span>
            </div>
          </div>
        </article>
      `).join("");
    document.querySelectorAll(".rxn-card").forEach(c => c.addEventListener("click", () => openModal(Number(c.dataset.id))));
    document.getElementById("browsePager").innerHTML = `
      <span>Showing ${filteredList.length ? start+1 : 0}&ndash;${Math.min(start+PAGE_SIZE, filteredList.length)} of ${filteredList.length}</span>
      <div style="display:flex; gap:6px; align-items:center;">
        <button class="btn btn-sm" id="pgPrev" ${browsePage <= 1 ? "disabled" : ""}>&larr; Prev</button>
        <span class="tabular">Page ${browsePage} / ${pages}</span>
        <button class="btn btn-sm" id="pgNext" ${browsePage >= pages ? "disabled" : ""}>Next &rarr;</button>
      </div>`;
    document.getElementById("pgPrev")?.addEventListener("click", () => { if (browsePage > 1) { browsePage--; renderBrowse(); } });
    document.getElementById("pgNext")?.addEventListener("click", () => { if (browsePage < pages) { browsePage++; renderBrowse(); } });
  } else {
    document.getElementById("browseTbody").innerHTML = slice.map(r => `
      <tr class="clickable" data-id="${r.id}">
        <td class="num">${r.row}</td>
        <td>${r.rid ? `<span class="badge badge-r">${esc(r.rid)}</span>` : r.med ? `<span class="badge badge-med">${esc(r.med)}</span>` : ""}</td>
        <td><strong>${esc(r.cat)}</strong></td>
        <td>${esc(r.solv)}</td>
        <td class="num">${r.temp}</td>
        <td class="num">${r.yield ?? "—"}</td>
        <td class="num">${r.ee}</td>
        <td class="num">${r.ddg.toFixed(2)}</td>
        <td><span class="badge badge-cl" style="background:${CLMETA[r.cl].color};">C${r.cl}</span></td>
        <td><a href="https://doi.org/${esc(r.doi)}" target="_blank" rel="noopener" onclick="event.stopPropagation()">${esc(r.doi)}</a></td>
      </tr>
    `).join("");
    document.querySelectorAll("#browseTbody tr").forEach(tr => tr.addEventListener("click", () => openModal(Number(tr.dataset.id))));
    document.getElementById("browsePager").innerHTML = `<span>Showing all ${filteredList.length} matching reactions in table view</span>`;
  }
}

["fSearch","fCluster","fCat","fSolv","fEe","fTmin","fTmax","fOnlyR","fOnlyMed"].forEach(id => {
  document.getElementById(id).addEventListener("input", applyFilters);
  document.getElementById(id).addEventListener("change", applyFilters);
});
document.getElementById("fReset").addEventListener("click", () => {
  document.getElementById("fSearch").value = "";
  document.getElementById("fCluster").value = "";
  document.getElementById("fCat").value = "";
  document.getElementById("fSolv").value = "";
  document.getElementById("fEe").value = 0;
  document.getElementById("fTmin").value = "";
  document.getElementById("fTmax").value = "";
  document.getElementById("fOnlyR").checked = false;
  document.getElementById("fOnlyMed").checked = false;
  applyFilters();
});
document.getElementById("btnViewCards").addEventListener("click", () => { browseView = "grid"; renderBrowse(); });
document.getElementById("btnViewTable").addEventListener("click", () => { browseView = "table"; renderBrowse(); });
document.querySelectorAll("#tab-browse th.sortable").forEach(th => th.addEventListener("click", () => {
  const col = th.dataset.sort;
  if (sortCol === col) sortDir *= -1; else { sortCol = col; sortDir = 1; }
  applyFilters();
}));

// ═══════════════════════════════════════════════════════════════════════════
//  TAB 3: NAC MD / MM-GBSA BENCHMARK
// ═══════════════════════════════════════════════════════════════════════════
function getActiveBmk() {
  const envSel = document.getElementById("bEnv");
  const igbSel = document.getElementById("bIgb");
  const tpSel = document.getElementById("bTp");
  let env = envSel.value, igb = igbSel.value, tp = tpSel.value;
  if (igb === "igb5") {
    env = "implicit"; envSel.value = "implicit";
    tp = "1000ns"; tpSel.value = "1000ns";
    envSel.disabled = true; tpSel.disabled = true;
  } else {
    envSel.disabled = false; tpSel.disabled = false;
  }
  return { env, igb, tp, data: BMK[env][igb][tp] };
}

function renderParity() {
  const { env, igb, tp, data } = getActiveBmk();
  const st = data.stats;
  document.getElementById("bmkMetrics").innerHTML = `
    <div class="bmk-m"><div class="v" style="color:var(--accent);">${st.r2.toFixed(2)}</div><div class="k">Pearson R&sup2;</div></div>
    <div class="bmk-m"><div class="v">${st.slope.toFixed(2)}</div><div class="k">OLS Slope</div></div>
    <div class="bmk-m"><div class="v">${st.mae.toFixed(2)}</div><div class="k">MAE (kcal/mol)</div></div>
    <div class="bmk-m"><div class="v">${st.rho.toFixed(2)}</div><div class="k">Spearman &rho;</div></div>
    <div class="bmk-m"><div class="v" style="color:var(--ok);">${st.signs}/13</div><div class="k">Sign Accuracy</div></div>
  `;

  const svg = document.getElementById("paritySvg");
  svg.innerHTML = "";
  const ink = getComputedStyle(document.documentElement).getPropertyValue("--ink").trim();
  const muted = getComputedStyle(document.documentElement).getPropertyValue("--ink-muted").trim();
  const gridCol = getComputedStyle(document.documentElement).getPropertyValue("--grid-line").trim();
  const quadBg = getComputedStyle(document.documentElement).getPropertyValue("--quad-bg").trim();
  const accent = env === "implicit" ? "#2C5EA8" : "#4A7C6A";

  const padL = 56, padR = 24, padT = 22, padB = 48;
  const W = 460 - padL - padR, H = 400 - padT - padB;
  const lo = -3.8, hi = 4.2;
  const X = v => padL + ((v - lo) / (hi - lo)) * W;
  const Y = v => padT + H - ((v - lo) / (hi - lo)) * H;

  // Concordant quadrants
  svg.appendChild(svgEl("rect", { x: X(0), y: Y(hi), width: X(hi)-X(0), height: Y(0)-Y(hi), fill: quadBg }));
  svg.appendChild(svgEl("rect", { x: X(lo), y: Y(0), width: X(0)-X(lo), height: Y(lo)-Y(0), fill: quadBg }));

  // Grid ticks
  for (const t of [-3,-2,-1,0,1,2,3,4]) {
    svg.appendChild(svgEl("line", { x1: X(t), y1: padT, x2: X(t), y2: padT+H, stroke: t===0 ? muted : gridCol, "stroke-width": t===0 ? 1.0 : 0.7, "stroke-opacity": t===0 ? 0.55 : 0.8 }));
    svg.appendChild(svgEl("line", { x1: padL, y1: Y(t), x2: padL+W, y2: Y(t), stroke: t===0 ? muted : gridCol, "stroke-width": t===0 ? 1.0 : 0.7, "stroke-opacity": t===0 ? 0.55 : 0.8 }));
    svg.appendChild(svgEl("text", { x: X(t), y: padT+H+15, "text-anchor": "middle", "font-size": 10.5, fill: muted }, String(t)));
    svg.appendChild(svgEl("text", { x: padL-8, y: Y(t)+3.5, "text-anchor": "end", "font-size": 10.5, fill: muted }, String(t)));
  }
  svg.appendChild(svgEl("rect", { x: padL, y: padT, width: W, height: H, fill: "none", stroke: muted, "stroke-width": 1 }));
  // y=x dashed line
  svg.appendChild(svgEl("line", { x1: X(lo), y1: Y(lo), x2: X(hi), y2: Y(hi), stroke: muted, "stroke-width": 1.2, "stroke-dasharray": "5 4" }));
  // OLS line
  svg.appendChild(svgEl("line", {
    x1: X(lo), y1: Y(st.slope * lo + st.intercept),
    x2: X(hi), y2: Y(st.slope * hi + st.intercept),
    stroke: accent, "stroke-width": 2.1,
  }));

  // Axis labels
  svg.appendChild(svgEl("text", { x: padL + W/2, y: 386, "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: ink }, "Computed ΔΔG* (NAC-binding, kcal mol⁻¹)"));
  svg.appendChild(svgEl("text", { x: 16, y: padT + H/2, "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: ink, transform: `rotate(-90 16 ${padT+H/2})` }, "Experimental ΔΔG‡ (kcal mol⁻¹)"));

  // Points
  const byId = Object.fromEntries(data.rows.map(r => [r.rid, r]));
  const offsets = { R1:[9,4], R2:[9,12], R3:[9,11], R4:[9,4], R5:[9,4], R6:[0,-9], R7:[9,3], R8:[-12,-9], R9:[9,4], R10:[-14,-9], R11:[9,3], R12:[9,10], R13:[9,4] };
  for (const rm of RMETA) {
    const d = byId[rm.rid];
    const cx = X(d.ddG), cy = Y(rm.ddg_exp);
    const isR7 = rm.rid === "R7";
    const pt = svgEl("circle", {
      cx, cy, r: isR7 ? 6.5 : 5.3,
      fill: isR7 ? "#D97706" : accent, stroke: "#FFFFFF", "stroke-width": 1.3,
      style: "cursor:pointer;",
    });
    pt.addEventListener("mousemove", ev => showTooltip(ev, `
      <strong>${rm.rid} · ${esc(rm.cat)}</strong>
      <div class="tt-meta">
        Solvent: ${esc(rm.solv_imp)} &middot; ${rm.temp}&deg;C &middot; e.e. ${rm.ee}%<br>
        &Delta;&Delta;E<sub>MM</sub>: ${fmtSign(d.ddE_MM)} | &Delta;&Delta;G<sub>solv</sub>: ${fmtSign(d.ddG_solv)}<br>
        &Delta;&Delta;G*<sub>calc</sub>: <strong>${fmtSign(d.ddG)}</strong> vs Exp: <strong>${fmtSign(rm.ddg_exp)}</strong>
      </div>
    `));
    pt.addEventListener("mouseleave", hideTooltip);
    pt.addEventListener("click", () => openModal(rm.rxn_id));
    svg.appendChild(pt);

    const [ox, oy] = offsets[rm.rid] || [8, 3];
    svg.appendChild(svgEl("text", {
      x: cx + ox, y: cy + oy, "text-anchor": ox < 0 ? "end" : (ox === 0 ? "middle" : "start"),
      "font-size": 10.2, "font-weight": 700, fill: ink, "pointer-events": "none",
    }, rm.rid));
  }

  // Table
  document.getElementById("bmkTbody").innerHTML = RMETA.map(rm => {
    const d = byId[rm.rid];
    const err = Math.abs(d.ddG - rm.ddg_exp);
    const ok = Math.sign(d.ddG) === Math.sign(rm.ddg_exp);
    return `<tr class="clickable ${rm.rid === "R7" ? "highlight-r7" : ""}" data-id="${rm.rxn_id}">
      <td><span class="badge badge-r">${rm.rid}</span></td>
      <td><strong>${esc(rm.cat)}</strong></td>
      <td>${esc(rm.solv_imp)}</td>
      <td class="num">${rm.temp}</td>
      <td class="num">${rm.ee}</td>
      <td class="num">${fmtSign(d.ddE_MM)}</td>
      <td class="num">${fmtSign(d.ddG_solv)}</td>
      <td class="num"><strong>${fmtSign(d.ddG)}</strong></td>
      <td class="num">${fmtSign(rm.ddg_exp)}</td>
      <td class="num">${err.toFixed(2)}</td>
      <td><span class="badge" style="background:${ok ? "var(--ok-soft)" : "var(--bad-soft)"}; color:${ok ? "var(--ok)" : "var(--bad)"};">${ok ? "✓ Match" : "✗ Flip"}</span></td>
    </tr>`;
  }).join("");
  document.querySelectorAll("#bmkTbody tr").forEach(tr => tr.addEventListener("click", () => openModal(Number(tr.dataset.id))));
}

function renderConvergence() {
  const { env, igb } = getActiveBmk();
  const useIgb = igb === "igb5" ? "igb2" : igb;
  const tps = ["50ns","100ns","250ns","500ns","1000ns"];
  const r2s = tps.map(t => BMK[env][useIgb][t].stats.r2);
  const maes = tps.map(t => BMK[env][useIgb][t].stats.mae);

  const svg = document.getElementById("convSvg");
  svg.innerHTML = "";
  const ink = getComputedStyle(document.documentElement).getPropertyValue("--ink").trim();
  const muted = getComputedStyle(document.documentElement).getPropertyValue("--ink-muted").trim();
  const gridCol = getComputedStyle(document.documentElement).getPropertyValue("--grid-line").trim();

  const padL = 48, padR = 48, padT = 28, padB = 42;
  const W = 460 - padL - padR, H = 320 - padT - padB;
  const X = i => padL + (i / (tps.length - 1)) * W;
  const Yr = v => padT + H - ((v - 0.50) / (0.90 - 0.50)) * H;
  const Ym = v => padT + H - ((v - 0.50) / (1.30 - 0.50)) * H;

  for (const v of [0.5, 0.6, 0.7, 0.8, 0.9]) {
    svg.appendChild(svgEl("line", { x1: padL, y1: Yr(v), x2: padL+W, y2: Yr(v), stroke: gridCol, "stroke-width": 0.7 }));
    svg.appendChild(svgEl("text", { x: padL-7, y: Yr(v)+3.5, "text-anchor": "end", "font-size": 10, fill: "#2C5EA8" }, v.toFixed(1)));
  }
  for (const v of [0.5, 0.7, 0.9, 1.1, 1.3]) {
    svg.appendChild(svgEl("text", { x: padL+W+7, y: Ym(v)+3.5, "text-anchor": "start", "font-size": 10, fill: "#C45D2C" }, v.toFixed(1)));
  }
  tps.forEach((t, i) => {
    svg.appendChild(svgEl("text", { x: X(i), y: padT+H+16, "text-anchor": "middle", "font-size": 10.5, fill: muted }, t.replace("ns"," ns")));
  });
  svg.appendChild(svgEl("rect", { x: padL, y: padT, width: W, height: H, fill: "none", stroke: muted, "stroke-width": 1 }));
  svg.appendChild(svgEl("path", { d: r2s.map((v,i) => `${i?"L":"M"}${X(i)},${Yr(v)}`).join(" "), fill: "none", stroke: "#2C5EA8", "stroke-width": 2.3 }));
  svg.appendChild(svgEl("path", { d: maes.map((v,i) => `${i?"L":"M"}${X(i)},${Ym(v)}`).join(" "), fill: "none", stroke: "#C45D2C", "stroke-width": 2.0, "stroke-dasharray": "5 4" }));
  r2s.forEach((v, i) => {
    const p = svgEl("circle", { cx: X(i), cy: Yr(v), r: 4.3, fill: "#2C5EA8", stroke: "#FFF", "stroke-width": 1.2 });
    p.addEventListener("mousemove", ev => showTooltip(ev, `<strong>${tps[i]} (${useIgb})</strong><div class="tt-meta">R&sup2; = ${v.toFixed(3)} &middot; MAE = ${maes[i].toFixed(2)} kcal/mol</div>`));
    p.addEventListener("mouseleave", hideTooltip);
    svg.appendChild(p);
  });
  maes.forEach((v, i) => {
    const p = svgEl("circle", { cx: X(i), cy: Ym(v), r: 4.0, fill: "#C45D2C", stroke: "#FFF", "stroke-width": 1.2 });
    p.addEventListener("mousemove", ev => showTooltip(ev, `<strong>${tps[i]} (${useIgb})</strong><div class="tt-meta">MAE = ${v.toFixed(2)} kcal/mol &middot; R&sup2; = ${r2s[i].toFixed(3)}</div>`));
    p.addEventListener("mouseleave", hideTooltip);
    svg.appendChild(p);
  });
  svg.appendChild(svgEl("text", { x: padL+W/2, y: 15, "text-anchor": "middle", "font-size": 11, "font-weight": 700, fill: ink }, `${env === "implicit" ? "Implicit Solvent" : "Aqueous"} · ${useIgb}`));
  svg.appendChild(svgEl("text", { x: 14, y: padT+H/2, "text-anchor": "middle", "font-size": 11, "font-weight": 700, fill: "#2C5EA8", transform: `rotate(-90 14 ${padT+H/2})` }, "Pearson R²"));
  svg.appendChild(svgEl("text", { x: 448, y: padT+H/2, "text-anchor": "middle", "font-size": 11, "font-weight": 700, fill: "#C45D2C", transform: `rotate(90 448 ${padT+H/2})` }, "MAE (kcal/mol)"));
  svg.appendChild(svgEl("text", { x: padL+W/2, y: 308, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: ink }, "Trajectory Length"));
}

["bEnv","bIgb","bTp"].forEach(id => document.getElementById(id).addEventListener("change", () => { renderParity(); renderConvergence(); }));

// ═══════════════════════════════════════════════════════════════════════════
//  TAB 4: ANALYTICS & LITERATURE
// ═══════════════════════════════════════════════════════════════════════════
function renderBarChart(svgId, bins, color, xLabel, onClick=null) {
  const svg = document.getElementById(svgId);
  svg.innerHTML = "";
  const ink = getComputedStyle(document.documentElement).getPropertyValue("--ink").trim();
  const muted = getComputedStyle(document.documentElement).getPropertyValue("--ink-muted").trim();
  const gridCol = getComputedStyle(document.documentElement).getPropertyValue("--grid-line").trim();
  const padL = 42, padR = 16, padT = 18, padB = 46;
  const W = 460 - padL - padR, H = 250 - padT - padB;
  const maxV = Math.max(1, ...bins.map(b => b.v));
  const bw = W / bins.length;
  for (let i = 0; i <= 4; i++) {
    const val = Math.round(maxV * i / 4);
    const y = padT + H - (val / maxV) * H;
    svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: padL+W, y2: y, stroke: gridCol, "stroke-width": 0.7 }));
    svg.appendChild(svgEl("text", { x: padL-6, y: y+3.5, "text-anchor": "end", "font-size": 9.8, fill: muted }, String(val)));
  }
  bins.forEach((b, i) => {
    const bh = (b.v / maxV) * H;
    const x = padL + i * bw + bw * 0.14;
    const w = bw * 0.72;
    const rect = svgEl("rect", { x, y: padT + H - bh, width: w, height: bh, rx: 3, fill: b.c || color, style: onClick ? "cursor:pointer;" : "" });
    rect.addEventListener("mousemove", ev => showTooltip(ev, `<strong>${esc(b.lbl)}</strong><div class="tt-meta">${b.v} reactions</div>`));
    rect.addEventListener("mouseleave", hideTooltip);
    if (onClick) rect.addEventListener("click", () => onClick(b));
    svg.appendChild(rect);
    svg.appendChild(svgEl("text", { x: x + w/2, y: padT+H+13, "text-anchor": "middle", "font-size": 9.2, fill: muted }, b.lbl));
  });
  svg.appendChild(svgEl("line", { x1: padL, y1: padT+H, x2: padL+W, y2: padT+H, stroke: muted, "stroke-width": 1 }));
  svg.appendChild(svgEl("text", { x: padL+W/2, y: 240, "text-anchor": "middle", "font-size": 10.5, "font-weight": 600, fill: ink }, xLabel));
}

function renderHBarChart(svgId, items, onClick=null) {
  const svg = document.getElementById(svgId);
  svg.innerHTML = "";
  const ink = getComputedStyle(document.documentElement).getPropertyValue("--ink").trim();
  const muted = getComputedStyle(document.documentElement).getPropertyValue("--ink-muted").trim();
  const padL = 160, padR = 36, padT = 10, padB = 16;
  const W = 460 - padL - padR, H = 280 - padT - padB;
  const maxV = Math.max(1, ...items.map(x => x.v));
  const rowH = H / items.length;
  items.forEach((it, i) => {
    const y = padT + i * rowH + rowH * 0.16;
    const h = rowH * 0.68;
    const w = (it.v / maxV) * W;
    svg.appendChild(svgEl("text", { x: padL-8, y: y+h/2+3.5, "text-anchor": "end", "font-size": 9.6, fill: ink }, it.lbl.length > 26 ? it.lbl.slice(0,25)+"…" : it.lbl));
    const rect = svgEl("rect", { x: padL, y, width: w, height: h, rx: 3, fill: it.c || "#4878CF", style: onClick ? "cursor:pointer;" : "" });
    rect.addEventListener("mousemove", ev => showTooltip(ev, `<strong>${esc(it.lbl)}</strong><div class="tt-meta">${it.v} reactions${onClick ? " · click to filter" : ""}</div>`));
    rect.addEventListener("mouseleave", hideTooltip);
    if (onClick) rect.addEventListener("click", () => onClick(it));
    svg.appendChild(rect);
    svg.appendChild(svgEl("text", { x: padL+w+5, y: y+h/2+3.5, "font-size": 9.6, "font-weight": 700, fill: muted }, String(it.v)));
  });
}

function renderAnalytics() {
  // 1. |e.e.| histogram
  const eeBins = [];
  for (let lo = 0; lo < 100; lo += 10) {
    const hi = lo + 10;
    const cnt = RXNS.filter(r => r.ee_abs >= lo && (hi === 100 ? r.ee_abs <= hi : r.ee_abs < hi)).length;
    eeBins.push({ lbl: `${lo}-${hi}`, v: cnt, c: lo >= 80 ? "#2C5EA8" : lo >= 60 ? "#5B8AD4" : "#9BB7E2" });
  }
  renderBarChart("chartEe", eeBins, "#2C5EA8", "Absolute Enantiomeric Excess, |e.e.| (%)");

  // 2. Temperature grouped histogram
  const tRanges = [
    ["≤-10", -99, -10], ["0-10", -9, 10], ["20-25", 11, 25], ["36-40", 26, 40], ["50-55", 41, 55], ["≥65", 56, 200]
  ].map(([lbl, lo, hi]) => ({ lbl, v: RXNS.filter(r => r.temp >= lo && r.temp <= hi).length, c: "#C46D3B" }));
  renderBarChart("chartTemp", tRanges, "#C46D3B", "Experimental Reaction Temperature (°C)");

  // 3. Top 12 catalysts
  const catCnt = {};
  RXNS.forEach(r => catCnt[r.cat] = (catCnt[r.cat] || 0) + 1);
  const topCats = Object.entries(catCnt).sort((a,b) => b[1]-a[1]).slice(0, 12)
    .map(([lbl, v]) => ({ lbl, v, c: "#4878CF" }));
  renderHBarChart("chartCat", topCats, it => {
    document.getElementById("fCat").value = it.lbl;
    switchTab("browse");
    applyFilters();
  });

  // 4. Cluster + top solvents
  const clItems = [1,2,3,4,5].map(c => ({ lbl: `Cluster ${c} (${CLMETA[c].desc.split("/")[0].trim()})`, v: META.cluster_counts[c], c: CLMETA[c].color, isCl: c }));
  const solvCnt = {};
  RXNS.forEach(r => solvCnt[r.solv] = (solvCnt[r.solv] || 0) + 1);
  const topSolv = Object.entries(solvCnt).sort((a,b) => b[1]-a[1]).slice(0, 5)
    .map(([lbl, v]) => ({ lbl: `Solvent: ${lbl}`, v, c: "#6E7B8F", solv: lbl }));
  renderHBarChart("chartSolv", [...clItems, ...topSolv], it => {
    if (it.isCl) { document.getElementById("fCluster").value = String(it.isCl); switchTab("browse"); applyFilters(); }
    else if (it.solv) { document.getElementById("fSolv").value = it.solv; switchTab("browse"); applyFilters(); }
  });
}

// Literature table
document.getElementById("litTbody").innerHTML = LIT.map((L, idx) => `
  <tr>
    <td>${idx + 1}</td>
    <td><a href="https://doi.org/${esc(L.doi)}" target="_blank" rel="noopener">${esc(L.doi)}</a></td>
    <td class="num"><strong>${L.n}</strong></td>
    <td>${L.clusters.map(c => `<span class="badge badge-cl" style="background:${CLMETA[c].color}; margin-right:2px;">C${c}</span>`).join("")}</td>
    <td>${L.t_min === L.t_max ? `${L.t_min}` : `${L.t_min} to ${L.t_max}`}</td>
    <td>${L.ee_min.toFixed(0)}&ndash;${L.ee_max.toFixed(0)}%</td>
    <td>${L.rids.length ? L.rids.map(r => `<span class="badge badge-r" style="margin-right:2px;">${r}</span>`).join("") : "—"}</td>
    <td><button class="btn btn-sm" data-doi="${esc(L.doi)}">View (${L.n})</button></td>
  </tr>
`).join("");
document.querySelectorAll("#litTbody button[data-doi]").forEach(btn => btn.addEventListener("click", () => {
  document.getElementById("fReset").click();
  document.getElementById("fSearch").value = btn.dataset.doi;
  switchTab("browse");
  applyFilters();
}));

// ── Downloads ──
function exportBenchmarkCSV() {
  const { env, igb, tp, data } = getActiveBmk();
  const byId = Object.fromEntries(data.rows.map(r => [r.rid, r]));
  const lines = ["Reaction_ID,Catalyst,Solvent,Temp_C,ee_pct,ddE_MM,ddG_solv,ddG_calc,ddG_exp,abs_Error,Sign_Match"];
  for (const rm of RMETA) {
    const d = byId[rm.rid];
    lines.push([rm.rid, `"${rm.cat}"`, rm.solv_imp, rm.temp, rm.ee, d.ddE_MM, d.ddG_solv, d.ddG, rm.ddg_exp, Math.abs(d.ddG - rm.ddg_exp).toFixed(2), Math.sign(d.ddG) === Math.sign(rm.ddg_exp)].join(","));
  }
  downloadBlob(lines.join("\n"), `R1_R13_MMGBSA_${env}_${igb}_${tp}.csv`, "text/csv;charset=utf-8");
}
document.getElementById("btnDownloadAllCSV").addEventListener("click", () => downloadBlob(reactionsToCSV(RXNS), "Dirhodium_343_database.csv", "text/csv;charset=utf-8"));
document.getElementById("dlCsvFull").addEventListener("click", () => downloadBlob(reactionsToCSV(RXNS), "Dirhodium_343_database.csv", "text/csv;charset=utf-8"));
document.getElementById("btnExportFiltered").addEventListener("click", () => downloadBlob(reactionsToCSV(filteredList), `Dirhodium_filtered_${filteredList.length}.csv`, "text/csv;charset=utf-8"));
document.getElementById("dlJsonFull").addEventListener("click", () => downloadBlob(JSON.stringify({ meta: META, reactions: RXNS, r_meta: RMETA, benchmark: BMK, literature: LIT }, null, 2), "Dirhodium_343_full.json", "application/json;charset=utf-8"));
document.getElementById("btnExportBmkCSV").addEventListener("click", exportBenchmarkCSV);
document.getElementById("dlCsvBmk").addEventListener("click", exportBenchmarkCSV);

// ── Initial render ──
resetSpaceView();
renderSpace();
renderInspector();
applyFilters();
renderParity();
renderConvergence();
</script>
</body>
</html>
"""

html = (
    HTML_TEMPLATE
    .replace("__PAYLOAD_JSON__", json_str)
    .replace("__SVG_COUNT__", str(len(svg_map)))
    .replace("__SIL_CLUST__", f"{sil_clust:.3f}")
    .replace("__SIL_DISP__", f"{sil_disp:.3f}")
)
with open(OUT_HTML, "w", encoding="utf-8", newline="\n") as f:
    f.write(html)
print(f"WROTE: {OUT_HTML} ({len(html)/1024:.1f} KB)")
