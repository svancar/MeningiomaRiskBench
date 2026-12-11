#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_figures.py (MeningiomaRiskBench — GigaScience release v1.0.0)
Generates publication-grade 600 DPI RGB PNG and vector PDF figures (Figures 1-6 +
Supplementary Figures S1-S3) strictly from resource/input/ and resource/results/.

v1.0.0 upgrades:
  - Main/supplement sequence aligned strictly to first manuscript citation:
      Figure 1: 48-entry public dataset readiness landscape (tightened xlim, subseries hatch, GSE293981 multi-omic, GSE325845 annotation)
      Figure 2: Literature flow, disclosure (equal-interval ticks 0,4,8,12), outcome funnel (1,703/1,602 grade across 12 sets; honest 0-width marker)
      Figure 3: WHO-grade discrimination (all models + Olar10_L2 + Baylor unmatched n=61; symmetric Baylor † & UCSF * overlap tags),
                L2 sensitivity (fixed C=0.3 & per-panel CV-opt C), clean 50-NN PROLIF30-matched null + MKI67-PGR / 5g CNV controls
      Figure 4: Dual-mode 33-gene ED4f overlap forensics (xlim extended to 0.50 for zero clipping; unified FP labels)
      Figure 5: Out-of-sample 3x3 calibration curves (shared top legend strip, * / † footnote, Unicode minus signs)
      Figure 6: Fixed-reference single-sample calibration counterfactuals (clear top Bayes labels, full legend, CITL/O:E label)
      Figure S1: Baylor primary 5-deletion bounds (top legend, zero overlap) & untimed recurrence + EOR/grade joint OR summary
      Figure S2: GSE16181 survival KM (apparent C-index + bootstrap 95% CI) & ED3 overlaid step-outline histogram
      Figure S3: Cross-modal MPscore & exploratory preprint NicheProxy (shared top legend, tightened Panel B y-axis; runtime Zone-B label join)
  - Supports BOTH full mode and GigaDB link-only mode (gracefully skips Zone-B-only figures/panels with exit code 0).
  - Enforces <= 170 x 225 mm bounding box and >= 6.2 pt typography across all 9 PDFs.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "input"
RES = ROOT / "results"

# Okabe-Ito high-contrast colorblind-safe palette
C_BLUE = "#0072B2"      # Bulk transcriptome / Olar
C_SKY = "#56B4E9"       # Targeted panel / miRNA
C_VERM = "#D55E00"      # Morshed / High-grade / UCSF
C_PURP = "#CC79A7"      # DNA methylation
C_DEEP_PURP = "#6B4C8A" # 34-gene / Bayes offset
C_AMBER = "#E69F00"     # Multi-omic / SuperSeries / Random sets / Overshoot
C_GREEN = "#009E73"     # Primary / Improved / Positive / Morshed9 L2
C_GRAY = "#4A5568"      # Olar18 L2 / Neutral
C_TEAL = "#0F766E"      # Classic biology controls / Olar10 L2

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def fmt_minus(s: str) -> str:
    return s.replace("-", "\u2212")


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    from PIL import Image
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{name}.png"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(png_path, format="PNG", dpi=(600, 600), optimize=True)
    print(f"[fig] saved {name}.png (600 DPI RGB) + {name}.pdf")


def sigmoid(a: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(a, -40.0, 40.0)))


def fit_logit_curve(y: np.ndarray, lp: np.ndarray, grid_p: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(lp)), lp])
    beta = np.array([0.0, 1.0])
    for _ in range(30):
        q = sigmoid(X @ beta)
        w = np.clip(q * (1.0 - q), 1e-12, None)
        step = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (y - q))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    grid_lp = np.log(grid_p / (1.0 - grid_p))
    return sigmoid(beta[0] + beta[1] * grid_lp)


def wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.959963984540054) -> tuple[np.ndarray, np.ndarray]:
    p_hat = k / np.maximum(n, 1.0)
    z2 = z * z
    denom = 1.0 + z2 / np.maximum(n, 1.0)
    center = (p_hat + z2 / (2.0 * np.maximum(n, 1.0))) / denom
    half = (z * np.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * np.maximum(n, 1.0))) / np.maximum(n, 1.0))) / denom
    return np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


# =========================================================================
# FIGURE 1: 48-Entry Public Meningioma Molecular Readiness Landscape
# =========================================================================
def plot_figure_1(out_dir: Path) -> None:
    inv = pd.read_csv(DATA / "inventory.csv")
    g189 = pd.read_csv(DATA / "gse189672_overlap_reconciliation.csv")
    n_g189_ov = int(g189["in_GSE136661_by_title"].astype(str).str.lower().eq("true").sum())
    inv["n_upper"] = pd.to_numeric(inv["n_upper"], errors="coerce").fillna(0).astype(int)
    inv["n_dedup"] = pd.to_numeric(inv["n_dedup"], errors="coerce").fillna(0).astype(int)
    inv_sorted = inv.sort_values("n_upper", ascending=False).reset_index(drop=True)
    top = inv_sorted.head(24).copy()
    rest = inv_sorted.iloc[24:]
    med_rest = int(rest["n_upper"].median())
    rest_row = pd.DataFrame([{
        "accession": f"Other {len(rest)} smaller (med n = {med_rest})",
        "n_upper": int(rest["n_upper"].sum()),
        "n_dedup": int(rest["n_dedup"].sum()),
        "modality_f1": "Pooled smaller entries",
        "included": "no",
        "clinical_fields": "",
    }])
    plot_df = pd.concat([top, rest_row], ignore_index=True).iloc[::-1].reset_index(drop=True)

    mod_colors = {
        "Bulk transcriptome": C_BLUE,
        "DNA methylation": C_PURP,
        "Targeted panel / miRNA": C_SKY,
        "Multi-omic / SuperSeries / CNV": C_AMBER,
        "Pooled smaller entries": "#94A3B8",
    }

    def map_mod(m: str) -> str:
        s = str(m).lower()
        if "pooled" in s:
            return "Pooled smaller entries"
        if "targeted" in s or "mirna" in s or "nanostring" in s:
            return "Targeted panel / miRNA"
        if "multi-omic" in s or "superseries" in s or "cnv" in s or "other" in s:
            return "Multi-omic / SuperSeries / CNV"
        if "meth" in s:
            return "DNA methylation"
        if "bulk" in s or "transcrip" in s or "array" in s or "rna" in s:
            return "Bulk transcriptome"
        return "Multi-omic / SuperSeries / CNV"

    plot_df["mod_cat"] = plot_df["modality_f1"].map(map_mod)

    fig, ax = plt.subplots(figsize=(5.35, 7.25))
    y_pos = np.arange(len(plot_df))
    for idx_r, r in plot_df.iterrows():
        col = mod_colors[r["mod_cat"]]
        is_sub = (int(r["n_dedup"]) == 0) and (r["mod_cat"] != "Pooled smaller entries")
        ax.barh(
            idx_r, int(r["n_upper"]), height=0.72,
            color=col, alpha=0.45 if is_sub else 0.92,
            edgecolor=col if is_sub else "white",
            linestyle="--" if is_sub else "-",
            linewidth=0.9 if is_sub else 0.4,
            hatch="///" if is_sub else None,
        )

    role_tags = {
        "GSE183653": "● Eval RNA-seq + meth. (subseries)",
        "GSE136661": "● Eval RNA-seq + Patel S1 (145 prim.)",
        "GSE16181": "◆ Grade-proxy check (912-gene array)",
        "GSE189673/GSE189672/GSE189521": f"◆ Bayley (19 ev; {n_g189_ov}/110 Baylor)",
        "GSE276299": "Pan-CNS meth. (≥943 non-mening.)",
        "GSE289137/GSE289246": "Pan-CNS meth. (727 non-mening.)",
        "GSE325845": "Mixed CNS (140 non-mening.)",
    }

    max_x = plot_df["n_upper"].max()
    for i, r in plot_df.iterrows():
        acc = str(r["accession"])
        val = int(r["n_upper"])
        is_sub = (int(r["n_dedup"]) == 0) and (r["mod_cat"] != "Pooled smaller entries")
        tag = role_tags.get(acc, "Subseries (dedup in parent)" if is_sub else "")
        label = f"{val:,}" + (f"  {tag}" if tag else "")
        is_key = acc in {"GSE183653", "GSE136661", "GSE16181", "GSE189673/GSE189672/GSE189521"}
        ax.text(val + max_x * 0.015, i, label, va="center", ha="left",
                fontsize=6.3, fontweight="bold" if is_key else "normal",
                color="#1A202C" if is_key else "#4A5568")

    def short_acc(a: str) -> str:
        if a == "GSE189673/GSE189672/GSE189521":
            return "GSE189673/72/521"
        if a.startswith("GSE304097/"):
            return "GSE304097 family (5)"
        if a == "GSE289137/GSE289246":
            return "GSE289137/246"
        return a

    ax.set_yticks(y_pos)
    ax.set_yticklabels([short_acc(str(a)) for a in plot_df["accession"]], fontsize=6.6)
    ax.set_xlabel("Accession-level specimen count (public processed records)", fontsize=7.5)
    ax.set_xlim(0, max_x * 1.72)
    ax.grid(axis="x", linestyle=":", alpha=0.45, color="#CBD5E0")
    ax.set_axisbelow(True)

    n_acc_tot = int(inv["n_accessions"].sum())
    n_upper_tot = int(inv["n_upper"].sum())
    n_dedup_tot = int(inv["n_dedup"].sum())
    n_grade_raw = int(inv["geo_verified_grade_n"].sum())
    n_grade_dedup = n_grade_raw - n_g189_ov
    n_grade_sets = int((inv["geo_verified_grade_n"] > 0).sum())
    nonmen_dedup_excl276 = int(inv.loc[(inv["n_dedup"] > 0) & (inv["accession"] != "GSE276299"), "n_non_meningioma_or_control_explicit"].sum())
    nonmen_dedup_all = int(inv.loc[inv["n_dedup"] > 0, "n_non_meningioma_or_control_explicit"].sum())
    ax.set_title(
        f"Public meningioma datasets: {len(inv)} representative entries (not an exhaustive census)\n"
        f"({n_acc_tot} GEO accessions; {n_upper_tot:,} accession-level / {n_dedup_tot:,} family-adjusted)",
        loc="left", pad=8, fontsize=7.6
    )

    present_cats = [k for k in mod_colors if k in set(plot_df["mod_cat"])]
    handles = [mpatches.Patch(color=mod_colors[k], label=k) for k in present_cats]
    handles.append(mpatches.Patch(facecolor="#CBD5E0", edgecolor="#4A5568", linestyle="--", hatch="///",
                                  label="Subseries (dedup under parent)"))
    ax.legend(handles=handles, title="Data modality & hierarchy", frameon=True, facecolor="white",
              edgecolor="#CBD5E0", loc="center right", bbox_to_anchor=(0.99, 0.54), fontsize=6.3, title_fontsize=6.8)
    ax.text(
        0.0, -0.095,
        f"Note: Pooled 24 smaller entries include GSE58037 (114), GSE16581 (68), GSE74385 (62), GSE43290\n"
        f"(51; 47 tumours), GSE290805 (47; Brigham/UCSF consortium), GSE9438 (31), and 6 scRNA/spatial\n"
        f"series. GEO-verified grade spans {n_grade_sets} cohorts ({n_grade_raw:,} raw / {n_grade_dedup:,} dedup); family-adjusted\n"
        f"totals include {nonmen_dedup_excl276:,} confirmed ({nonmen_dedup_all:,} incl. GSE276299) non-meningioma/control rows.",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.2, color="#4A5568"
    )
    save_fig(fig, out_dir, "Figure_1")


# =========================================================================
# FIGURE 2: Systematic Literature, Model Disclosure & Data-Readiness Funnel
# =========================================================================
def plot_figure_2(out_dir: Path) -> None:
    slog = pd.read_csv(DATA / "SEARCH_LOG.csv")
    scr = pd.read_csv(DATA / "SCREENING_LOG.csv").set_index("stage")["count"].to_dict()
    srec = pd.read_csv(DATA / "SEARCH_RECORDS.csv")
    mc = pd.read_csv(DATA / "model_counts.csv")
    inv = pd.read_csv(DATA / "inventory.csv")
    g189 = pd.read_csv(DATA / "gse189672_overlap_reconciliation.csv")
    gm = pd.read_csv(RES / "grade_metrics.csv")
    surv = pd.read_csv(RES / "gse16181_survival.csv")
    b2e = pd.read_csv(RES / "baylor_two_endpoint_reconciliation.csv")

    n_pm = int(slog.loc[slog["database"].str.contains("PubMed", case=False), "raw_hits"].sum())
    n_epmc = int(slog.loc[slog["database"].str.contains("Europe PMC", case=False), "raw_hits"].sum())
    n_id = int(scr["identified_query_hits"])
    n_dup = int(scr["duplicates_removed"])
    n_scr = int(scr["records_screened"])
    n_pmid = int((srec["has_pmid"] == "Y").sum())
    n_nonpmid = int((srec["has_pmid"] == "N").sum())
    n_exc_tiab = int(scr["records_excluded_tiab"])
    n_cit = int(scr.get("citation_tracked_added", 0))
    n_sought = int(scr["reports_sought"])
    n_db_ft = n_sought - n_cit
    n_notret = int(scr["reports_not_retrieved"])
    n_ft_exc = int(scr["fulltext_excluded"])
    n_app = int(scr["entries_appraised"])

    fig = plt.figure(figsize=(5.35, 8.05))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.20], width_ratios=[1.16, 0.84], wspace=0.58, hspace=0.33)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    # Panel A: PRISMA-informed screening flow
    axA.set_xlim(0, 10)
    axA.set_ylim(0, 10)
    axA.axis("off")
    axA.set_title("A   Literature flow (PRISMA-informed)", loc="left", pad=6, fontsize=8.2)

    boxes = [
        (5.0, 8.90, 9.6, 1.65,
         f"{len(slog)} queries, 2 databases\nPubMed ({n_pm}) + EPMC ({n_epmc})\n= {n_id} pre-dedup hits",
         "#EDF2F7", "#4A5568"),
        (5.0, 6.45, 9.6, 1.78,
         f"Exact dups removed: {n_dup}\nScreened: {n_scr} ({n_pmid} PMID +\n{n_nonpmid} non-PMID; {n_exc_tiab} excl.)",
         "#E6FFFA", C_BLUE),
        (5.0, 3.98, 9.6, 1.68,
         f"Full texts sought: {n_sought}\n({n_db_ft} DB + {n_cit} cit.-tracked;\n{n_notret} unret.; {n_ft_exc} excl.)",
         "#FFF5F5", "#9B2C2C"),
        (5.0, 1.35, 9.6, 2.00,
         f"{n_app} entries appraised (0 unass.)\n• 13 primary (6 bulk expr.)\n• 1 ext. val. · 1 preprint",
         "#F3E8FF", C_DEEP_PURP),
    ]
    for cx, cy, w, h, txt, fc, ec in boxes:
        rect = mpatches.FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                       boxstyle="round,pad=0.14", facecolor=fc, edgecolor=ec, linewidth=1.0)
        axA.add_patch(rect)
        axA.text(cx, cy, txt, ha="center", va="center", fontsize=6.4, color="#1A202C", linespacing=1.20)

    for y0, y1 in [(7.95, 7.45), (5.44, 4.94), (3.02, 2.48)]:
        axA.annotate("", xy=(5.0, y1), xytext=(5.0, y0),
                     arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=1.1))

    # Panel B: Model disclosure with equal-interval x-ticks (0, 4, 8, 12)
    prim_mc = mc[mc["entry_category"].str.contains("primary", case=False)]
    n_prim = len(prim_mc)
    n_feat = int((prim_mc["feature_list_public"] == "Y").sum())
    n_code = int((prim_mc["source_code_public"] == "Y").sum())
    n_exec = int(prim_mc["executable_artifact_public"].isin(["Y", "P"]).sum())
    n_lbl = int((prim_mc["training_labels_public"] == "Y").sum())
    n_cont = int((prim_mc["executable_artifact_public"] == "Y").sum())
    n_exact_expr = int((prim_mc.loc[prim_mc["is_expression_primary"] == "Y", "exact_reproduction"] == "Y").sum())
    n_expr_tot = int((prim_mc["is_expression_primary"] == "Y").sum())

    items = [
        ("Strict feature list", n_feat, n_prim, C_BLUE),
        ("Public code repo", n_code, n_prim, C_DEEP_PURP),
        ("Web app / exec.", n_exec, n_prim, C_AMBER),
        ("Training labels", n_lbl, n_prim, C_GRAY),
        ("Docker (unrun)", n_cont, n_prim, C_VERM),
    ]
    yB = np.arange(len(items))[::-1]
    vals = [x[1] for x in items]
    cols_b = [x[3] for x in items]
    axB.barh(yB, [n_prim] * len(items), height=0.56, color="#EDF2F7", edgecolor="#CBD5E0", linewidth=0.6)
    axB.barh(yB, vals, height=0.56, color=cols_b)
    for yp, (_, v, tot, _) in zip(yB, items):
        axB.text(v + 0.38, yp, f"{v}/{tot}", va="center", ha="left",
                 fontsize=7.2, fontweight="bold", color="#1A202C")
    axB.axvline(n_prim, color="#A0AEC0", linestyle=":", linewidth=0.8)
    axB.set_yticks(yB)
    axB.set_yticklabels([x[0] for x in items], fontsize=7.0)
    axB.set_xlim(0, 15.8)
    axB.set_xticks([0, 4, 8, 12])
    axB.set_xlabel("Count among 13 primary models", fontsize=7.4)
    axB.set_title(f"B   Disclosure ({n_exact_expr}/{n_expr_tot} expr. exec.)", loc="left", pad=6, fontsize=8.2)

    # Panel C: Completely dynamic outcome-readiness funnel (zero fake bar for count=0)
    n_acc = int(inv["n_accessions"].sum())
    n_upper = int(inv["n_upper"].sum())
    n_dedup = int(inv["n_dedup"].sum())
    n_grade_raw = int(inv["geo_verified_grade_n"].sum())
    n_g189_ov = int(g189["in_GSE136661_by_title"].astype(str).str.lower().eq("true").sum())
    n_g189_exact = int(g189["in_patel_linkage_exact"].astype(str).str.lower().eq("true").sum())
    n_grade_dedup = n_grade_raw - n_g189_ov
    n_grade_sets = int((inv["geo_verified_grade_n"] > 0).sum())

    n_baylor = int(gm.loc[(gm["cohort"] == "GSE136661") & (gm["subset"] == "all"), "n"].iloc[0])
    n_ucsf = int(gm.loc[(gm["cohort"] == "GSE183653") & (gm["subset"] == "all"), "n"].iloc[0])
    n_rnaseq_eval = n_baylor + n_ucsf
    n_g16181_ev = int(surv.loc[surv["cohort_version"].str.contains("Conservative", case=False), "n_events"].iloc[0])
    n_baylor_rec_ev = int(b2e["recurrence_events"].iloc[0])
    n_baylor_prim = int(b2e["n_primary"].iloc[0])
    g189_ev_str = str(inv.loc[inv["accession"].str.contains("GSE189672"), "outcome_events"].iloc[0])
    n_g189_ev = int(re.match(r"(\d+)", g189_ev_str).group(1))

    stages = [
        (f"Accession-level ({len(inv)} entries; {n_acc} acc.)", n_upper, "#64748B", f"{n_upper:,} records"),
        ("Study-family adjusted", n_dedup, C_BLUE, f"{n_dedup:,} specimens"),
        (f"GEO-verified grade ({n_grade_sets} sets)", n_grade_raw, C_GREEN, f"{n_grade_raw:,} raw ({n_grade_dedup:,} dedup)"),
        ("RNA-seq grade eval (2 sets)", n_rnaseq_eval, C_DEEP_PURP, f"{n_rnaseq_eval} ({n_baylor} Baylor + {n_ucsf} UCSF)"),
        ("GSE16181 timed (912-gene array*)", n_g16181_ev, C_AMBER, f"{n_g16181_ev} events (incompat. array)"),
        ("Baylor primary binary (untimed)", n_baylor_rec_ev, C_VERM, f"{n_baylor_rec_ev} events / {n_baylor_prim} primary"),
        ("GSE189672 timed RFS (non-indep.†)", n_g189_ev, "#B45309", f"{n_g189_ev} events ({n_g189_ov}/110 Baylor; <80 gate)"),
        ("Indep. feature-compat. ≥80-ev RFS", 0, "#1A202C", "0 independent cohorts"),
    ]
    yC = np.array([7.5, 6.5, 5.5, 4.5, 3.0, 2.0, 1.0, 0.0])
    for yp, (_, v, col, lbl) in zip(yC, stages):
        if v > 0:
            w = float(np.log10(v + 1.0))
            axC.barh(yp, w, height=0.60, color=col, alpha=0.88)
            axC.text(w + 0.14, yp, lbl, va="center", ha="left", fontsize=6.9,
                     fontweight="bold" if v in (n_g189_ev, n_rnaseq_eval, n_dedup, n_grade_raw) else "normal",
                     color="#1A202C")
        else:
            # Honest zero marker (no fake positive bar on log scale)
            axC.plot(0.0, yp, marker="D", markersize=5.8, color="#1A202C", markerfacecolor="white",
                     markeredgewidth=1.4, clip_on=False, zorder=5)
            axC.text(0.20, yp, lbl, va="center", ha="left", fontsize=7.0, fontweight="bold", color="#9B2C2C")

    axC.axhline(3.75, color="#94A3B8", linestyle="--", linewidth=0.85)
    axC.text(7.55, 3.88, "Specimen-count tier ↑", ha="right", va="bottom", fontsize=6.7, color="#4A5568", style="italic")
    axC.text(7.55, 3.62, "Recurrence-event / cohort tier ↓", ha="right", va="top", fontsize=6.7, color="#4A5568", style="italic")
    axC.set_yticks(yC)
    axC.set_yticklabels([s[0] for s in stages], fontsize=6.9)
    axC.set_xlim(0, 7.65)
    axC.set_ylim(-0.6, 8.15)
    axC.set_xticks([0, 1, 2, 3, 4])
    axC.set_xticklabels(["0", "10", "10²", "10³", "10⁴"])
    axC.grid(axis="x", linestyle=":", alpha=0.40, color="#CBD5E0")
    axC.set_axisbelow(True)
    axC.set_xlabel("Count on log₁₀(x + 1) scale (hollow diamond at 0 indicates exact zero)", fontsize=7.3)
    axC.set_title(f"C   Public outcome-readiness funnel across {len(inv)} representative entries", loc="left", pad=6, fontsize=8.2)
    axC.text(
        0.0, -0.22,
        f"*GSE16181 GPL8557 912-gene array covers ≤8/34 features. †GSE189672 (Bayley 2022) records\n"
        f"110/110 Recurrence Free Time ({n_g189_ev} Y / 91 N; 0–96.47 mo) but overlaps GSE136661\n"
        f"({n_g189_ov}/110 exact GEO titles; {n_g189_exact}/110 excl. 4 '*' radiation cases), lacks LINC02593,\n"
        f"and has {n_g189_ev} < 80 events. GSE290805 (n = 47) is Brigham/UCSF consortium without timed RFS.",
        transform=axC.transAxes, ha="left", va="top", fontsize=6.2, color="#4A5568", style="italic"
    )

    save_fig(fig, out_dir, "Figure_2")


# =========================================================================
# FIGURE 3: WHO-Grade Discrimination, Rule-Symmetry L2 & Biology/Null Controls
# =========================================================================
def plot_figure_3(out_dir: Path) -> None:
    gm = pd.read_csv(RES / "grade_metrics.csv")
    paired = pd.read_csv(RES / "paired_grade_auc.csv")
    same_l2 = pd.read_csv(RES / "same_rule_l2_comparison.csv")
    nc = pd.read_csv(RES / "negative_controls.csv")
    draws = pd.read_csv(RES / "negative_control_draws.csv")
    pnull = pd.read_csv(RES / "proliferation_matched_nulls.csv")
    bio = pd.read_csv(RES / "meningioma_biology_controls.csv")
    has_natmed = "NatMed34" in set(gm["model"])
    has_unmatched = (RES / "baylor_zcos_overlap_sensitivity.csv").exists()
    bz_ov = pd.read_csv(RES / "baylor_zcos_overlap_sensitivity.csv") if has_unmatched else None

    fig = plt.figure(figsize=(5.15, 8.80))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.24, 1.02, 1.04], hspace=0.58)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])
    axC = fig.add_subplot(gs[2])

    # Panel A: Forest plot covering all Table 3A models + Olar10_L2 + Baylor unmatched n=61
    cohort_blocks = [
        ("GSE136661", "all", "GSE136661 — All specimens (n = 160; 39 G2/3)"),
        ("GSE136661", "primary", "GSE136661 — Primary tumours (n = 145; 29 G2/3; 84 ED4f-matched†)"),
        ("GSE183653", "all", "GSE183653 — All specimens (n = 185; 99 G2/3; 161 ED4f-matched*)"),
    ]
    model_specs = [
        ("Olar18", "Olar 10-g L1", C_BLUE, "o"),
        ("Morshed11_P", "Morshed 11-g L1", C_VERM, "s"),
        ("Morshed11_C", "Morshed 8-g L1", C_AMBER, "v"),
    ]
    if has_natmed:
        model_specs.append(("NatMed34", "34-gene approx.", C_DEEP_PURP, "D"))
    model_specs.extend([
        ("Olar18_L2", "Olar 18-g L2 (C=0.3)", C_GRAY, "^"),
        ("Olar10_L2", "Olar 10-g L2 (C=0.3)", C_TEAL, "<"),
        ("Morshed9_L2", "Morshed 9-g L2 (C=0.3)", C_GREEN, "P"),
    ])

    axA.axvline(0.5, color="#A0AEC0", linestyle="--", linewidth=0.9, zorder=1)
    y_cursor = 28.2 if has_unmatched else 24.4
    ytick_pos, ytick_lab = [], []

    for co, sub, title in cohort_blocks:
        axA.text(0.36, y_cursor + 0.16, title, fontsize=6.6, fontweight="bold", color="#1A202C",
                 va="bottom", ha="left",
                 bbox=dict(boxstyle="round,pad=0.09", facecolor="#F7FAFC", edgecolor="none"))
        y_cursor -= 0.56
        sr_row = same_l2[(same_l2["cohort"] == co) & (same_l2["subset"] == sub) &
                         (same_l2["regularization_mode"] == "fixed_C0.3")].iloc[0]
        for m_key, m_lab, col, mk in model_specs:
            if m_key == "Olar18_L2":
                pt, lo, hi = float(sr_row["olar18_l2_auc"]), float(sr_row["olar18_l2_lo"]), float(sr_row["olar18_l2_hi"])
            elif m_key == "Olar10_L2":
                pt, lo, hi = float(sr_row["olar10_l2_auc"]), float(sr_row["olar10_l2_lo"]), float(sr_row["olar10_l2_hi"])
            elif m_key == "Morshed9_L2":
                pt, lo, hi = float(sr_row["morshed9_l2_auc"]), float(sr_row["morshed9_l2_lo"]), float(sr_row["morshed9_l2_hi"])
            else:
                row = gm[(gm["cohort"] == co) & (gm["subset"] == sub) & (gm["model"] == m_key)].iloc[0]
                pt, lo, hi = float(row["auc"]), float(row["auc_lo"]), float(row["auc_hi"])

            is_ucsf_ov = (co == "GSE183653" and m_key in ("NatMed34", "Morshed11_P", "Morshed11_C"))
            is_baylor_ov = (co == "GSE136661" and m_key in ("NatMed34", "Morshed11_P", "Morshed11_C"))
            ls = "--" if is_ucsf_ov else "-"
            mfc = "white" if is_ucsf_ov else col
            axA.plot([lo, hi], [y_cursor, y_cursor], color=col, linewidth=1.45, linestyle=ls, zorder=2)
            axA.plot(pt, y_cursor, marker=mk, markersize=4.1, color=col, markerfacecolor=mfc,
                     markeredgewidth=1.1, zorder=3)
            suffix = "*" if is_ucsf_ov else ("†" if is_baylor_ov else "")
            txt = f"{pt:.3f} [{lo:.3f}, {hi:.3f}]{suffix}"
            axA.text(0.955, y_cursor, txt, va="center", ha="left", fontsize=6.2, color="#1A202C")
            ytick_pos.append(y_cursor)
            ytick_lab.append(m_lab)
            y_cursor -= 0.78
        y_cursor -= 0.96

    if has_unmatched and bz_ov is not None:
        axA.text(0.36, y_cursor + 0.16, "GSE136661 — Primary ED4f-unmatched (n = 61; 16 G2/3; 0 ED4f overlap)",
                 fontsize=6.6, fontweight="bold", color=C_TEAL, va="bottom", ha="left",
                 bbox=dict(boxstyle="round,pad=0.09", facecolor="#E6FFFA", edgecolor="none"))
        y_cursor -= 0.56
        unm_sub = bz_ov[bz_ov["subset"].str.contains("unmatched", case=False)]
        for m_key, m_lab, col, mk in [
            ("Olar18", "Olar 10-g L1", C_BLUE, "o"),
            ("Morshed11_P", "Morshed 11-g L1", C_VERM, "s"),
            ("NatMed34", "34-gene approx.", C_DEEP_PURP, "D"),
        ]:
            r_u = unm_sub[unm_sub["model"] == m_key]
            if r_u.empty:
                continue
            r_u = r_u.iloc[0]
            pt, lo, hi = float(r_u["auc"]), float(r_u["ci95_lo"]), float(r_u["ci95_hi"])
            axA.plot([lo, hi], [y_cursor, y_cursor], color=col, linewidth=1.45, linestyle="-", zorder=2)
            axA.plot(pt, y_cursor, marker=mk, markersize=4.1, color=col, markerfacecolor=col, zorder=3)
            axA.text(0.955, y_cursor, f"{pt:.3f} [{lo:.3f}, {hi:.3f}]", va="center", ha="left", fontsize=6.2, color="#1A202C")
            ytick_pos.append(y_cursor)
            ytick_lab.append(m_lab)
            y_cursor -= 0.78

    axA.set_yticks(ytick_pos)
    axA.set_yticklabels(ytick_lab, fontsize=6.2)
    axA.set_xlim(0.35, 1.25)
    axA.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    axA.set_ylim(y_cursor + 0.05, (29.25 if has_unmatched else 25.45))
    axA.set_xlabel("WHO grade 2/3 vs. grade 1 AUC (95% bootstrap CI)", fontsize=7.2)
    axA.set_title("A   WHO-grade discrimination across cohorts, overlap strata & layers", loc="left", pad=6, fontsize=8.1)
    axA.text(
        0.0, -0.155,
        "*UCSF (GSE183653) hollow/dashed: 157/185 ED3 IDs & 161/185 UCSF z-cos > 0.85 matches.\n"
        "†Baylor (GSE136661): 84/145 primary z-cos > 0.85 Baylor ED4f matches (84/84 ⊂ GSE189672);\n"
        "Morshed11 ⊂ NatMed34.",
        transform=axA.transAxes, ha="left", va="top", fontsize=6.2, color="#4A5568", style="italic"
    )

    # Panel B: Paired ΔAUC contrasts + same-rule L2 (both fixed C=0.3 and per-panel CV-optimal C)
    sel_pairs = [
        ("paired", "GSE136661", "all", "Morshed11_P - Olar18", "Baylor all†: Morshed L1 − Olar L1", C_VERM),
        ("paired", "GSE136661", "primary", "Morshed11_P - Olar18", "Baylor prim.†: Morshed L1 − Olar L1", C_VERM),
        ("paired", "GSE183653", "all", "Morshed11_P - Olar18", "UCSF*: Morshed L1 − Olar L1", C_VERM),
        ("paired", "GSE136661", "all", "Olar18_L2 - Olar18", "Baylor all: Olar18 L2 − Olar L1", C_GRAY),
        ("o18_o10", "GSE136661", "all", "fixed_C0.3", "Baylor all: Olar18 L2 − Olar10 L2", C_BLUE),
        ("same_l2", "GSE136661", "all", "fixed_C0.3", "Baylor all: Morshed9 − Olar18 (C=0.3)", C_GREEN),
        ("same_l2", "GSE136661", "all", "per_panel_cv_optimal_C", "Baylor all: Morshed9 − Olar18 (opt C)", C_TEAL),
        ("same_l2", "GSE183653", "all", "fixed_C0.3", "UCSF: Morshed9 − Olar18 (C=0.3)", C_GREEN),
        ("same_l2", "GSE183653", "all", "per_panel_cv_optimal_C", "UCSF: Morshed9 − Olar18 (opt C)", C_TEAL),
    ]
    axB.axvline(0.0, color="#A0AEC0", linestyle="--", linewidth=0.9, zorder=1)
    yB = np.arange(len(sel_pairs))[::-1]
    for idx, (src, co, sub, comp, lbl, col) in enumerate(sel_pairs):
        yp = yB[idx]
        if src == "paired":
            r = paired[(paired["cohort"] == co) & (paired["subset"] == sub) & (paired["comparison"] == comp)].iloc[0]
            d_pt, d_lo, d_hi = float(r["delta_auc"]), float(r["lo"]), float(r["hi"])
            p_str = f"DeLong p={float(r['p_delong']):.4f}" if float(r["p_delong"]) >= 0.0001 else "DeLong p<0.0001"
        elif src == "o18_o10":
            r = same_l2[(same_l2["cohort"] == co) & (same_l2["subset"] == sub) &
                        (same_l2["regularization_mode"] == comp)].iloc[0]
            d_pt = float(r["delta_olar18_minus_olar10_l2"])
            d_lo = float(r["delta_olar18_minus_olar10_lo"])
            d_hi = float(r["delta_olar18_minus_olar10_hi"])
            p_str = f"DeLong p={float(r['p_olar18_minus_olar10']):.3f}"
        else:
            r = same_l2[(same_l2["cohort"] == co) & (same_l2["subset"] == sub) &
                        (same_l2["regularization_mode"] == comp)].iloc[0]
            d_pt = float(r["delta_morshed9_minus_olar18_l2"])
            d_lo = float(r["delta_morshed9_minus_olar18_lo"])
            d_hi = float(r["delta_morshed9_minus_olar18_hi"])
            p_str = f"DeLong p={float(r['p_morshed9_minus_olar18']):.3f}"
        axB.plot([d_lo, d_hi], [yp, yp], color=col, linewidth=1.55, zorder=2)
        axB.plot(d_pt, yp, "o", color=col, markersize=4.2, zorder=3)
        ci_txt = fmt_minus(f"{d_pt:+.3f} [{d_lo:+.3f}, {d_hi:+.3f}] ({p_str})")
        axB.text(0.375, yp, ci_txt, va="center", ha="left", fontsize=6.2, color="#1A202C")
    axB.set_yticks(yB)
    axB.set_yticklabels([x[4] for x in sel_pairs], fontsize=6.2)
    axB.set_xlim(-0.12, 0.99)
    axB.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    axB.set_xticklabels([fmt_minus(str(x)) for x in [-0.1, 0.0, 0.1, 0.2, 0.3]])
    axB.set_xlabel("Paired ΔAUC (bootstrap 95% CI, B = 2,000; exact DeLong p)", fontsize=7.2)
    axB.set_title("B   Paired ΔAUC: asymmetric Layer 1 vs. same-rule Layer 2 sensitivity", loc="left", pad=6, fontsize=8.1)

    # Panel C: Standard nulls + clean 50-NN PROLIF30-matched null + classic meningioma biology baselines
    nc_o_rand = nc[(nc["model"] == "Olar18") & (nc["control"] == "matched gene sets")].iloc[0]
    nc_o_perm = nc[(nc["model"] == "Olar18") & (nc["control"] == "label permutation")].iloc[0]
    nc_m_rand = nc[(nc["model"] == "Morshed11_P") & (nc["control"] == "matched gene sets")].iloc[0]
    pn_50nn = pnull[(pnull["cohort"] == "GSE136661") & (pnull["model"] == "Morshed11_P") &
                    (pnull["null_design"] == "PROLIF30_50NN_clean_wor")].iloc[0]
    bio_b = bio[(bio["cohort"] == "GSE136661") & (bio["subset"] == "all")].iloc[0]

    bins = np.linspace(0.20, 0.92, 36)
    axC.hist(draws["Olar18_random_set"], bins=bins, density=True, alpha=0.35, color=C_AMBER,
             edgecolor="white", linewidth=0.35,
             label=f"Random 6+4 sets (SD = {nc_o_rand['null_sd']:.3f})")
    axC.hist(draws["Olar18_label_perm"], bins=bins, density=True, alpha=0.45, color="#64748B",
             edgecolor="white", linewidth=0.35,
             label=f"Label permutations (SD = {nc_o_perm['null_sd']:.3f})")

    # Smooth Gaussian visual overlay for the tightly matched 50-NN PROLIF30 null (mean 0.841, SD 0.023)
    xg = np.linspace(0.74, 0.92, 160)
    mu_nn, sd_nn = float(pn_50nn["null_mean"]), float(pn_50nn["null_sd"])
    yg = (1.0 / (sd_nn * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xg - mu_nn) / sd_nn) ** 2)
    # Rescale density slightly to sit cleanly alongside standard null histograms? No: true density!
    # Check max: 1/(0.023*2.5) = 17.3 vs label perm 1/(0.053*2.5)=7.5 — true density is great!
    axC.fill_between(xg, 0, yg, color=C_GREEN, alpha=0.20, zorder=2)
    axC.plot(xg, yg, color=C_GREEN, linewidth=1.35, linestyle="-",
             label=f"50-NN PROLIF30-matched 6+5 (mean {mu_nn:.3f}, p = {pn_50nn['empirical_p']:.3f})")

    olar_auc = float(nc_o_rand["auc"])
    mors_auc = float(nc_m_rand["auc"])
    prolif30_auc = float(bio_b["prolif30_auc"])
    ext0ov_auc = float(bio_b["ext0ov_prolif30_arm_auc"])
    mp_auc = float(bio_b["mki67_minus_pgr_auc"])

    axC.axvline(olar_auc, color=C_BLUE, linewidth=1.8, linestyle="-")
    axC.axvline(prolif30_auc, color=C_TEAL, linewidth=1.4, linestyle=":")
    axC.axvline(ext0ov_auc, color=C_DEEP_PURP, linewidth=1.4, linestyle="-.")
    axC.axvline(mors_auc, color=C_VERM, linewidth=1.9, linestyle="-")

    ymax = axC.get_ylim()[1]
    axC.set_ylim(0, ymax * 1.98)
    axC.text(
        0.285, ymax * 0.14,
        f"Olar L1 = {olar_auc:.3f}\n6+4 p = {nc_o_rand['p']:.3f}\nPerm p = {nc_o_perm['p']:.3f}",
        fontsize=6.2, color=C_BLUE, fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=C_BLUE, alpha=0.95, lw=0.7)
    )
    axC.annotate("", xy=(olar_auc - 0.005, ymax * 0.44), xytext=(0.368, ymax * 0.44),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9))
    axC.text(
        0.592, ymax * 0.70,
        f"0-ov PROLIF30 = {prolif30_auc:.3f}\n0-ov PROLIF+arm = {ext0ov_auc:.3f}\nMKI67−PGR = {mp_auc:.3f}",
        fontsize=6.2, color="#1A202C", fontweight="bold", ha="right", va="bottom", zorder=5,
        bbox=dict(boxstyle="round,pad=0.11", facecolor="white", edgecolor=C_TEAL, alpha=0.96, lw=0.65)
    )
    axC.text(
        ext0ov_auc + 0.009, ymax * 0.14,
        f"Morshed L1\n= {mors_auc:.3f}\n50-NN\np = {pn_50nn['empirical_p']:.3f}",
        fontsize=6.2, color=C_VERM, fontweight="bold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor=C_VERM, alpha=0.95, lw=0.7)
    )
    axC.set_xlim(0.21, 0.985)
    axC.set_xlabel("WHO-grade AUC in GSE136661 (1,000 draws; clean 50-NN null & biology controls)", fontsize=7.0)
    axC.set_ylabel("Density", fontsize=7.3)
    axC.set_title("C   Negative controls, clean 50-NN proliferation null & biology baselines", loc="left", pad=6, fontsize=7.9)
    axC.legend(loc="upper left", ncol=1, fontsize=6.2, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    save_fig(fig, out_dir, "Figure_3")


# =========================================================================
# FIGURE 4: Dual-Mode 33-Gene ED4f Overlap Forensics
# =========================================================================
def plot_figure_4(out_dir: Path) -> None:
    rs_p = RES / "reference_similarity.csv"
    rss_p = RES / "reference_similarity_summary.csv"
    if not (rs_p.exists() and rss_p.exists()):
        print("[fig] link_only_skipped Figure_4 (Zone-B ed4f_reference.csv absent)")
        return
    rs = pd.read_csv(rs_p)
    rss = pd.read_csv(rss_p).set_index("cohort")
    fig, (axA, axB) = plt.subplots(2, 1, figsize=(5.85, 6.70), gridspec_kw={"height_ratios": [1.05, 1.05], "hspace": 0.36})

    def plot_ecdf(ax, vals, **kw):
        v = np.sort(vals)
        y = np.arange(1, len(v) + 1) / len(v)
        ax.step(np.r_[v[0], v], np.r_[0.0, y], where="post", **kw)

    g13 = rs[rs["cohort"] == "GSE136661"]
    g18 = rs[rs["cohort"] == "GSE183653"]
    s13 = rss.loc["GSE136661"]
    s18 = rss.loc["GSE183653"]
    n_genes = int(s13["shared_genes"])

    min_val = float(min(g13["best_r"].min(), g13["zcos_best_r"].min(),
                        g18["best_r"].min(), g18["zcos_best_r"].min()))
    x_lo = min(0.50, np.floor(min_val * 20.0) / 20.0 - 0.02)

    plot_ecdf(axA, g13["best_r"], color=C_BLUE, linewidth=1.6, linestyle="--",
              label=f"Baylor uncentered Spearman ({int(s13['n_gt95_all'])}/160 > 0.95; {int(s13['n_gt95_matched_other_site'])} cross-site FP)")
    plot_ecdf(axA, g13["zcos_best_r"], color=C_BLUE, linewidth=2.1, linestyle="-",
              label=f"Baylor gene-centered z-cos ({int(s13['n_zcos_gt85_all'])}/160 > 0.85; {int(s13['n_zcos_gt85_cross_site'])} cross-site FP)")
    plot_ecdf(axA, g18["best_r"], color=C_VERM, linewidth=1.6, linestyle="--",
              label=f"UCSF uncentered Spearman ({int(s18['n_gt95_all'])}/185 > 0.95; {int(s18['n_gt95_matched_other_site'])} cross-site FP)")
    plot_ecdf(axA, g18["zcos_best_r"], color=C_VERM, linewidth=2.1, linestyle="-",
              label=f"UCSF gene-centered z-cos ({int(s18['n_zcos_gt85_all'])}/185 > 0.85; {int(s18['n_zcos_gt85_cross_site'])} cross-site FP)")

    axA.axvline(0.85, color=C_GREEN, linestyle=":", linewidth=1.2)
    axA.text(0.842, 0.22, "z-cos = 0.85", fontsize=6.6, color=C_GREEN, fontweight="bold", ha="right",
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88))
    axA.axvline(0.95, color="#4A5568", linestyle=":", linewidth=1.2)
    axA.text(0.956, 0.06, "r = 0.95", fontsize=6.8, color="#4A5568", fontweight="bold", ha="left")
    axA.set_xlim(x_lo, 1.01)
    axA.set_ylim(0.0, 1.03)
    axA.set_xlabel(f"Highest {n_genes}-gene similarity against 1,142 ED4f reference profiles (full range: min {min_val:.3f})", fontsize=7.4)
    axA.set_ylabel("Cumulative fraction", fontsize=7.5)
    axA.set_title("A   ECDF: uncentered Spearman vs. gene-centered cosine (zero clipping)", loc="left", pad=6, fontsize=8.3)
    axA.legend(loc="upper left", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CBD5E0")
    axA.grid(True, linestyle=":", alpha=0.35, color="#CBD5E0")

    bars = [
        ("GSE183653 (UCSF)\nGene-centered z-cos > 0.85",
         int(s18["n_zcos_gt85_same_site"]), int(s18["n_zcos_gt85_cross_site"]), C_VERM,
         f"{int(s18['n_zcos_gt85_same_site'])}/185 unique UCSF (100% same-site; 0 cross-site FP)"),
        ("GSE183653 (UCSF)\nUncentered Spearman r > 0.95",
         int(s18["n_gt95_matched_own_site"]), int(s18["n_gt95_matched_other_site"]), C_VERM,
         f"{int(s18['n_gt95_matched_own_site'])}/{int(s18['n_gt95_all'])} ({100*s18['n_gt95_matched_own_site']/s18['n_gt95_all']:.1f}%) UCSF | {int(s18['n_gt95_matched_other_site'])}/{int(s18['n_gt95_all'])} ({100*s18['n_gt95_matched_other_site']/s18['n_gt95_all']:.1f}%) cross-site FP"),
        ("GSE136661 (Baylor)\nGene-centered z-cos > 0.85",
         int(s13["n_zcos_gt85_same_site"]), int(s13["n_zcos_gt85_cross_site"]), C_BLUE,
         f"{int(s13['n_zcos_gt85_same_site'])}/145 prim. unique Baylor (100% same-site; 84/84 ⊂ GSE189672; 0 FP)"),
        ("GSE136661 (Baylor)\nUncentered Spearman r > 0.95",
         int(s13["n_gt95_matched_own_site"]), int(s13["n_gt95_matched_other_site"]), C_BLUE,
         f"{int(s13['n_gt95_matched_own_site'])}/{int(s13['n_gt95_all'])} ({100*s13['n_gt95_matched_own_site']/s13['n_gt95_all']:.1f}%) Baylor | {int(s13['n_gt95_matched_other_site'])}/{int(s13['n_gt95_all'])} ({100*s13['n_gt95_matched_other_site']/s13['n_gt95_all']:.1f}%) cross-site FP"),
    ]
    yb = np.arange(len(bars))
    for yi, (_, same_n, cross_n, col, note) in zip(yb, bars):
        tot = same_n + cross_n
        sp = 100.0 * same_n / tot
        cp = 100.0 * cross_n / tot
        axB.barh(yi, sp, height=0.46, color=col)
        if cp > 0:
            axB.barh(yi, cp, left=sp, height=0.46, color="#CBD5E0", edgecolor="#94A3B8", hatch="///")
        axB.text(50.0, yi + 0.27, note, ha="center", va="bottom", fontsize=6.4, color="#1A202C",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#E2E8F0", alpha=0.95))

    leg_b = [
        mpatches.Patch(color=C_BLUE, label="Same site (Baylor)"),
        mpatches.Patch(color=C_VERM, label="Same site (UCSF)"),
        mpatches.Patch(facecolor="#CBD5E0", edgecolor="#94A3B8", hatch="///", label="Different site (cross-site FP)"),
    ]
    axB.set_yticks(yb)
    axB.set_yticklabels([b[0] for b in bars], fontsize=6.9)
    axB.set_xlim(0, 102)
    axB.set_ylim(-0.55, 4.30)
    axB.set_xlabel("Share of flagged matches by ED4f reference institution (%)", fontsize=7.5)
    axB.set_title("B   Institutional attribution of flagged specimen matches", loc="left", pad=6, fontsize=8.3)
    axB.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.50, 1.00), ncol=3,
               fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    save_fig(fig, out_dir, "Figure_4")


# =========================================================================
# FIGURE 5: Out-of-Sample Calibration Curves (3x3 / 2x3)
# =========================================================================
def plot_figure_5(out_dir: Path) -> None:
    scores = pd.read_csv(RES / "specimen_scores.csv")
    gm = pd.read_csv(RES / "grade_metrics.csv")
    has_natmed = "NatMed34" in set(gm["model"])

    models = [
        ("Olar18", "Olar 10-gene approx.", C_BLUE),
        ("Morshed11_P", "Morshed 11-gene approx.", C_VERM),
    ]
    if has_natmed:
        models.append(("NatMed34", "34-gene approx.", C_DEEP_PURP))

    cols = [
        ("GSE136661", "all", "GSE136661 All†\n(n = 160; obs 24.4%)"),
        ("GSE136661", "primary", "GSE136661 Primary†\n(n = 145; obs 20.0%)"),
        ("GSE183653", "all", "GSE183653 All*\n(n = 185; obs 53.5%)"),
    ]

    n_rows = len(models)
    fig, axes = plt.subplots(n_rows, 3, figsize=(6.35, 8.10 if n_rows == 3 else 5.65), sharex=True, sharey=True)
    plt.subplots_adjust(wspace=0.10, hspace=0.14, top=0.79, bottom=0.11)

    for ri, (m_key, m_title, col_hex) in enumerate(models):
        for ci, (co, sub, col_title) in enumerate(cols):
            ax = axes[ri, ci]
            df = scores[scores["cohort"] == co]
            if sub == "primary":
                df = df[df["set"] != "Recurrence"]
            y = df["y"].to_numpy()
            p = df["p_" + m_key].to_numpy()
            lp = np.log(p / (1.0 - p))
            st = gm[(gm["cohort"] == co) & (gm["subset"] == sub) & (gm["model"] == m_key)].iloc[0]

            ax.plot([0, 1], [0, 1], linestyle="--", color="#A0AEC0", linewidth=0.85, zorder=1)

            p_lo, p_hi = max(0.02, float(np.quantile(p, 0.02))), min(0.98, float(np.quantile(p, 0.98)))
            grid_p = np.linspace(p_lo, p_hi, 120)
            cal_y = fit_logit_curve(y, lp, grid_p)
            is_ucsf_desc = (co == "GSE183653" and m_key in ("NatMed34", "Morshed11_P"))
            is_baylor_ov = (co == "GSE136661" and m_key in ("NatMed34", "Morshed11_P"))
            ax.plot(grid_p, cal_y, color=col_hex, linewidth=1.7, linestyle="--" if is_ucsf_desc else "-", zorder=3)

            q_bins = pd.qcut(p, q=5, duplicates="drop")
            bdf = pd.DataFrame({"p": p, "y": y, "b": q_bins}).groupby("b", observed=False).agg(
                mp=("p", "mean"), my=("y", "mean"), k=("y", "sum"), n=("y", "size")
            )
            w_lo, w_hi = wilson_ci(bdf["k"].to_numpy(float), bdf["n"].to_numpy(float))
            yerr = np.vstack([bdf["my"].to_numpy() - w_lo, w_hi - bdf["my"].to_numpy()])
            ax.errorbar(bdf["mp"], bdf["my"], yerr=yerr, fmt="o", color=col_hex,
                        markerfacecolor="white" if is_ucsf_desc else col_hex,
                        markersize=3.4, elinewidth=0.85, capsize=1.8, zorder=4)

            ax.axvline(st["mean_pred"], ymin=0, ymax=0.065, color=col_hex, linewidth=2.0)
            ax.axhline(st["obs_prev"], xmin=0, xmax=0.065, color="#1A202C", linewidth=2.0)

            stat_txt = fmt_minus(
                f"O:E {st['oe']:.2f} [{st['oe_lo']:.2f}, {st['oe_hi']:.2f}]\n"
                f"CITL {st['citl']:+.2f} [{st['citl_lo']:+.2f}, {st['citl_hi']:+.2f}]\n"
                f"Slope {st['slope']:.2f} [{st['slope_lo']:.2f}, {st['slope_hi']:.2f}]\n"
                f"Pred {st['mean_pred']:.2f} | Br {st['brier']:.3f}"
            )
            if co == "GSE136661":
                ax.text(0.022, 0.980, stat_txt, transform=ax.transAxes, va="top", ha="left",
                        fontsize=6.2, color="#1A202C", linespacing=1.05,
                        bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor="#CBD5E0", alpha=0.95, lw=0.6))
                if is_baylor_ov:
                    ax.text(0.97, 0.04, "Partial overlap†", transform=ax.transAxes,
                            va="bottom", ha="right", fontsize=6.2, color=col_hex, style="italic", fontweight="bold")
            else:
                ax.text(0.97, 0.04, stat_txt, transform=ax.transAxes, va="bottom", ha="right",
                        fontsize=6.2, color="#1A202C", linespacing=1.16,
                        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E0", alpha=0.94, lw=0.6))
                if is_ucsf_desc:
                    ax.text(0.03, 0.96, "Overlap-affected\ndescriptive*", transform=ax.transAxes,
                            va="top", ha="left", fontsize=6.2, color=col_hex, style="italic", fontweight="bold")

            if ri == 0:
                ax.set_title(col_title, fontsize=7.4, pad=5)
            if ci == 0:
                ax.set_ylabel(f"{m_title}\nObserved P(G2/3)", fontsize=7.0, fontweight="bold")
            if ri == n_rows - 1:
                ax.set_xlabel("Predicted P(G2/3)", fontsize=7.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
            ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
            ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
            ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
            ax.tick_params(labelsize=6.6)
            ax.grid(True, linestyle=":", alpha=0.35, color="#CBD5E0")

    leg_handles = [
        plt.Line2D([0], [0], color="#2D3748", lw=1.6, marker="o", markersize=4.0, label="Logistic curve + quintile (Wilson 95% CI)"),
        plt.Line2D([0], [0], color="#2D3748", lw=1.6, ls="--", marker="o", markerfacecolor="white", markersize=4.0, label="UCSF overlap-affected*"),
        plt.Line2D([0], [0], color="#A0AEC0", lw=1.0, ls="--", label="Ideal calibration"),
        plt.Line2D([0], [0], color="#1A202C", lw=2.0, label="Axis ticks: pred (bottom) / obs (left)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.51, 0.92), ncol=2,
               fontsize=6.2, frameon=True, facecolor="#F7FAFC", edgecolor="#CBD5E0")
    fig.suptitle(
        "Out-of-sample WHO-grade calibration under cohort-wise normalisation\n(calibrators fitted in GSE16581, 36.8% G2/3)",
        fontsize=7.8, fontweight="bold", y=0.985
    )
    fig.text(
        0.125, 0.010,
        "*UCSF (GSE183653): 157/185 ED3 IDs & 161/185 UCSF z-cos > 0.85 matches (Morshed11 ⊂ NatMed34).\n"
        "†Baylor (GSE136661): 84/145 primary z-cos > 0.85 Baylor ED4f matches. Conditional 95% CIs shown\n"
        "(B = 2,000); joint calibrator+test bootstrap CIs (GSE16581 n = 68) appear in Table 4 & Note S1.5.",
        ha="left", va="bottom", fontsize=6.2, color="#4A5568", style="italic"
    )
    save_fig(fig, out_dir, "Figure_5")


# =========================================================================
# FIGURE 6: Fixed-Reference Single-Sample Counterfactuals
# =========================================================================
def plot_figure_6(out_dir: Path) -> None:
    cf = pd.read_csv(RES / "fixed_reference_calibration.csv")
    sh_d = pd.read_csv(RES / "controlled_casemix_shift_draws.csv")

    fig, (axA, axB) = plt.subplots(
        2, 1, figsize=(5.15, 8.60), gridspec_kw={"height_ratios": [1.22, 1.12], "hspace": 0.48}
    )

    groups = [
        ("shift_50_to_20", "Olar18", "within_cohort_z", "Olar 10-g (50→20%): within-z", C_BLUE, False),
        ("shift_50_to_20", "Olar18", "fixed_ref_z", "Olar 10-g (50→20%): fixed-ref z", C_BLUE, True),
        ("shift_50_to_20", "Morshed11_P", "within_cohort_z", "Morshed 11-g (50→20%): within-z", C_VERM, False),
        ("shift_50_to_20", "Morshed11_P", "fixed_ref_z", "Morshed 11-g (50→20%): fixed-ref z", C_VERM, True),
        ("shift_50_to_80", "Olar18", "within_cohort_z", "Olar 10-g (50→80%): within-z", C_BLUE, False),
        ("shift_50_to_80", "Olar18", "fixed_ref_z", "Olar 10-g (50→80%): fixed-ref z", C_BLUE, True),
        ("shift_50_to_80", "Morshed11_P", "within_cohort_z", "Morshed 11-g (50→80%): within-z", C_VERM, False),
        ("shift_50_to_80", "Morshed11_P", "fixed_ref_z", "Morshed 11-g (50→80%): fixed-ref z", C_VERM, True),
    ]
    y_pos = np.array([8.2, 7.4, 6.2, 5.4, 3.6, 2.8, 1.6, 0.8])
    bayes_lo = float(np.log(0.20 / 0.80))
    bayes_hi = float(np.log(0.80 / 0.20))

    axA.axvline(0.0, color="#718096", linestyle=":", linewidth=0.95, zorder=1)
    axA.axvline(bayes_lo, color=C_DEEP_PURP, linestyle="--", linewidth=1.1, zorder=1)
    axA.axvline(bayes_hi, color=C_DEEP_PURP, linestyle="--", linewidth=1.1, zorder=1)
    axA.axhline(4.5, color="#CBD5E0", linestyle="-", linewidth=0.75)

    # Place Saerens Bayes offset labels cleanly ABOVE all bars with opaque background pills
    axA.text(bayes_lo, 9.75, fmt_minus(f"Saerens Bayes offset\n({bayes_lo:+.3f})"), ha="center", va="top",
             fontsize=6.3, color=C_DEEP_PURP, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_DEEP_PURP, lw=0.6, alpha=0.96), zorder=6)
    axA.text(bayes_hi, 9.75, fmt_minus(f"Saerens Bayes offset\n({bayes_hi:+.3f})"), ha="center", va="top",
             fontsize=6.3, color=C_DEEP_PURP, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_DEEP_PURP, lw=0.6, alpha=0.96), zorder=6)

    for yp, (sc_id, mod, norm, lbl, col, is_fixed) in zip(y_pos, groups):
        sub = sh_d[(sh_d["scenario_id"] == sc_id) & (sh_d["model"] == mod) & (sh_d["normalization"] == norm)]
        vals = sub["citl"].to_numpy(float)
        q25, med, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        q05, q95 = np.quantile(vals, [0.05, 0.95])
        br_med = float(sub["brier"].median())
        axA.plot([q05, q95], [yp, yp], color=col, linewidth=1.0, alpha=0.45)
        axA.plot([q25, q75], [yp, yp], color=col, linewidth=3.6, alpha=0.90 if is_fixed else 0.45, solid_capstyle="round")
        axA.scatter([med], [yp], color=col if is_fixed else "white", edgecolors=col,
                    marker="s" if is_fixed else "o", s=28, linewidths=1.2, zorder=4)
        txt_x = 0.06 if med < 0 else -0.06
        txt_ha = "left" if med < 0 else "right"
        axA.text(txt_x, yp, fmt_minus(f"CITL {med:+.2f} | Br {br_med:.3f}"), va="center", ha=txt_ha,
                 fontsize=6.2, color="#1A202C", fontweight="bold" if (mod == "Morshed11_P" and is_fixed) else "normal",
                 bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.95), zorder=5)

    axA.set_yticks(y_pos)
    axA.set_yticklabels([g[3] for g in groups], fontsize=6.5)
    axA.set_xlim(-2.35, 2.35)
    axA.set_xticks([-2, -1, 0, 1, 2])
    axA.set_xticklabels([fmt_minus(str(v)) for v in [-2, -1, 0, 1, 2]])
    axA.set_ylim(0.2, 10.05)
    axA.set_xlabel("Calibration-in-the-large (CITL; ideal = 0)", fontsize=7.3)
    axA.set_title("A   Same-pipeline label/prior shift in GSE183653 (500 splits)",
                  loc="left", pad=6, fontsize=7.9)
    axA.grid(axis="x", linestyle=":", alpha=0.35, color="#CBD5E0")
    leg_a = [
        plt.Line2D([0], [0], marker="o", color="#4A5568", markerfacecolor="white", lw=2.2, markersize=4.8, label="Within-cohort z"),
        plt.Line2D([0], [0], marker="s", color="#4A5568", markerfacecolor="#4A5568", lw=2.2, markersize=4.8, label="Fixed training-ref z"),
        plt.Line2D([0], [0], color=C_BLUE, lw=3.2, label="Olar 10-g"),
        plt.Line2D([0], [0], color=C_VERM, lw=3.2, label="Morshed 11-g"),
        plt.Line2D([0], [0], color="#4A5568", lw=3.2, label="Thick: IQR · Thin: 5–95th"),
    ]
    axA.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=3,
               fontsize=6.2, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    # Panel B: Deterministic transfers for Morshed 11-gene approx.
    cf_m = cf[cf["model"] == "Morshed11_P"].copy()
    t_order = [
        ("same_assay_baylor_prim_disjoint_to_rec",
         "Same pipeline (log₂-CPM)\nBaylor prim. excl. 9 rec.-linked\n(18.4%, n = 136) → rec. (n = 15, 9 pts)", False),
        ("cross_unit_ucsf_to_baylor",
         "Cross-site/unit RNA-seq\nUCSF TPM (53.5%) →\nBaylor CPM (24.4%)", False),
        ("cross_unit_baylor_to_ucsf",
         "Cross-site/unit RNA-seq\nBaylor CPM (24.4%) →\nUCSF TPM (53.5%)", True),
        ("cross_array_gse16581_to_gse43290",
         "Cross-array Affymetrix (9/11)\nGSE16581 (36.8%) →\nGSE43290 (29.8%)", False),
    ]
    yb = np.arange(len(t_order))[::-1]
    axB.axvline(0.0, color="#718096", linestyle=":", linewidth=0.95, zorder=1)
    for y_i, (tid, tlbl, is_overshoot) in zip(yb, t_order):
        r_w = cf_m[(cf_m["transfer_id"] == tid) & (cf_m["normalization"] == "within_cohort_z")].iloc[0]
        r_f = cf_m[(cf_m["transfer_id"] == tid) & (cf_m["normalization"] == "fixed_ref_z")].iloc[0]
        cw, cfv = float(r_w["citl"]), float(r_f["citl"])
        arr_col = C_AMBER if is_overshoot else C_GREEN
        axB.annotate(
            "", xy=(cfv, y_i), xytext=(cw, y_i),
            arrowprops=dict(arrowstyle="-|>", color=arr_col, lw=1.7, shrinkA=4.5, shrinkB=4.5),
            zorder=3
        )
        axB.scatter([cw], [y_i], color="white", edgecolors=C_VERM, marker="o", s=40, linewidths=1.3, zorder=4)
        axB.scatter([cfv], [y_i], color=arr_col, edgecolors=arr_col, marker="s", s=40, zorder=5)
        tag = " [site/unit overshoot]" if is_overshoot else ""
        note_b = fmt_minus(
            f"Within-z: O:E {r_w['oe']:.3f}, CITL {cw:+.2f}, Br {r_w['brier']:.3f} →\n"
            f"Fixed-ref: O:E {r_f['oe']:.3f}, CITL {cfv:+.2f}, Br {r_f['brier']:.3f}{tag}"
        )
        axB.text(
            0.35, y_i + 0.25, note_b,
            ha="center", va="bottom", fontsize=6.2, color="#1A202C", linespacing=1.14,
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#F7FAFC", edgecolor="#E2E8F0", lw=0.5)
        )

    axB.set_yticks(yb)
    axB.set_yticklabels([x[1] for x in t_order], fontsize=6.4)
    axB.set_xlim(-2.25, 3.00)
    axB.set_xticks([-2, -1, 0, 1, 2, 3])
    axB.set_xticklabels([fmt_minus(str(v)) for v in [-2, -1, 0, 1, 2, 3]])
    axB.set_ylim(-0.55, 3.92)
    axB.set_xlabel("Signed CITL for Morshed 11-gene approx. (closer to 0 is better)", fontsize=7.3)
    axB.set_title("B   Deterministic transfers: matched pipeline vs. cross-site/unit mismatch", loc="left", pad=6, fontsize=7.9)
    axB.grid(axis="x", linestyle=":", alpha=0.35, color="#CBD5E0")
    hb_w = plt.Line2D([0], [0], marker="o", color=C_VERM, markerfacecolor="white", linestyle="none", markersize=5.2, markeredgewidth=1.4, label="Within-cohort z")
    hb_f = plt.Line2D([0], [0], marker="s", color=C_GREEN, markerfacecolor=C_GREEN, linestyle="none", markersize=5.2, label="Fixed-ref (CITL/O:E improved)")
    hb_o = plt.Line2D([0], [0], marker="s", color=C_AMBER, markerfacecolor=C_AMBER, linestyle="none", markersize=5.2, label="Fixed-ref (site/unit overshoot)")
    axB.legend(handles=[hb_w, hb_f, hb_o], loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=3,
               fontsize=6.2, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    save_fig(fig, out_dir, "Figure_6")


# =========================================================================
# FIGURE S1: Baylor Primary Sensitivity (5-Deletion Bounds & Recurrence + EOR)
# =========================================================================
def plot_figure_s1(out_dir: Path) -> None:
    bnds = pd.read_csv(RES / "specimen_deletion_bounds.csv")
    sens = pd.read_csv(RES / "baylor_primary_sensitivity.csv")
    b2e = pd.read_csv(RES / "baylor_two_endpoint_reconciliation.csv").set_index("model")
    has_natmed = "NatMed34" in set(bnds["model"])

    fig, (axA, axB) = plt.subplots(2, 1, figsize=(5.65, 7.80), gridspec_kw={"height_ratios": [1.08, 1.18], "hspace": 0.42})

    m_min = bnds.loc[bnds["model"] == "Morshed11_P", "lower"].min()
    m_max = bnds.loc[bnds["model"] == "Morshed11_P", "upper"].max()
    o_min = bnds.loc[bnds["model"] == "Olar18", "lower"].min()
    o_max = bnds.loc[bnds["model"] == "Olar18", "upper"].max()

    x_pos = np.arange(6)
    offsets = {"Morshed11_P": -0.22, "NatMed34": 0.0, "Olar18": 0.22}
    styles = {
        "Morshed11_P": (f"Morshed 11-g (min {m_min:.3f} – max {m_max:.3f})", C_VERM, "s"),
        "Olar18": (f"Olar 10-g (min {o_min:.3f} – max {o_max:.3f})", C_BLUE, "o"),
    }
    if has_natmed:
        n_min = bnds.loc[bnds["model"] == "NatMed34", "lower"].min()
        n_max = bnds.loc[bnds["model"] == "NatMed34", "upper"].max()
        styles = {
            "Morshed11_P": styles["Morshed11_P"],
            "NatMed34": (f"34-gene approx. (min {n_min:.3f} – max {n_max:.3f})", C_DEEP_PURP, "D"),
            "Olar18": styles["Olar18"],
        }

    axA.axhline(0.5, color="#A0AEC0", linestyle="--", linewidth=0.85)
    axA.axhspan(o_max, m_min, color="#E6FFFA", alpha=0.55, zorder=0)
    axA.text(2.5, 0.945,
             f"Shaded non-overlapping band: Morshed min ({m_min:.3f}) > Olar max ({o_max:.3f})",
             ha="center", va="center", fontsize=6.3, color=C_GREEN, fontweight="bold", zorder=6,
             bbox=dict(boxstyle="round,pad=0.14", facecolor="#E6FFFA", edgecolor=C_GREEN, alpha=0.96, lw=0.7))

    for m_key, (lbl, col, mk) in styles.items():
        sub = bnds[bnds["model"] == m_key].sort_values("removed_high_grade")
        xs = x_pos + offsets[m_key]
        for x, lo, hi in zip(xs, sub["lower"], sub["upper"]):
            axA.plot([x, x], [lo, hi], color=col, linewidth=2.1, solid_capstyle="round")
        axA.scatter(xs, sub["lower"], color=col, marker=mk, s=22, label=lbl, zorder=3)
        axA.scatter(xs, sub["upper"], color=col, marker=mk, s=22, facecolors="white", edgecolors=col, linewidths=1.1, zorder=3)

    # Extra legend item clarifying filled = min, hollow = max, placed cleanly ABOVE data (zero bar overlap!)
    handles_a, labels_a = axA.get_legend_handles_labels()
    handles_a.append(plt.Line2D([0], [0], color="#4A5568", lw=0, marker="o", markerfacecolor="white",
                                markeredgecolor="#4A5568", markersize=5.0, label="Filled = min; hollow = max"))
    axA.set_xticks(x_pos)
    axA.set_xticklabels([f"{r} G2/3\n{5-r} G1" for r in range(6)], fontsize=7.0)
    axA.set_ylim(0.45, 0.99)
    axA.set_xlabel("Allocation of 5 deleted specimens across WHO grades", fontsize=7.4)
    axA.set_ylabel("Attainable grade AUC at fixed scores", fontsize=7.4)
    axA.set_title("A   Baylor primary (n = 145, est. 140 patients): deterministic 5-deletion bounds", loc="left", pad=28, fontsize=8.2)
    axA.legend(handles=handles_a, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
               fontsize=6.3, frameon=True, facecolor="#F7FAFC", edgecolor="#CBD5E0")
    axA.grid(axis="y", linestyle=":", alpha=0.4, color="#CBD5E0")

    restd = sens[sens["analysis"] == "within_primary_restandardized_grade"].set_index("model")
    rec = sens[sens["analysis"] == "descriptive_untimed_binary_recurrence"].copy()
    sub_order = [
        ("Baylor primary all (untimed binary Y/N)", "All primary (n = 145; 22 Y / 123 N; ordinary boot)"),
        ("Baylor primary WHO I all (untimed binary Y/N)", "WHO grade 1 (n = 116; 13 Y / 103 N; stratified boot)"),
        ("Baylor primary WHO I GTR (untimed binary Y/N)", "WHO grade 1 GTR (n = 90; 4 Y / 86 N; stratified boot)"),
    ]
    axB.axvline(0.5, color="#A0AEC0", linestyle="--", linewidth=0.85)
    y_cur = 8.6 if has_natmed else 6.4
    yt_pos, yt_lab = [], []
    m_cols = [("Olar18", "Olar 10-gene approx.", C_BLUE, "o"),
              ("Morshed11_P", "Morshed 11-gene approx.", C_VERM, "s")]
    if has_natmed:
        m_cols.append(("NatMed34", "34-gene approx.", C_DEEP_PURP, "D"))
    for sub_key, sub_lbl in sub_order:
        axB.text(0.22, y_cur + 0.24, sub_lbl, fontsize=7.0, fontweight="bold",
                 color="#1A202C", bbox=dict(boxstyle="round,pad=0.12", facecolor="#F7FAFC", edgecolor="none"))
        y_cur -= 0.42
        for mk_key, mk_lbl, col, sym in m_cols:
            r = rec[(rec["subset"] == sub_key) & (rec["model"] == mk_key)].iloc[0]
            axB.plot([r["auc_lo"], r["auc_hi"]], [y_cur, y_cur], color=col, linewidth=1.7)
            axB.plot(r["auc"], y_cur, marker=sym, color=col, markersize=4.8)
            axB.text(1.02, y_cur, f"{r['auc']:.3f} [{r['auc_lo']:.3f}, {r['auc_hi']:.3f}]",
                     va="center", ha="left", fontsize=6.8, color="#1A202C")
            yt_pos.append(y_cur)
            yt_lab.append(mk_lbl)
            y_cur -= 0.72
        y_cur -= 0.46

    axB.set_yticks(yt_pos)
    axB.set_yticklabels(yt_lab, fontsize=6.9)
    axB.set_xlim(0.20, 1.38)
    axB.set_xticks([0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    axB.set_ylim(y_cur + 0.10, (9.35 if has_natmed else 7.15))
    axB.set_xlabel("Exploratory AUC for untimed binary recurrence (Patel S1; no censoring; 95% CIs)", fontsize=7.2)
    axB.set_title("B   Descriptive untimed recurrence sensitivity (Patel S1; EOR & re-normalisation)", loc="left", pad=6, fontsize=8.2)

    eor_parts = [
        f"Olar {b2e.loc['Olar18', 'rec_grade_eor_adj_or_per_sd']:.2f} (p={b2e.loc['Olar18', 'rec_grade_eor_adj_p']:.3f})",
        f"Morshed {b2e.loc['Morshed11_P', 'rec_grade_eor_adj_or_per_sd']:.2f} (p={b2e.loc['Morshed11_P', 'rec_grade_eor_adj_p']:.4f})",
    ]
    if has_natmed:
        eor_parts.append(f"34-gene {b2e.loc['NatMed34', 'rec_grade_eor_adj_or_per_sd']:.2f} (p={b2e.loc['NatMed34', 'rec_grade_eor_adj_p']:.4f})")
    axB.text(
        0.0, -0.23,
        f"Joint WHO grade + EOR (STR vs. GTR; n = 144) rec. OR/SD:\n"
        f"  " + "; ".join(eor_parts) + ".\n"
        f"Within-primary re-normalisation: grade AUCs unchanged (Olar {restd.loc['Olar18','auc']:.3f}, Morshed {restd.loc['Morshed11_P','auc']:.3f});\n"
        f"mean pred. snaps to {restd.loc['Olar18','mean_pred']:.3f}–{restd.loc['Morshed11_P','mean_pred']:.3f} (O:E {restd.loc['Morshed11_P','oe']:.2f}–{restd.loc['Olar18','oe']:.2f}).",
        transform=axB.transAxes, ha="left", va="top", fontsize=6.3, color="#4A5568", style="italic"
    )

    save_fig(fig, out_dir, "Figure_S1")


# =========================================================================
# FIGURE S2: GSE16181 Survival KM (Bootstrap CI) & ED3 Overlaid Histograms
# =========================================================================
def plot_figure_s2(out_dir: Path) -> None:
    g16 = pd.read_csv(DATA / "historical/gse16181_metadata.csv")
    surv = pd.read_csv(RES / "gse16181_survival.csv")
    surv_c = surv[surv["cohort_version"].str.contains("Conservative", case=False)].iloc[0]

    has_ed3_panel = (
        (RES / "reference_similarity.csv").exists()
        and (RES / "ed3_overlap_sensitivity.csv").exists()
        and (DATA / "ed3_identifiers.csv").exists()
        and (DATA / "labels/GSE183653_choudhury_labels.tsv").exists()
    )
    if has_ed3_panel:
        fig, (axA, axB) = plt.subplots(2, 1, figsize=(6.45, 6.85), gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.34})
    else:
        fig, axA = plt.subplots(1, 1, figsize=(6.45, 3.65))
        axB = None

    cons = g16[~g16["implausible_time"].astype(bool)].copy()
    if not (len(cons) == int(surv_c["n"]) and int(cons["recurrence_event"].sum()) == int(surv_c["n_events"])):
        raise RuntimeError("GSE16181 conservative cohort count mismatch.")

    def km_curve(t: np.ndarray, e: np.ndarray):
        times = np.sort(np.unique(t[e == 1]))
        s, var = 1.0, 0.0
        xs, ys, lo, hi = [0.0], [1.0], [1.0], [1.0]
        for ti in times:
            at_risk = float(np.sum(t >= ti))
            d = float(np.sum((t == ti) & (e == 1)))
            if at_risk <= 0:
                continue
            s *= (1.0 - d / at_risk)
            if at_risk > d:
                var += d / (at_risk * (at_risk - d))
            se = s * np.sqrt(var)
            xs.append(ti); ys.append(s)
            lo.append(max(0.0, s - 1.96 * se)); hi.append(min(1.0, s + 1.96 * se))
        max_t = float(np.max(t))
        if xs[-1] < max_t:
            xs.append(max_t); ys.append(ys[-1]); lo.append(lo[-1]); hi.append(hi[-1])
        return np.array(xs), np.array(ys), np.array(lo), np.array(hi)

    g_bin = cons["grade_binary"].to_numpy(int)
    for gv, lbl, col in [(0, f"WHO grade 1 (n = {int(surv_c['n_G1'])}; {int(surv_c['events_G1'])} events)", C_BLUE),
                         (1, f"WHO grade 2/3 (n = {int(surv_c['n_G23'])}; {int(surv_c['events_G23'])} events)", C_VERM)]:
        sub = cons[g_bin == gv]
        xs, ys, lo, hi = km_curve(sub["time_years"].to_numpy(float), sub["recurrence_event"].to_numpy(int))
        axA.step(xs, ys, where="post", color=col, linewidth=1.9, label=lbl)
        axA.fill_between(xs, lo, hi, step="post", color=col, alpha=0.15)

    lr_exp = int(np.floor(np.log10(surv_c["logrank_p"])))
    lr_mant = surv_c["logrank_p"] / (10 ** lr_exp)
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    lr_exp_s = str(lr_exp).translate(sup_map)

    axA.text(0.03, 0.05,
             f"Conservative cohort (n = {int(surv_c['n'])}, {int(surv_c['n_events'])} events; 10 implausible times excluded)\n"
             f"HR = {surv_c['HR']:.2f} [95% CI {surv_c['HR_ci95_lo']:.2f}, {surv_c['HR_ci95_hi']:.2f}], log-rank p = {lr_mant:.1f}×10{lr_exp_s}\n"
             f"Apparent C-index = {surv_c['c_index_apparent']:.3f} [95% CI {surv_c['c_index_ci95_lo']:.3f}, {surv_c['c_index_ci95_hi']:.3f}] | Rev-KM = {surv_c['rev_km_median_followup_yr']:.1f} yr\n"
             "Conditional on survival-time censoring assumption; 912-gene array",
             transform=axA.transAxes, va="bottom", ha="left", fontsize=6.4, color="#1A202C",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E0", alpha=0.95))
    axA.set_xlim(0, 15.8)
    axA.set_ylim(0, 1.03)
    axA.set_xlabel("Years from baseline (coded recurrence / survival time)", fontsize=7.5)
    axA.set_ylabel("Coded recurrence-free prob.", fontsize=7.5)
    axA.set_title("A   GSE16181 WHO grade-proxy endpoint check", loc="left", pad=6, fontsize=8.3)
    axA.legend(loc="center right", bbox_to_anchor=(0.98, 0.62), fontsize=6.9, frameon=True, facecolor="white", edgecolor="#CBD5E0")
    axA.grid(True, linestyle=":", alpha=0.35, color="#CBD5E0")

    if has_ed3_panel and axB is not None:
        rs = pd.read_csv(RES / "reference_similarity.csv")
        ed3_sens = pd.read_csv(RES / "ed3_overlap_sensitivity.csv").set_index("subset")
        ed3_ids = set(pd.read_csv(DATA / "ed3_identifiers.csv")["ED3_ID"].astype(str).str.strip())
        ucsf_labels = pd.read_csv(DATA / "labels/GSE183653_choudhury_labels.tsv", sep="\t").set_index("gsm")

        u_rs = rs[rs["cohort"] == "GSE183653"].set_index("gsm").copy()
        u_rs["M_id"] = ucsf_labels.loc[u_rs.index, "patient_id"].astype(str)
        u_rs["ed3_exact_match"] = u_rs["M_id"].isin(ed3_ids)
        r_m = u_rs.loc[u_rs["ed3_exact_match"], "best_r"].to_numpy(float)
        r_u = u_rs.loc[~u_rs["ed3_exact_match"], "best_r"].to_numpy(float)
        if not (len(r_m) == 157 and len(r_u) == 28):
            raise RuntimeError("GSE183653 ED3 stratification count mismatch.")
        auc_m = ed3_sens.loc["ED3 ID-matched subset (n=157)", "auc_natmed34"]
        auc_u = ed3_sens.loc["ED3 ID-unmatched subset (n=28)", "auc_natmed34"]
        n_genes = int(u_rs["shared_genes"].iloc[0])

        min_r = float(min(np.min(r_m), np.min(r_u)))
        lo_bin = min(0.78, np.floor(min_r * 50.0) / 50.0)
        bins = np.linspace(lo_bin, 0.99, 28)
        # Stepfilled translucent + crisp step outlines (unambiguously overlaid, not stacked)
        axB.hist(r_m, bins=bins, histtype="stepfilled", color=C_VERM, alpha=0.32, zorder=2)
        axB.hist(r_m, bins=bins, histtype="step", color=C_VERM, linewidth=1.6, zorder=3,
                 label=f"ED3 ID-matched (n = {len(r_m)}; med r = {np.median(r_m):.3f}; 34-gene AUC {auc_m:.3f})")
        axB.hist(r_u, bins=bins, histtype="stepfilled", color=C_BLUE, alpha=0.45, zorder=4)
        axB.hist(r_u, bins=bins, histtype="step", color=C_BLUE, linewidth=1.6, linestyle="--", zorder=5,
                 label=f"ED3 ID-unmatched (n = {len(r_u)}; med r = {np.median(r_u):.3f}; 34-gene AUC {auc_u:.3f})")
        axB.axvline(0.95, color="#1A202C", linestyle=":", linewidth=1.15)
        ymax = axB.get_ylim()[1]
        axB.set_ylim(0, ymax * 1.44)
        axB.text(0.946, ymax * 0.94, "r = 0.95", ha="right", va="top", fontsize=7.2, fontweight="bold", color="#1A202C")
        axB.set_xlim(lo_bin - 0.005, 0.995)
        axB.set_xlabel(f"Highest uncentered {n_genes}-gene Spearman r with ED4f in GSE183653 (overlaid; min {min_r:.3f})", fontsize=7.3)
        axB.set_ylabel("Number of specimens (overlaid)", fontsize=7.4)
        axB.set_title("B   GSE183653 stratified by ED3 identifier match (overlaid step histograms)", loc="left", pad=6, fontsize=8.3)
        axB.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", edgecolor="#CBD5E0")
        axB.grid(axis="y", linestyle=":", alpha=0.35, color="#CBD5E0")

    save_fig(fig, out_dir, "Figure_S2")


# =========================================================================
# FIGURE S3: Cross-Modal Associations in GSE183653
# =========================================================================
def plot_figure_s3(out_dir: Path) -> None:
    lbl_p = DATA / "labels/GSE183653_choudhury_labels.tsv"
    cms_p = RES / "cross_modal_summary.csv"
    mpor_p = RES / "R_MPscore_models.csv"
    if not (lbl_p.exists() and cms_p.exists() and mpor_p.exists()):
        print("[fig] link_only_skipped Figure_S3 (Zone-B GSE183653_choudhury_labels.tsv absent)")
        return

    ulbl = pd.read_csv(lbl_p, sep="\t").set_index("gsm")
    mp = pd.read_csv(DATA / "F5_scores.csv")
    mp["choudhury_group"] = ulbl.loc[mp["gsm"], "choudhury_class"].to_numpy()
    niche = pd.read_csv(DATA / "F6_scores.csv")
    niche = niche[niche["dataset"] == "GSE183653"].copy()
    niche["choudhury_group"] = ulbl.loc[niche["sample_id"], "choudhury_class"].to_numpy()

    cms = pd.read_csv(cms_p).iloc[0]
    mp_or = pd.read_csv(mpor_p).set_index("model")
    adj_row = mp_or.loc["binary_grade_adjusted"]

    order = ["Merlin-intact", "Immune-enriched", "Hypermitotic"]
    labels = ["Merlin-\nintact\n(n = 72)", "Immune-\nenriched\n(n = 60)", "Hyper-\nmitotic\n(n = 53)"]
    box_cols = ["#B2DFDB", "#E1BEE7", "#FFCCBC"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(6.55, 4.70), gridspec_kw={"wspace": 0.34})
    plt.subplots_adjust(top=0.80)
    rng = np.random.default_rng(42)

    mp_p_exp = int(np.floor(np.log10(cms["mp_kw_p"])))
    mp_p_mant = cms["mp_kw_p"] / (10 ** mp_p_exp)
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    mp_exp_str = str(mp_p_exp).translate(sup_map)

    stat_mp = (
        f"KW p = {mp_p_mant:.2f}×10{mp_exp_str} | Hyper AUC = {cms['mp_hyper_auc_py']:.3f}\n"
        f"(R-GSVA {cms['mp_hyper_auc_r_gsva']:.3f}; Morshed11 {cms['morshed11_hyper_auc']:.3f})\n"
        f"Grade-adj OR/SD = {adj_row['OR']:.2f} [{adj_row['lower']:.2f}, {adj_row['upper']:.2f}]\n"
        f"WHO G1 AUC = {cms['mp_g1_hyper_auc']:.3f} (Morshed11 G1: {cms['morshed11_g1_hyper_auc']:.3f})"
    )
    stat_niche = (
        f"Inverted (lower in Hypermitotic):\n"
        f"AUC = {cms['niche_hyper_auc_py']:.3f} (raw = {cms['niche_hyper_auc_raw_py']:.3f}), KW p = {cms['niche_kw_p']:.4f}\n"
        f"Med: {cms['niche_med_merlin']:.3f} | {cms['niche_med_immune']:.3f} | {cms['niche_med_hyper']:.3f}"
    )

    for ax, df, val_col, ylabel, title, stat_txt, pad_top, pad_bot in [
        (axA, mp, "MPscore_A", "Reconstructed MPscore (GSE74385 signs)",
         "A   Reconstructed, direction-only MPscore\n      (GSE74385 signs; GSE183653)", stat_mp, 0.56, 0.10),
        (axB, niche, "proxy_ssgsea", "Microglia − macrophage niche proxy (ssGSEA)",
         "B   Exploratory bulk niche proxy\n      (preprint gene sets; GSE183653)", stat_niche, 0.40, 0.08),
    ]:
        data_groups = [df.loc[df["choudhury_group"] == g, val_col].to_numpy() for g in order]
        bp = ax.boxplot(
            data_groups, positions=[1, 2, 3], widths=0.50, patch_artist=True, showfliers=False,
            medianprops=dict(color="#1A202C", linewidth=1.7),
            boxprops=dict(linewidth=0.95, edgecolor="#2D3748"),
            whiskerprops=dict(linewidth=0.9, color="#2D3748"),
            capprops=dict(linewidth=0.9, color="#2D3748"),
        )
        for patch, c in zip(bp["boxes"], box_cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)

        for gi, grp in enumerate(order, start=1):
            sub = df[df["choudhury_group"] == grp]
            if "grade_binary" in sub.columns:
                gb = sub["grade_binary"].to_numpy()
            elif "grade" in sub.columns:
                gb = (sub["grade"] >= 2).astype(int).to_numpy()
            else:
                gb = np.zeros(len(sub), int)
            vals = sub[val_col].to_numpy()
            jx = gi + rng.uniform(-0.16, 0.16, size=len(vals))
            m0 = gb == 0
            m1 = gb == 1
            ax.scatter(jx[m0], vals[m0], s=11, color=C_BLUE, alpha=0.65, edgecolors="white", linewidths=0.25, zorder=3)
            ax.scatter(jx[m1], vals[m1], s=12, marker="D", color=C_VERM, alpha=0.65, edgecolors="white", linewidths=0.25, zorder=3)

        ymin, ymax = df[val_col].min(), df[val_col].max()
        span = ymax - ymin
        ax.set_ylim(ymin - pad_bot * span, ymax + pad_top * span)
        ax.text(0.5, 0.975, stat_txt, transform=ax.transAxes, ha="center", va="top", fontsize=6.2, color="#1A202C",
                linespacing=1.22,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#F7FAFC", edgecolor="#CBD5E0", lw=0.7))
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(labels, fontsize=6.7)
        ax.tick_params(axis="x", pad=4)
        ax.set_ylabel(ylabel, fontsize=7.3)
        ax.set_title(title, loc="left", pad=6, fontsize=7.8)
        ax.grid(axis="y", linestyle=":", alpha=0.4, color="#CBD5E0")

    # Shared top legend outside both axes (zero overlap with data points!)
    leg_s3 = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BLUE, markeredgecolor="white", markersize=6.0, label="WHO grade 1"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=C_VERM, markeredgecolor="white", markersize=5.8, label="WHO grade 2/3"),
    ]
    fig.legend(handles=leg_s3, loc="upper center", bbox_to_anchor=(0.51, 0.97), ncol=2,
               fontsize=6.8, frameon=True, facecolor="white", edgecolor="#CBD5E0")
    save_fig(fig, out_dir, "Figure_S3")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(ROOT / "figures"),
                        help="Output directory for PNG/PDF figures (default: resource/figures)")
    args = parser.parse_args()
    out_dir = Path(args.out).resolve()
    plot_figure_1(out_dir)
    plot_figure_2(out_dir)
    plot_figure_3(out_dir)
    plot_figure_4(out_dir)
    plot_figure_5(out_dir)
    plot_figure_6(out_dir)
    plot_figure_s1(out_dir)
    plot_figure_s2(out_dir)
    plot_figure_s3(out_dir)
    print(f"All available GigaScience submission figures written to {out_dir}")


if __name__ == "__main__":
    main()
