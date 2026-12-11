#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/00_preprocess_from_geo.py — Upstream NCBI GEO Preprocessing & ssGSEA Reference Pipeline
Part of MeningiomaRiskBench v1.0.0 (MIT License)

Documents and executes the exact upstream preprocessing steps used to construct the five
harmonised Layer-1 bulk gene-expression matrices (`input/expr/*.tsv.gz`) and the author-derived
ssGSEA score tables (`input/F5_scores.csv`, `input/F6_scores.csv`) from raw NCBI GEO downloads.

Inputs (placed in `--raw-dir` after downloading from NCBI GEO / HGNC):
  - Microarray series matrices:
      GSE16581_series_matrix.txt.gz (GPL570), GSE43290_series_matrix.txt.gz (GPL96),
      GSE9438_series_matrix.txt.gz  (GPL570)
  - GEO platform annotation tables & HGNC complete set:
      GPL570.annot.gz, GPL96.annot.gz, hgnc_complete_set.txt
  - RNA-seq expression tables:
      GSE136661_counts.tsv.gz (Ensembl gene IDs x 160 GSMs; Illumina HiSeq 4000 HTSeq counts)
      GSE183653_meningioma_tpm.csv.gz + GSE183653_series_matrix.txt.gz (185 Illumina HiSeq 4000 [GPL20301] TPMs)

Harmonisation rules (exact match to Layer-1 deposited matrices):
  1. Microarrays: apply log2(x + 1) if max intensity > 50 (GSE16581, GSE9438; GSE43290 is already log2);
     drop multi-gene probes containing '///'; collapse multiple probes per HGNC symbol by retaining
     the probe with the highest cohort-wide mean expression.
  2. GSE136661 RNA-seq: strip Ensembl version suffixes, map Ensembl IDs to HGNC symbols via
     hgnc_complete_set.txt, sum counts across multi-mapping Ensembl IDs per symbol, and compute
     log2(CPM + 1).
  3. GSE183653 RNA-seq: map sample columns M1..M185 to GSM accessions via GSE183653 series matrix
     Sample_title ("Meningioma <k> (RNA-seq)"), keep first entry on duplicate symbols, clip < 0 to 0,
     and compute log2(TPM + 1).
  4. Optional ssGSEA regeneration (`--run-ssgsea`, requires `gseapy`): compute min-max-normalised
     rank ssGSEA difference scores for MPscore (53 subtype-3 genes with signs inferred in GSE74385;
     stored in `q3_gene_sets.json`) and the 15-microglia minus 17-macrophage niche proxy, emitting
     label-free numeric tables (`F5_scores.csv`, `F6_scores.csv`; methylation group labels are joined
     at runtime solely from the link-only upstream file when present).

Usage:
  python scripts/00_preprocess_from_geo.py --raw-dir /path/to/raw_geo --out-dir input
  python scripts/00_preprocess_from_geo.py --run-ssgsea-only --out-dir input
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd


def parse_gpl_annot(annot_gz: Path) -> pd.DataFrame:
    """Parse GEO platform .annot.gz table into columns ['probe', 'symbol']."""
    rows = []
    in_table = False
    id_idx = sym_idx = None
    with gzip.open(annot_gz, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("!platform_table_begin"):
                in_table = True
                header = next(fh).rstrip("\r\n").split("\t")
                id_idx = header.index("ID")
                sym_idx = header.index("Gene symbol")
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_table:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) > max(id_idx, sym_idx):
                    sym = parts[sym_idx].strip()
                    if sym and "///" not in sym:
                        rows.append((parts[id_idx].strip(), sym))
    return pd.DataFrame(rows, columns=["probe", "symbol"]).drop_duplicates()


def parse_series_matrix_expr(matrix_gz: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Parse GEO series_matrix.txt.gz metadata headers and optional expression table."""
    meta_map: dict[str, list[str]] = {}
    table_lines: list[str] = []
    in_table = False
    with gzip.open(matrix_gz, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession") or line.startswith("!Sample_title"):
                parts = [p.strip().strip('"') for p in line.rstrip("\r\n").split("\t")]
                meta_map[parts[0]] = parts[1:]
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                table_lines.append(line)
    meta = pd.DataFrame({
        "sample_id": meta_map.get("!Sample_geo_accession", []),
        "Sample_title": meta_map.get("!Sample_title", []),
    })
    if len(table_lines) <= 1:
        return meta, None
    from io import StringIO
    expr = pd.read_csv(StringIO("".join(table_lines)), sep="\t", index_col=0)
    expr.index = expr.index.astype(str).str.strip().str.strip('"')
    expr.columns = [str(c).strip().strip('"') for c in expr.columns]
    return meta, expr.apply(pd.to_numeric, errors="coerce")


def collapse_probes_highest_mean(expr: pd.DataFrame, annot: pd.DataFrame) -> pd.DataFrame:
    """Apply log2(x+1) if non-logarithmic, then retain highest-mean probe per HGNC symbol."""
    if float(np.nanmax(expr.to_numpy(dtype=float))) > 50.0:
        expr = np.log2(expr.clip(lower=0.0) + 1.0)
    sub_map = annot[annot["probe"].isin(expr.index)].copy()
    sub_map["mean_expr"] = expr.loc[sub_map["probe"]].mean(axis=1).to_numpy()
    best = sub_map.sort_values(["symbol", "mean_expr"], ascending=[True, False]).drop_duplicates("symbol")
    out = expr.loc[best["probe"]].copy()
    out.index = best["symbol"].to_numpy()
    out.index.name = "gene_symbol"
    return out


def build_expression_matrices(raw_dir: Path, out_expr_dir: Path) -> None:
    """Rebuild all 5 Layer-1 gene-symbol expression matrices from raw GEO files."""
    out_expr_dir.mkdir(parents=True, exist_ok=True)
    annot570 = parse_gpl_annot(raw_dir / "GPL570.annot.gz")
    annot96 = parse_gpl_annot(raw_dir / "GPL96.annot.gz")

    for acc, annot in [("GSE16581", annot570), ("GSE43290", annot96), ("GSE9438", annot570)]:
        _, expr = parse_series_matrix_expr(raw_dir / f"{acc}_series_matrix.txt.gz")
        if expr is None:
            raise RuntimeError(f"Expected microarray expression table in {acc}_series_matrix.txt.gz")
        sym = collapse_probes_highest_mean(expr, annot)
        sym.to_csv(out_expr_dir / f"{acc}_log2array_symbol.tsv.gz", sep="\t", compression="gzip")
        print(f"[{acc}] wrote {sym.shape[0]} genes x {sym.shape[1]} samples")

    # GSE136661: Ensembl HTSeq counts -> HGNC symbol sum -> log2(CPM + 1)
    hgnc = pd.read_csv(raw_dir / "hgnc_complete_set.txt", sep="\t", dtype=str, usecols=["symbol", "ensembl_gene_id"])
    hgnc = hgnc.dropna(subset=["ensembl_gene_id"])
    ens2sym = dict(zip(hgnc["ensembl_gene_id"].str.strip(), hgnc["symbol"].str.strip()))
    cnt = pd.read_csv(raw_dir / "GSE136661_counts.tsv.gz", sep="\t", index_col=0)
    cnt = cnt[~cnt.index.duplicated(keep="first")]
    cnt.index = [str(i).split(".")[0] for i in cnt.index]
    mapped = pd.Series(cnt.index).map(ens2sym)
    keep = mapped.notna().to_numpy()
    cnt = cnt.loc[keep].copy()
    cnt.index = mapped.loc[keep].to_numpy()
    cnt = cnt.groupby(level=0).sum()
    cpm = cnt.div(cnt.sum(axis=0), axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0)
    log_cpm.index.name = "gene_symbol"
    log_cpm.to_csv(out_expr_dir / "GSE136661_log2CPM_symbol.tsv.gz", sep="\t", compression="gzip")
    print(f"[GSE136661] wrote {log_cpm.shape[0]} genes x {log_cpm.shape[1]} samples")

    # GSE183653: M1..M185 TPM -> GSM IDs -> log2(TPM + 1)
    meta183, _ = parse_series_matrix_expr(raw_dir / "GSE183653_series_matrix.txt.gz")
    meta183["m_num"] = meta183["Sample_title"].astype(str).str.extract(r"Meningioma\s*(\d+)")[0]
    m2gsm = dict(zip(meta183["m_num"], meta183["sample_id"]))
    tpm = pd.read_csv(raw_dir / "GSE183653_meningioma_tpm.csv.gz", index_col=0)
    tpm = tpm.rename(columns={c: m2gsm[re.sub(r"^M", "", str(c))] for c in tpm.columns})
    tpm = tpm[~tpm.index.duplicated(keep="first")]
    log_tpm = np.log2(tpm.clip(lower=0.0) + 1.0)
    log_tpm.index.name = "gene_symbol"
    log_tpm.to_csv(out_expr_dir / "GSE183653_log2TPM_symbol.tsv.gz", sep="\t", compression="gzip")
    print(f"[GSE183653] wrote {log_tpm.shape[0]} genes x {log_tpm.shape[1]} samples")


def regenerate_ssgsea_tables(input_dir: Path) -> None:
    """Regenerate label-free F5_scores.csv (MPscore) and F6_scores.csv (niche proxy) via gseapy."""
    import gseapy as gp

    q3 = json.loads((input_dir / "q3_gene_sets.json").read_text(encoding="utf-8"))
    cm = pd.read_csv(input_dir / "clinical/clinical_master.tsv", sep="\t").set_index("sample_id")
    expr18 = pd.read_csv(input_dir / "expr/GSE183653_log2TPM_symbol.tsv.gz", sep="\t", index_col=0)
    z18 = expr18.sub(expr18.mean(axis=1), axis=0).div(expr18.std(axis=1, ddof=0).replace(0, np.nan), axis=0).dropna()

    def _run_norm_ssgsea(mat: pd.DataFrame, gsets: dict[str, list[str]]) -> pd.DataFrame:
        ss = gp.ssgsea(
            data=mat, gene_sets=gsets, outdir=None, sample_norm_method="rank",
            min_size=1, max_size=10000, permutation_num=0, seed=20261116, verbose=False,
        )
        es = ss.res2d.pivot(index="Term", columns="Name", values="ES").astype(float)
        mn, mx = es.min(axis=1), es.max(axis=1)
        return es.sub(mn, axis=0).div((mx - mn).replace(0, np.nan), axis=0)

    mp_sets = {
        "MP_UP": q3["MPscore_53_genes"]["inferred_up_in_GSE74385_14"],
        "MP_DOWN": q3["MPscore_53_genes"]["inferred_down_in_GSE74385_39"],
        "MP_ALL": q3["MPscore_53_genes"]["inferred_up_in_GSE74385_14"] + q3["MPscore_53_genes"]["inferred_down_in_GSE74385_39"],
    }
    mp_es = _run_norm_ssgsea(z18, mp_sets)
    u_meta = cm.loc[expr18.columns]
    f5 = pd.DataFrame({
        "gsm": expr18.columns,
        "grade": u_meta["WHO_grade"].astype(int).to_numpy(),
        "grade_binary": (u_meta["WHO_grade"].astype(int) >= 2).astype(int).to_numpy(),
        "MPscore_A": (mp_es.loc["MP_UP"] - mp_es.loc["MP_DOWN"]).loc[expr18.columns].to_numpy(),
        "MPscore_B": mp_es.loc["MP_ALL"].loc[expr18.columns].to_numpy(),
    })
    f5.to_csv(input_dir / "F5_scores.csv", index=False)

    niche_sets = {
        "MICRO": q3["NicheProxy_32_genes"]["microglia_15"],
        "MACRO": q3["NicheProxy_32_genes"]["macrophage_17"],
    }
    ni_es = _run_norm_ssgsea(expr18, niche_sets)
    f6 = pd.DataFrame({
        "dataset": "GSE183653",
        "sample_id": expr18.columns,
        "grade": u_meta["WHO_grade"].astype(float).to_numpy(),
        "grade_binary": (u_meta["WHO_grade"].astype(int) >= 2).astype(float).to_numpy(),
        "proxy_ssgsea": (ni_es.loc["MICRO"] - ni_es.loc["MACRO"]).loc[expr18.columns].to_numpy(),
    })
    f6.to_csv(input_dir / "F6_scores.csv", index=False)
    print(f"[ssGSEA] regenerated label-free F5_scores.csv ({len(f5)} rows) and F6_scores.csv ({len(f6)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild MeningiomaRiskBench Layer-1 matrices & ssGSEA scores from raw GEO files.")
    parser.add_argument("--raw-dir", type=Path, help="Directory containing raw GEO series matrices, platform annotations, HGNC set, and RNA-seq files")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "input", help="Target resource/input directory")
    parser.add_argument("--run-ssgsea", action="store_true", help="Also regenerate label-free F5_scores.csv and F6_scores.csv via gseapy")
    parser.add_argument("--run-ssgsea-only", action="store_true", help="Regenerate F5_scores.csv and F6_scores.csv from existing input/expr/GSE183653 matrix")
    args = parser.parse_args()

    if args.run_ssgsea_only:
        regenerate_ssgsea_tables(args.out_dir)
        return
    if args.raw_dir is None:
        parser.error("Provide --raw-dir (or --run-ssgsea-only).")
    build_expression_matrices(args.raw_dir, args.out_dir / "expr")
    if args.run_ssgsea:
        regenerate_ssgsea_tables(args.out_dir)


if __name__ == "__main__":
    main()
