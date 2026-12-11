#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/extract_upstream_tables.py — Deterministic Extractor for Zone-B Link-Only Publisher Files
Part of MeningiomaRiskBench v1.0.0 (MIT License)

Because publisher supplementary tables from Patel et al. (PNAS 2019; DOI 10.1073/pnas.1912858116),
Chen et al. (Nat Med 2023 MOESM4; DOI 10.1038/s41591-023-02586-z), and Choudhury et al.
(Nat Genet 2022 Supp. Tables 3-4; DOI 10.1038/s41588-022-01061-8) carry non-CC publisher terms,
they are designated Zone-B `link_only_upstream` in GigaDB and omitted from the public mirror.

After downloading the official upstream workbooks from the publishers' DOIs, run this script to
deterministically extract the exact 6 Zone-B files into `resource/input/` and verify their SHA-256
digests against `UPSTREAM_SHA256SUMS.txt`:

  python scripts/extract_upstream_tables.py \
      --patel-xlsx /path/to/pnas.1912858116.sd01.xlsx \
      --chen-moesm4-xlsx /path/to/41591_2023_2586_MOESM4_ESM.xlsx \
      --choudhury-supp-xlsx /path/to/41588_2022_1061_MOESM3_ESM.xlsx
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path
import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_chen_moesm4(moesm4_xlsx: Path, input_dir: Path) -> None:
    """Extract ed3_identifiers.csv, ed4f_reference.csv, and fig1_score_reference.csv from MOESM4."""
    xl = pd.ExcelFile(moesm4_xlsx)
    # Fig1c-e: 34-gene values + published RISK.SCORE (1,120 complete rows)
    fig1_sheet = next((s for s in xl.sheet_names if "fig1" in s.lower().replace(" ", "")), None)
    ed4f_sheet = next((s for s in xl.sheet_names if "ed4f" in s.lower().replace(" ", "")), None)
    ed3_sheet = next((s for s in xl.sheet_names if "ed3" in s.lower().replace(" ", "")), None)
    if not all([fig1_sheet, ed4f_sheet, ed3_sheet]):
        raise RuntimeError(f"Could not locate Fig1c-e/ED4f/ED3 sheets in {moesm4_xlsx}; found {xl.sheet_names}")

    df_f1 = xl.parse(fig1_sheet)
    df_f1.to_csv(input_dir / "fig1_score_reference.csv", index=False)

    df_ed4f = xl.parse(ed4f_sheet)
    df_ed4f.to_csv(input_dir / "ed4f_reference.csv", index=False)

    df_ed3 = xl.parse(ed3_sheet)
    id_col = df_ed3.columns[0]
    ids = df_ed3[id_col].dropna().astype(str).str.strip().drop_duplicates()
    pd.DataFrame({"ED3_ID": ids}).to_csv(input_dir / "ed3_identifiers.csv", index=False)
    print(f"[MOESM4] extracted fig1_score_reference.csv ({len(df_f1)}), ed4f_reference.csv ({len(df_ed4f)}), ed3_identifiers.csv ({len(ids)})")


def extract_choudhury_labels(supp_xlsx: Path, input_dir: Path) -> None:
    """Extract GSE183653_choudhury_labels.tsv aligned to clinical_master.tsv M-IDs."""
    cm = pd.read_csv(input_dir / "clinical/clinical_master.tsv", sep="\t")
    cm_u = cm[cm["dataset"] == "GSE183653"][["dataset", "patient_id", "gsm", "title"]].copy()
    xl = pd.ExcelFile(supp_xlsx)
    merged = None
    for sname in xl.sheet_names:
        df = xl.parse(sname)
        cols_l = {str(c).lower(): c for c in df.columns}
        id_c = next((cols_l[k] for k in cols_l if "sample" in k or "meningioma" in k or "id" == k), None)
        grp_c = next((cols_l[k] for k in cols_l if "methylation" in k and ("group" in k or "class" in k)), None)
        if id_c and grp_c:
            tmp = df[[id_c, grp_c]].dropna().copy()
            tmp["patient_id"] = tmp[id_c].astype(str).str.strip().map(
                lambda x: x if x.upper().startswith("M") else f"M{re.sub(r'[^0-9]', '', x)}"
            )
            tmp["choudhury_class"] = tmp[grp_c].astype(str).str.strip()
            cand = cm_u.merge(tmp[["patient_id", "choudhury_class"]].drop_duplicates("patient_id"), on="patient_id", how="inner")
            if len(cand) == 185:
                merged = cand
                break
    if merged is None:
        raise RuntimeError(f"Could not match 185 GSE183653 M-IDs in {supp_xlsx}")
    merged["notes"] = "Extracted from Choudhury et al. (Nat Genet 2022) Supplementary Tables 3-4 via extract_upstream_tables.py"
    out_p = input_dir / "labels" / "GSE183653_choudhury_labels.tsv"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_p, sep="\t", index=False)
    print(f"[Choudhury] extracted {out_p} ({len(merged)} rows)")


def extract_choudhury_pairing(supp_xlsx: Path, gse183647_series_matrix: Path | None, input_dir: Path) -> None:
    """Extract GSE183653xGSE183647_pairing_185.tsv linking RNA-seq GSMs, Choudhury labels, and GSE183647 methylation GSMs."""
    lbl_path = input_dir / "labels" / "GSE183653_choudhury_labels.tsv"
    if not lbl_path.exists():
        extract_choudhury_labels(supp_xlsx, input_dir)
    lbl = pd.read_csv(lbl_path, sep="\t")
    cm = pd.read_csv(input_dir / "clinical/clinical_master.tsv", sep="\t")
    cm_u = cm[cm["dataset"] == "GSE183653"][["sample_id", "patient_id", "WHO_grade", "age", "sex"]].rename(
        columns={"sample_id": "rna_gsm", "WHO_grade": "WHO_grade_meth"}
    )
    pair = lbl.rename(columns={"gsm": "rna_gsm", "title": "rna_title"}).merge(
        cm_u, on=["rna_gsm", "patient_id"], how="left"
    )
    pair["dataset"] = "GSE183653<->GSE183647"
    pair["institution"] = "UCSF"
    pair["meth_gsm"] = ""
    pair["meth_title"] = ""
    pair["beta_matrix_column"] = ""
    if gse183647_series_matrix and gse183647_series_matrix.exists():
        import gzip
        opener = gzip.open if gse183647_series_matrix.suffix == ".gz" else open
        gsms, titles, sentrix = [], [], []
        with opener(gse183647_series_matrix, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("!Sample_geo_accession"):
                    gsms = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!Sample_title"):
                    titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!Sample_description") and not sentrix:
                    cand = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                    if any("_R0" in c for c in cand):
                        sentrix = cand
        if gsms and titles:
            m_map = {}
            for i, (g, t) in enumerate(zip(gsms, titles)):
                if "ucsf" in t.lower():
                    m_num = re.search(r"Meningioma\s+(\d+)", t, flags=re.I)
                    if m_num:
                        pid = f"M{m_num.group(1)}"
                        m_map[pid] = (g, t, sentrix[i] if i < len(sentrix) else "")
            pair["meth_gsm"] = pair["patient_id"].map(lambda x: m_map.get(x, ("", "", ""))[0])
            pair["meth_title"] = pair["patient_id"].map(lambda x: m_map.get(x, ("", "", ""))[1])
            pair["beta_matrix_column"] = pair["patient_id"].map(lambda x: m_map.get(x, ("", "", ""))[2])
    pair["notes"] = (
        "GSE183653 (185 RNA-seq) is a paired subset of GSE183647 (565 EPIC methylation; UCSF n=200 subset); "
        "beta_matrix_column maps to Sentrix array ID"
    )
    cols = [
        "dataset", "patient_id", "rna_gsm", "rna_title", "choudhury_class",
        "meth_gsm", "meth_title", "institution", "beta_matrix_column",
        "WHO_grade_meth", "age", "sex", "notes",
    ]
    out_p = input_dir / "pairing" / "GSE183653xGSE183647_pairing_185.tsv"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pair[cols].to_csv(out_p, sep="\t", index=False)
    print(f"[Choudhury] extracted {out_p} ({len(pair)} rows)")


def verify_upstream_checksums(resource_dir: Path) -> None:
    manifest = resource_dir / "UPSTREAM_SHA256SUMS.txt"
    if not manifest.exists():
        print("UPSTREAM_SHA256SUMS.txt not found; skipping checksum verification.")
        return
    ok = miss = bad = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split(None, 1)
        p = resource_dir / rel.strip()
        if not p.exists():
            miss += 1
            print(f"  [MISSING] {rel}")
        else:
            actual = sha256_file(p)
            if actual == expected:
                ok += 1
                print(f"  [OK]      {rel}")
            else:
                bad += 1
                print(f"  [DIFF]    {rel} (expected {expected[:12]}..., got {actual[:12]}...)")
    print(f"Upstream checksum summary: ok={ok}, missing={miss}, diff={bad}")
    if miss > 0 or bad > 0:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and verify all 6 Zone-B link_only_upstream publisher files for MeningiomaRiskBench.")
    parser.add_argument("--resource-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--patel-xlsx", type=Path, default=None, help="Path to Patel et al. (PNAS 2019) Dataset S1 .xlsx")
    parser.add_argument("--chen-moesm4-xlsx", type=Path, default=None, help="Path to Chen et al. (Nat Med 2023) MOESM4 .xlsx")
    parser.add_argument("--choudhury-supp-xlsx", type=Path, default=None, help="Path to Choudhury et al. (Nat Genet 2022) Supp. Tables 3-4 .xlsx")
    parser.add_argument("--gse183647-series-matrix", type=Path, default=None, help="Optional NCBI GEO GSE183647_series_matrix.txt.gz for Sentrix/meth_gsm pairing")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing Zone-B files against UPSTREAM_SHA256SUMS.txt")
    args = parser.parse_args()

    input_dir = args.resource_dir / "input"
    if not args.verify_only:
        if args.patel_xlsx:
            shutil.copy2(args.patel_xlsx, input_dir / "Patel_Dataset_S1.xlsx")
            print("[Patel] copied Patel_Dataset_S1.xlsx")
        if args.chen_moesm4_xlsx:
            extract_chen_moesm4(args.chen_moesm4_xlsx, input_dir)
        if args.choudhury_supp_xlsx:
            extract_choudhury_labels(args.choudhury_supp_xlsx, input_dir)
            extract_choudhury_pairing(args.choudhury_supp_xlsx, args.gse183647_series_matrix, input_dir)
    verify_upstream_checksums(args.resource_dir)


if __name__ == "__main__":
    main()
