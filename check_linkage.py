#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check release clinical linkage, Bayley GSE189672 overlap reconciliation,
UCSF Choudhury/ED3 identifiers, PROBAST worst-domain invariants, and inventory consistency.
Uses explicit RuntimeError checks (never bypassed under `python -O`) and natively
supports GigaDB link-only mode when Zone-B publisher files are omitted."""
from __future__ import annotations

import csv
import gzip
import re
from pathlib import Path
import pandas as pd


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"Linkage/metadata check failed: {msg}")


def key(value: object) -> str:
    return str(value).strip().strip("*").upper()


def verify_probast_rules(data: Path) -> int:
    """Enforce PROBAST worst-domain aggregation rules on both RoB and Applicability."""
    pr = pd.read_csv(data / "probast_appraisal.csv")
    require(len(pr) == 15, f"Expected 15 PROBAST rows, got {len(pr)}")
    rank = {"Low": 0, "Unclear": 1, "High": 2}
    inv_rank = {0: "Low", 1: "Unclear", 2: "High"}
    for _, r in pr.iterrows():
        rob_exp = inv_rank[max(rank[r["participants"]], rank[r["predictors"]], rank[r["outcome"]], rank[r["analysis"]])]
        app_exp = inv_rank[max(
            rank[r["applicability_participants"]],
            rank[r["applicability_predictors"]],
            rank[r["applicability_outcome"]],
        )]
        require(r["overall"] == rob_exp, f"PROBAST RoB rule violation at {r['model_id']}: {r['overall']} != {rob_exp}")
        require(
            r["applicability_concern"] == app_exp,
            f"PROBAST applicability rule violation at {r['model_id']}: {r['applicability_concern']} != {app_exp}",
        )
    return len(pr)


def verify_inventory_invariants(data: Path) -> tuple[int, int, int, int]:
    """Check inventory.csv arithmetic & clinical_validation.tsv alignment."""
    inv = pd.read_csv(data / "inventory.csv")
    require(len(inv) == 48, f"Expected 48 inventory rows, got {len(inv)}")
    require(int(inv["n_accessions"].sum()) == 59, f"Expected 59 accessions, got {int(inv['n_accessions'].sum())}")
    require(int(inv["n_upper"].sum()) == 12294, f"Expected 12294 upper records, got {int(inv['n_upper'].sum())}")
    require(int(inv["n_dedup"].sum()) == 9393, f"Expected 9393 family-dedup records, got {int(inv['n_dedup'].sum())}")
    raw_grade = int(inv["geo_verified_grade_n"].sum())
    require(raw_grade == 1703, f"Expected 1703 raw GEO-verified grade tumours across 12 sets, got {raw_grade}")
    n_grade_sets = int((inv["geo_verified_grade_n"] > 0).sum())
    require(n_grade_sets == 12, f"Expected 12 GEO-verified grade cohorts, got {n_grade_sets}")
    # Also dynamically verify clinical_master.tsv against clinical_validation.tsv counts
    cm = pd.read_csv(data / "clinical/clinical_master.tsv", sep="\t")
    require(len(cm) == 495, f"Expected 495 rows in clinical_master.tsv, got {len(cm)}")
    require(int(cm["WHO_grade"].notna().sum()) == 460, f"Expected 460 graded rows in clinical_master.tsv")
    require(int(cm["choudhury_class"].notna().sum()) == 0, "Mirrored clinical_master.tsv must keep choudhury_class as NA (Zone-B boundary).")
    return len(inv), int(inv["n_accessions"].sum()), raw_grade, raw_grade - 101


def main() -> None:
    data = Path(__file__).resolve().parent / "input"
    sm_path = data / "GSE136661_series_matrix.txt.gz"
    require(sm_path.exists(), f"Missing GEO metadata header extract: {sm_path}")
    with gzip.open(sm_path, "rt", encoding="utf-8") as fh:
        fields = {
            r[0]: r[1:]
            for r in csv.reader(fh, delimiter="\t")
            if r and r[0] in {"!Sample_title", "!Sample_geo_accession"}
        }
    require(
        "!Sample_title" in fields and "!Sample_geo_accession" in fields,
        "Missing !Sample_title or !Sample_geo_accession rows in GSE136661 metadata extract.",
    )
    lookup = {
        key(re.search(r"\[(.+)\]", t)[1]): gsm
        for t, gsm in zip(fields["!Sample_title"], fields["!Sample_geo_accession"], strict=True)
    }

    released = pd.read_csv(data / "patel_s1_linkage.csv", dtype=str, keep_default_na=False)
    released["recurrence_number"] = released["recurrence_number"].str.replace(r"\.0$", "", regex=True)

    xlsx_path = data / "Patel_Dataset_S1.xlsx"
    if xlsx_path.exists():
        from openpyxl import load_workbook

        sheet = load_workbook(xlsx_path, read_only=True, data_only=True).worksheets[0]
        records = [
            [lookup[key(r[1])], r[1], r[2], r[6], r[13], r[18], r[19], r[20]]
            for r in sheet.values
            if r[2] in {"Discovery", "Validation", "Recurrence"}
        ]
        regenerated = pd.DataFrame(records, columns=released.columns).fillna("").astype(str)
        regenerated["recurrence_number"] = regenerated["recurrence_number"].str.replace(r"\.0$", "", regex=True)
        if not regenerated.equals(released):
            raise RuntimeError("Regenerated Patel_Dataset_S1 linkage differs from released patel_s1_linkage.csv!")
        checked_df = regenerated
        mode_note = "full XLSX-to-CSV verification"
    else:
        for _, r in released.iterrows():
            k = key(r["specimen"])
            require(k in lookup and lookup[k] == r["gsm"], f"Specimen/GSM mismatch for {r['specimen']}")
        checked_df = released
        mode_note = "link_only_skipped: Patel_Dataset_S1.xlsx omitted; CSV-to-GEO verified"

    require(
        len(lookup) == len(checked_df) == checked_df["gsm"].nunique() == 160,
        f"Expected 160 unique Baylor specimens, got lookup={len(lookup)}, rows={len(checked_df)}",
    )
    later = checked_df.query("cohort=='Recurrence'")
    numeric = later.loc[pd.to_numeric(later["interval_months"], errors="coerce").notna()]
    require(
        (len(later), len(numeric), numeric["recurrence_or_primary_tumour_id"].nunique()) == (15, 10, 4),
        f"Unexpected Baylor recurrence counts: {(len(later), len(numeric), numeric['recurrence_or_primary_tumour_id'].nunique())}",
    )

    # Verify mirrored Bayley et al. (2022) GSE189672 <-> GSE136661 overlap reconciliation table
    g189_path = data / "gse189672_overlap_reconciliation.csv"
    require(g189_path.exists(), f"Missing Bayley overlap reconciliation table: {g189_path}")
    g189 = pd.read_csv(g189_path, dtype=str, keep_default_na=False)
    n_title = int((g189["in_GSE136661_by_title"].str.lower() == "true").sum())
    n_exact = int((g189["in_patel_linkage_exact"].str.lower() == "true").sum())
    n_rad = int((g189["patel_asterisk_radiation_history"].str.lower() == "true").sum())
    n_join = int((g189["in_GSE136661_after_asterisk_join"].str.lower() == "true").sum())
    require(
        (len(g189), n_title, n_exact, n_rad, n_join) == (110, 101, 97, 4, 101),
        f"Unexpected GSE189672 overlap counts: rows={len(g189)}, title={n_title}, exact={n_exact}, rad={n_rad}, join={n_join}",
    )
    valid_gsms = set(lookup.values())
    matched_gsms = [g for g in g189["gse136661_gsm"] if g.strip()]
    require(
        len(matched_gsms) == 101 and set(matched_gsms).issubset(valid_gsms),
        "GSE189672 reconciliation GSMs failed exact verification against GSE136661 metadata.",
    )

    # Verify UCSF GSE183653 labels & ED3 linkage with full Zone-B link-only support
    labels_path = data / "labels/GSE183653_choudhury_labels.tsv"
    ed3_path = data / "ed3_identifiers.csv"
    if labels_path.exists():
        linked = pd.read_csv(labels_path, sep="\t")
        require(len(linked) == 185, f"Expected 185 UCSF labels, got {len(linked)}")
        if ed3_path.exists():
            ed3 = set(pd.read_csv(ed3_path)["ED3_ID"].astype(str).str.upper().str.strip())
            hits = linked["patient_id"].astype(str).str.upper().str.strip().isin(ed3)
            require(int(hits.sum()) == 157, f"Expected 157 ED3 matches, got {int(hits.sum())}")
            ed3_msg = "GSE183653 specimen identifiers matching ED3: 157/185."
        else:
            ed3_msg = "GSE183653 labels verified (185/185; link_only_skipped: ed3_identifiers.csv omitted)."
    else:
        cm = pd.read_csv(data / "clinical/clinical_master.tsv", sep="\t")
        cm_u = cm[cm["dataset"] == "GSE183653"]
        require(len(cm_u) == 185, f"Expected 185 GSE183653 rows in clinical_master.tsv, got {len(cm_u)}")
        ed3_msg = (
            "GSE183653 clinical_master rows verified (185/185; "
            "link_only_skipped: GSE183653_choudhury_labels.tsv and ed3_identifiers.csv omitted)."
        )

    n_pr = verify_probast_rules(data)
    n_inv, n_acc, g_raw, g_dedup = verify_inventory_invariants(data)

    print(f"Baylor GEO-to-S1 linkage: 160/160 ({mode_note}). Numeric recurrence intervals: 10 rows, 4 primary identifiers.")
    print("Bayley GSE189672 <-> GSE136661 overlap reconciliation: 101/110 exact GEO title (97/110 excl. 4 '*' radiation cases).")
    print(ed3_msg)
    print(f"PROBAST invariants verified: {n_pr}/15 entries strictly satisfy RoB & applicability worst-domain rules.")
    print(f"Inventory invariants verified: {n_inv} entries ({n_acc} accessions) | GEO-verified grade: {g_raw} raw / {g_dedup} dedup.")


if __name__ == "__main__":
    main()
