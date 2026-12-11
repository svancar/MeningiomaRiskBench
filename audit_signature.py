#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_signature.py — Reusable Cancer-Agnostic Binary-Outcome Transcriptomic Signature Audit CLI (v1.0.0)
Part of MeningiomaRiskBench (MIT License)

Allows investigators, peer reviewers, or curators to audit a binary-outcome transcriptomic
signature (either direction-based `up_genes` / `down_genes` or optional weighted linear
`weights`) on their own training and external evaluation cohorts using four standardized modules:
  1. Strict 1-to-1 gene-symbol alias harmonisation & explicit coverage reporting
     (handling zero-weight entries cleanly, stripping gene-index whitespace, emitting
     stderr warnings, and supporting `--strict-coverage` enforcement)
  2. External discrimination (AUC + ordinary bootstrap 95% CI) paired with exact
     size-/direction-matched random gene-set vs. outcome label-permutation negative
     controls (Phipson-Smyth plus-one empirical p values)
  3. Van Calster four-metric calibration (O:E, fixed-slope CITL, calibration slope,
     Brier) contrasting matched-feature within-cohort z-standardisation against locked
     training-reference single-sample z-standardisation (plus full-test-panel reference),
     with explicit warning if the training logistic slope is non-positive (`beta[1] <= 0`)
  4. Optional institutional dissection of expression-fingerprint overlap screens comparing
     uncentered Spearman correlation against gene-centered cosine similarity (`z-cos`),
     applying `alias_map` to reference columns as well and reporting minimum margin and
     duplicate reference-row collisions

Note on scope: This CLI targets binary-outcome linear/direction transcriptomic signatures;
time-to-event (Cox/survival), multi-class, and quantile-mapped nonlinear models are outside
its current scope.

Quick self-test (self-contained, safe under `python -O`, works after `pip install .` and in link-only mode):
  python audit_signature.py --self-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
__version__ = "1.0.0"

MISSING_OUTCOME_TOKENS = {
    "", "na", "n/a", "nan", "none", "null",
    "unknown", "indeterminate", "missing", "not available",
}

DEFAULT_SYNTHETIC_SIG = {
    "name": "Morshed11_Fixture",
    "up_genes": ["CDK6", "CDKN2C", "CKS2", "KIF20A", "PGK1", "TAGLN"],
    "down_genes": ["ARID1B", "ESR1", "LINC02593", "PGR", "TMEM30B"],
    "alias_map": {
        "CDC50B": "TMEM30B",
        "CYR61": "CCN1",
        "RP11-54O7.3": "LINC02593",
    },
}


def require(cond: bool, msg: str) -> None:
    """Runtime assertion helper never stripped under `python -O`."""
    if not cond:
        raise RuntimeError(f"Audit self-test check failed: {msg}")


def norm_token(val: object) -> str:
    """Normalize categorical or numeric-like strings cleanly (e.g. '1.0' -> '1')."""
    return re.sub(r"\.0$", "", str(val).strip())


def read_table_auto(path: Path, index_col: int | None = None) -> pd.DataFrame:
    name = path.name.lower()
    sep = "," if name.endswith(".csv") or name.endswith(".csv.gz") else "\t"
    return pd.read_csv(path, sep=sep, index_col=index_col)


def sigmoid(a: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(a, -40.0, 40.0)))


def concordance(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(((pos[:, None] > neg).astype(float) + 0.5 * (pos[:, None] == neg)).mean())


def fit_logistic_1d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(2, dtype=float)
    for _ in range(40):
        p = sigmoid(X @ beta)
        w = np.clip(p * (1.0 - p), 1e-12, None)
        H = X.T @ (w[:, None] * X)
        if abs(np.linalg.det(H)) < 1e-10:
            H = H + np.eye(2) * 1e-6
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-11:
            break
    return beta


def eval_calibration(y: np.ndarray, lp: np.ndarray) -> dict[str, float]:
    p = sigmoid(lp)
    auc = concordance(lp[y == 1], lp[y == 0])
    oe = float(y.sum() / max(float(p.sum()), 1e-12))
    alpha = 0.0
    for _ in range(30):
        q = sigmoid(lp + alpha)
        step = (y.sum() - q.sum()) / max(float((q * (1.0 - q)).sum()), 1e-12)
        alpha += step
        if abs(step) < 1e-10:
            break
    slope = float(fit_logistic_1d(lp, y)[1])
    brier = float(np.mean((p - y) ** 2))
    return {
        "n": int(len(y)),
        "events": int(y.sum()),
        "observed_prevalence": float(y.mean()),
        "mean_pred": float(p.mean()),
        "auc": auc,
        "oe": oe,
        "citl": float(alpha),
        "slope": slope,
        "brier": brier,
    }


def harmonize_expr(df_genes_by_samples: pd.DataFrame, alias_map: dict[str, str]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Strip gene-index whitespace, apply strict 1-to-1 alias map when canonical is absent, enforce uniqueness."""
    out = df_genes_by_samples.copy()
    out.index = out.index.astype(str).str.strip()
    if not out.index.is_unique:
        raise ValueError("Duplicate gene symbols detected after stripping whitespace.")
    present = set(out.index)
    applied = {
        str(al).strip(): str(canon).strip()
        for al, canon in alias_map.items()
        if str(al).strip() in present and str(canon).strip() not in present
    }
    if applied:
        out = out.rename(index=applied)
    if not out.index.is_unique:
        raise ValueError("Duplicate gene symbols detected after alias harmonization.")
    return out, applied


def harmonize_reference_columns(
    ref_df: pd.DataFrame, alias_map: dict[str, str], site_col: str | None
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Strip reference column whitespace and apply 1-to-1 alias map to gene columns (skipping site_col)."""
    out = ref_df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    if not out.columns.is_unique:
        raise ValueError("Duplicate column names detected in reference matrix.")
    present = set(out.columns)
    applied = {
        str(al).strip(): str(canon).strip()
        for al, canon in alias_map.items()
        if str(al).strip() != site_col and str(al).strip() in present and str(canon).strip() not in present
    }
    if applied:
        out = out.rename(columns=applied)
    if not out.columns.is_unique:
        raise ValueError("Duplicate gene columns detected in reference matrix after alias harmonization.")
    return out, applied


def score_signature(
    z_samples_by_genes: pd.DataFrame,
    up_genes: list[str],
    down_genes: list[str],
    weights_map: dict[str, float] | None = None,
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Score weighted linear or direction-only signature; returns (scores, used_up, used_down, used_zero_weight)."""
    if weights_map:
        nonzero_map = {g: float(v) for g, v in weights_map.items() if float(v) != 0.0}
        zero_genes = [g for g, v in weights_map.items() if float(v) == 0.0 and g in z_samples_by_genes.columns]
        used = [g for g in nonzero_map if g in z_samples_by_genes.columns]
        if not used:
            raise ValueError("No non-zero weighted signature genes found in expression matrix.")
        w_vec = np.array([nonzero_map[g] for g in used], dtype=float)
        total_abs = sum(abs(v) for v in nonzero_map.values())
        avail_abs = sum(abs(nonzero_map[g]) for g in used)
        scale = (total_abs / avail_abs) if avail_abs > 0 else 1.0
        scores = scale * (z_samples_by_genes[used].to_numpy(float) @ w_vec)
        u = [g for g in used if nonzero_map[g] > 0.0]
        d = [g for g in used if nonzero_map[g] < 0.0]
        return scores, u, d, zero_genes

    u = [g for g in up_genes if g in z_samples_by_genes.columns]
    d = [g for g in down_genes if g in z_samples_by_genes.columns]
    if not u and not d:
        raise ValueError("No signature genes found in expression matrix.")
    if up_genes and not u:
        raise ValueError("All requested up_genes are absent, constant, or contain NaN in expression matrix.")
    if down_genes and not d:
        raise ValueError("All requested down_genes are absent, constant, or contain NaN in expression matrix.")
    s_up = z_samples_by_genes[u].mean(axis=1).to_numpy(float) if u else np.zeros(len(z_samples_by_genes))
    s_dn = z_samples_by_genes[d].mean(axis=1).to_numpy(float) if d else np.zeros(len(z_samples_by_genes))
    return s_up - s_dn, u, d, []


def ranks_unit(df: pd.DataFrame) -> np.ndarray:
    a = df.rank(axis=1).to_numpy(dtype=float)
    a = a - a.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(norms == 0, 1.0, norms)


def rows_unit(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0, 1.0, norms)


def run_audit(
    train_expr_path: Path,
    train_clin_path: Path,
    test_expr_path: Path,
    test_clin_path: Path,
    sig_spec: dict,
    id_col: str,
    outcome_col: str,
    positive_values: set[str],
    out_dir: Path,
    negative_values: set[str] | None = None,
    reference_expr_path: Path | None = None,
    reference_orient: str = "samples_by_genes",
    site_col: str = "Cohort",
    target_site: str = "",
    min_ref_genes: int = 20,
    n_boot: int = 1000,
    n_null: int = 1000,
    seed: int = 20261116,
    strict_coverage: bool = False,
) -> dict:
    if n_boot < 1:
        raise ValueError(f"--n-boot must be >= 1, got {n_boot}.")
    if n_null < 2:
        raise ValueError(f"--n-null must be >= 2 (needed for sample SD), got {n_null}.")
    if min_ref_genes < 1:
        raise ValueError(f"--min-ref-genes must be >= 1, got {min_ref_genes}.")
    if reference_orient not in {"samples_by_genes", "genes_by_samples"}:
        raise ValueError(f"Unsupported --reference-orient '{reference_orient}'.")
    target_site = target_site.strip()
    site_col = site_col.strip()
    rng = np.random.default_rng(seed)

    # Parse signature manifest cleanly (handles empty weights dict & detects up/down overlap)
    raw_weights = sig_spec.get("weights")
    weights_map: dict[str, float] | None = None
    zero_weight_declared: list[str] = []
    if raw_weights is not None and len(raw_weights) > 0:
        weights_map = {str(k).strip(): float(v) for k, v in raw_weights.items()}
        up_genes = [g for g, wv in weights_map.items() if wv > 0.0]
        down_genes = [g for g, wv in weights_map.items() if wv < 0.0]
        zero_weight_declared = sorted(g for g, wv in weights_map.items() if wv == 0.0)
        active_panel_genes = sorted(set(up_genes + down_genes))
        if not active_panel_genes:
            raise ValueError("Signature 'weights' contains no non-zero weights.")
        panel_genes = sorted(weights_map.keys())
    else:
        up_genes = [str(g).strip() for g in sig_spec.get("up_genes", []) if str(g).strip()]
        down_genes = [str(g).strip() for g in sig_spec.get("down_genes", []) if str(g).strip()]
        overlap_ud = sorted(set(up_genes) & set(down_genes))
        if overlap_ud:
            raise ValueError(f"Genes cannot appear in both up_genes and down_genes: {overlap_ud}")
        up_genes = list(dict.fromkeys(up_genes))
        down_genes = list(dict.fromkeys(down_genes))
        active_panel_genes = sorted(set(up_genes + down_genes))
        if not active_panel_genes:
            raise ValueError("Signature manifest specifies neither non-empty 'weights' nor 'up_genes'/'down_genes'.")
        panel_genes = active_panel_genes

    alias_map: dict[str, str] = {str(k).strip(): str(v).strip() for k, v in dict(sig_spec.get("alias_map", {})).items()}
    sig_name: str = str(sig_spec.get("name", "CustomSignature"))

    # Module 1: Load & harmonise gene symbols (stripping whitespace from both rows and columns)
    tr_raw = read_table_auto(train_expr_path, index_col=0)
    te_raw = read_table_auto(test_expr_path, index_col=0)
    tr_h, tr_aliases = harmonize_expr(tr_raw, alias_map)
    te_h, te_aliases = harmonize_expr(te_raw, alias_map)
    tr_h.columns = tr_h.columns.astype(str).str.strip()
    te_h.columns = te_h.columns.astype(str).str.strip()
    if not tr_h.columns.is_unique or not te_h.columns.is_unique:
        raise ValueError("Duplicate sample column IDs detected in expression matrix.")

    tr_clin = read_table_auto(train_clin_path).dropna(subset=[id_col, outcome_col]).copy()
    te_clin = read_table_auto(test_clin_path).dropna(subset=[id_col, outcome_col]).copy()
    tr_clin[id_col] = tr_clin[id_col].astype(str).str.strip()
    te_clin[id_col] = te_clin[id_col].astype(str).str.strip()
    if not tr_clin[id_col].is_unique:
        raise ValueError(f"Duplicate {id_col} entries detected in training clinical metadata.")
    if not te_clin[id_col].is_unique:
        raise ValueError(f"Duplicate {id_col} entries detected in evaluation clinical metadata.")
    tr_clin = tr_clin.set_index(id_col)
    te_clin = te_clin.set_index(id_col)

    tr_ids = [s for s in tr_h.columns if s in tr_clin.index]
    te_ids = [s for s in te_h.columns if s in te_clin.index]
    if len(tr_ids) < 10 or len(te_ids) < 10:
        raise ValueError(f"Too few matched samples: train={len(tr_ids)}, test={len(te_ids)}")

    pos_vals_norm = {norm_token(v) for v in positive_values if str(v).strip()}
    neg_vals_norm = (
        {norm_token(v) for v in negative_values if str(v).strip()}
        if negative_values is not None
        else None
    )

    def binarize(series: pd.Series, cohort_label: str) -> np.ndarray:
        vals_norm = series.map(norm_token)
        if neg_vals_norm is not None:
            bad = sorted({v for v in vals_norm if v not in pos_vals_norm and v not in neg_vals_norm})
            if bad:
                raise ValueError(
                    f"Unrecognized outcome values in {cohort_label} (not in positive/negative values): {bad}"
                )
        else:
            ambig = sorted({v for v in vals_norm if v not in pos_vals_norm and v.lower() in MISSING_OUTCOME_TOKENS})
            if ambig:
                raise ValueError(
                    f"Ambiguous/missing-like outcome strings in {cohort_label}: {ambig}. "
                    "Filter these rows or pass --negative-values explicitly."
                )
        return vals_norm.isin(pos_vals_norm).astype(int).to_numpy()

    y_tr = binarize(tr_clin.loc[tr_ids, outcome_col], "training clinical")
    y_te = binarize(te_clin.loc[te_ids, outcome_col], "evaluation clinical")
    if y_tr.sum() == 0 or y_tr.sum() == len(y_tr):
        raise ValueError("Training cohort outcome must contain both positive and negative cases.")
    if y_te.sum() == 0 or y_te.sum() == len(y_te):
        raise ValueError("Evaluation cohort outcome must contain both positive and negative cases.")

    X_tr = tr_h[tr_ids].T
    X_te = te_h[te_ids].T

    tr_panel_raw = X_tr.loc[:, X_tr.columns.intersection(panel_genes)].apply(pd.to_numeric, errors="coerce")
    te_panel_raw = X_te.loc[:, X_te.columns.intersection(panel_genes)].apply(pd.to_numeric, errors="coerce")
    tr_panel = tr_panel_raw.dropna(axis=1)
    te_panel = te_panel_raw.dropna(axis=1)

    mu_tr, sd_tr = tr_panel.mean(), tr_panel.std(ddof=0)
    Z_tr_full = ((tr_panel - mu_tr) / sd_tr.replace(0, np.nan)).dropna(axis=1)
    s_tr_full, tr_u, tr_d, tr_zero = score_signature(Z_tr_full, up_genes, down_genes, weights_map)

    Z_te_full = ((te_panel - te_panel.mean()) / te_panel.std(ddof=0).replace(0, np.nan)).dropna(axis=1)
    s_te_full, te_u, te_d, te_zero = score_signature(Z_te_full, up_genes, down_genes, weights_map)

    dropped_tr_sig = sorted(set(tr_panel_raw.columns) - set(Z_tr_full.columns))
    dropped_te_sig = sorted(set(te_panel_raw.columns) - set(Z_te_full.columns))
    # Only non-zero active signature genes count as missing (zero-weight entries reported separately!)
    train_missing_sig = sorted(set(active_panel_genes) - set(tr_u) - set(tr_d))
    test_missing_sig = sorted(set(active_panel_genes) - set(te_u) - set(te_d))
    coverage_complete = (len(train_missing_sig) == 0) and (len(test_missing_sig) == 0)

    if not coverage_complete:
        print(
            f"WARNING: Incomplete active signature gene coverage for {sig_name}: "
            f"train_missing={train_missing_sig}, test_missing={test_missing_sig}",
            file=sys.stderr,
        )
        if strict_coverage:
            raise ValueError(
                f"Incomplete active signature gene coverage (--strict-coverage enabled) for {sig_name}: "
                f"train_missing={train_missing_sig}, test_missing={test_missing_sig}"
            )

    # Strictly matched common active feature panel for fair within-cohort vs fixed-reference comparison
    common_panel = Z_tr_full.columns.intersection(Z_te_full.columns).intersection(active_panel_genes)
    if len(common_panel) == 0:
        raise ValueError("No common active signature genes with non-zero variance shared by train and test.")
    Z_tr_comm = (tr_panel[common_panel] - mu_tr[common_panel]) / sd_tr[common_panel]
    s_tr_comm, _, _, _ = score_signature(Z_tr_comm, up_genes, down_genes, weights_map)

    Z_te_within_comm = (te_panel[common_panel] - te_panel[common_panel].mean()) / te_panel[common_panel].std(ddof=0)
    s_te_within_comm, _, _, _ = score_signature(Z_te_within_comm, up_genes, down_genes, weights_map)

    Z_te_fixed_comm = (te_panel[common_panel] - mu_tr[common_panel]) / sd_tr[common_panel]
    s_te_fixed_comm, _, _, _ = score_signature(Z_te_fixed_comm, up_genes, down_genes, weights_map)

    out_dir.mkdir(parents=True, exist_ok=True)
    coverage = {
        "signature_name": sig_name,
        "scoring_mode": "weighted_linear" if weights_map else "direction_only",
        "coverage_complete": bool(coverage_complete),
        "requested_up": len(up_genes),
        "requested_down": len(down_genes),
        "zero_weight_genes_declared": zero_weight_declared,
        "train_n": len(tr_ids),
        "train_events": int(y_tr.sum()),
        "train_up_found": len(tr_u),
        "train_down_found": len(tr_d),
        "train_zero_weight_present": tr_zero,
        "train_missing_signature_genes": train_missing_sig,
        "train_aliases_applied": tr_aliases,
        "test_n": len(te_ids),
        "test_events": int(y_te.sum()),
        "test_up_found": len(te_u),
        "test_down_found": len(te_d),
        "test_zero_weight_present": te_zero,
        "test_missing_signature_genes": test_missing_sig,
        "common_features_used": int(len(common_panel)),
        "train_dropped_nan_or_const_signature_genes": dropped_tr_sig,
        "test_dropped_nan_or_const_signature_genes": dropped_te_sig,
        "test_aliases_applied": te_aliases,
    }
    (out_dir / "audit_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    # Module 2: Ordinary specimen bootstrap AUC + Matched Random Gene-Set vs Label-Permutation Nulls
    obs_auc = concordance(s_te_full[y_te == 1], s_te_full[y_te == 0])
    boot_aucs = []
    n_te = len(y_te)
    for _ in range(n_boot):
        idx = rng.integers(0, n_te, size=n_te)
        yb = y_te[idx]
        if yb.sum() == 0 or yb.sum() == n_te:
            continue
        sb = s_te_full[idx]
        boot_aucs.append(concordance(sb[yb == 1], sb[yb == 0]))
    if not boot_aucs:
        raise ValueError("All bootstrap resamples had a single class; cannot compute AUC CI.")
    auc_lo, auc_hi = np.quantile(boot_aucs, [0.025, 0.975])

    te_nz = te_h[te_ids].apply(pd.to_numeric, errors="coerce").dropna(axis=0)
    te_nz = te_nz.loc[te_nz.std(axis=1, ddof=0) > 0]
    n_u_k, n_d_k = len(te_u), len(te_d)
    if len(te_nz) < (n_u_k + n_d_k):
        raise ValueError(
            f"Too few complete non-zero-variance background genes ({len(te_nz)}) "
            f"to draw matched random gene sets of size {n_u_k + n_d_k}."
        )
    mat = ((te_nz.T - te_nz.mean(axis=1)) / te_nz.std(axis=1, ddof=0)).T.to_numpy(float)
    rset_aucs, lperm_aucs = [], []
    for _ in range(n_null):
        picks = rng.choice(len(mat), n_u_k + n_d_k, replace=False)
        if weights_map:
            w_draw = np.array([float(weights_map[g]) for g in (te_u + te_d)], dtype=float)
            rs = mat[picks].T @ w_draw
        else:
            rs = (mat[picks[:n_u_k]].mean(axis=0) if n_u_k else 0.0) - (mat[picks[n_u_k:]].mean(axis=0) if n_d_k else 0.0)
        rset_aucs.append(concordance(rs[y_te == 1], rs[y_te == 0]))
        yp = rng.permutation(y_te)
        lperm_aucs.append(concordance(s_te_full[yp == 1], s_te_full[yp == 0]))

    rset_arr, lperm_arr = np.asarray(rset_aucs), np.asarray(lperm_aucs)
    k_rset = int((rset_arr >= obs_auc).sum())
    k_lperm = int((lperm_arr >= obs_auc).sum())
    disc_df = pd.DataFrame([
        {
            "signature": sig_name,
            "control": "matched_random_gene_sets",
            "gene_spec": f"{n_u_k}+{n_d_k}",
            "observed_auc": obs_auc,
            "auc_ci95_lo": float(auc_lo),
            "auc_ci95_hi": float(auc_hi),
            "null_mean": float(rset_arr.mean()),
            "null_sd": float(rset_arr.std(ddof=1)),
            "null_p95": float(np.quantile(rset_arr, 0.95)),
            "exceedances": k_rset,
            "n_draws": n_null,
            "empirical_p": (k_rset + 1) / (n_null + 1),
        },
        {
            "signature": sig_name,
            "control": "outcome_label_permutation",
            "gene_spec": "fixed_score",
            "observed_auc": obs_auc,
            "auc_ci95_lo": float(auc_lo),
            "auc_ci95_hi": float(auc_hi),
            "null_mean": float(lperm_arr.mean()),
            "null_sd": float(lperm_arr.std(ddof=1)),
            "null_p95": float(np.quantile(lperm_arr, 0.95)),
            "exceedances": k_lperm,
            "n_draws": n_null,
            "empirical_p": (k_lperm + 1) / (n_null + 1),
        },
    ])
    disc_df.to_csv(out_dir / "audit_discrimination_and_nulls.csv", index=False)

    # Module 3: Van Calster 4-metric calibration + explicit non-positive training slope warning
    beta_comm = fit_logistic_1d(s_tr_comm, y_tr)
    beta_full = fit_logistic_1d(s_tr_full, y_tr)

    def _slope_flag(b1: float, label: str) -> str:
        if b1 <= 0.0:
            msg = f"NON_POSITIVE_TRAINING_SLOPE(beta1={b1:.4f}; calibrator flips score orientation vs Module 2)"
            print(f"WARNING [{sig_name}/{label}]: {msg}", file=sys.stderr)
            return msg
        return "ok"

    warn_comm = _slope_flag(float(beta_comm[1]), "common_features")
    warn_full = _slope_flag(float(beta_full[1]), "full_panel")

    cal_within_comm = eval_calibration(y_te, beta_comm[0] + beta_comm[1] * s_te_within_comm)
    cal_fixed_comm = eval_calibration(y_te, beta_comm[0] + beta_comm[1] * s_te_fixed_comm)
    cal_within_full = eval_calibration(y_te, beta_full[0] + beta_full[1] * s_te_full)

    cal_df = pd.DataFrame([
        {
            "signature": sig_name, "normalization": "within_cohort_z", "n_features": int(len(common_panel)),
            "train_prev": float(y_tr.mean()), "train_logistic_slope": float(beta_comm[1]),
            "slope_sign_warning": warn_comm, **cal_within_comm,
        },
        {
            "signature": sig_name, "normalization": "fixed_training_ref_z", "n_features": int(len(common_panel)),
            "train_prev": float(y_tr.mean()), "train_logistic_slope": float(beta_comm[1]),
            "slope_sign_warning": warn_comm, **cal_fixed_comm,
        },
        {
            "signature": sig_name, "normalization": "within_cohort_z_full_test_panel", "n_features": int(len(te_u) + len(te_d)),
            "train_prev": float(y_tr.mean()), "train_logistic_slope": float(beta_full[1]),
            "slope_sign_warning": warn_full, **cal_within_full,
        },
    ])
    cal_df.to_csv(out_dir / "audit_calibration_counterfactual.csv", index=False)

    # Module 4 (optional): Dual-mode institutional overlap forensics (with alias_map applied to reference!)
    overlap_summary = None
    if reference_expr_path is not None:
        if reference_orient == "genes_by_samples":
            ref_raw = read_table_auto(reference_expr_path, index_col=0).T
        else:
            ref_raw = read_table_auto(reference_expr_path)
        ref, ref_aliases = harmonize_reference_columns(ref_raw, alias_map, site_col)
        has_site_col = site_col in ref.columns
        if target_site and not has_site_col:
            raise ValueError(
                f"Reference matrix lacks required --site-col '{site_col}' while --target-site '{target_site}' was specified."
            )
        ref_sites = ref[site_col].astype(str).str.strip() if has_site_col else None
        cand_genes = sorted(set(ref.columns).intersection(X_te.columns) - ({site_col} if has_site_col else set()))
        X_te_cand = X_te[cand_genes].apply(pd.to_numeric, errors="coerce")
        valid_te = [g for g in cand_genes if not X_te_cand[g].isna().any() and float(X_te_cand[g].std(ddof=0)) > 0.0]
        panel_all = ref[valid_te].apply(pd.to_numeric, errors="coerce").dropna(axis=0)
        if len(panel_all) == 0:
            raise ValueError("Reference expression matrix has 0 complete rows across valid shared genes.")
        if len(panel_all) >= 2:
            ref_sd = panel_all.std(ddof=0)
            ref_genes = [g for g in valid_te if float(ref_sd[g]) > 0.0]
            panel_all = panel_all[ref_genes]
        else:
            ref_genes = valid_te
        dropped_genes = len(cand_genes) - len(ref_genes)

        if len(ref_genes) < min_ref_genes:
            overlap_summary = {
                "overlap_status": "skipped_low_dimensionality",
                "overlap_warning": f"shared_reference_genes({len(ref_genes)})<min_ref_genes({min_ref_genes})",
                "min_ref_genes": int(min_ref_genes),
                "shared_reference_genes": int(len(ref_genes)),
                "reference_aliases_applied": json.dumps(ref_aliases, sort_keys=True),
                "dropped_zero_var_or_na_genes": int(dropped_genes),
                "reference_profiles": int(len(panel_all)),
                "test_specimens": int(len(te_ids)),
                "median_spearman_best_r": np.nan,
                "n_spearman_gt_0_95": np.nan,
                "target_site": target_site or "not_specified",
                "spearman_same_site_gt_0_95": np.nan,
                "spearman_cross_site_gt_0_95": np.nan,
                "median_zcos_best_r": np.nan,
                "n_zcos_gt_0_85": np.nan,
                "zcos_same_site_gt_0_85": np.nan,
                "zcos_cross_site_gt_0_85": np.nan,
                "zcos_unique_ref_rows_gt_0_85": np.nan,
                "zcos_duplicate_ref_row_collisions": np.nan,
                "median_zcos_margin_gt_0_85": np.nan,
                "min_zcos_margin_gt_0_85": np.nan,
            }
            pd.DataFrame([overlap_summary]).to_csv(out_dir / "audit_overlap_summary.csv", index=False)
        else:
            r_te = ranks_unit(X_te_cand[ref_genes])
            sim_all = r_te @ ranks_unit(panel_all).T
            best_idx = panel_all.index[sim_all.argmax(axis=1)]
            best_r = sim_all.max(axis=1)
            best_site = ref_sites.loc[best_idx].to_numpy() if ref_sites is not None else None
            gt95 = best_r > 0.95

            if len(panel_all) < 2:
                overlap_summary = {
                    "overlap_status": "zcos_requires_at_least_2_reference_profiles",
                    "overlap_warning": "single_reference_row_skipped_zcos" + ("" if has_site_col else ";missing_site_col"),
                    "min_ref_genes": int(min_ref_genes),
                    "shared_reference_genes": int(len(ref_genes)),
                    "reference_aliases_applied": json.dumps(ref_aliases, sort_keys=True),
                    "dropped_zero_var_or_na_genes": int(dropped_genes),
                    "reference_profiles": int(len(panel_all)),
                    "test_specimens": int(len(te_ids)),
                    "median_spearman_best_r": float(np.median(best_r)),
                    "n_spearman_gt_0_95": int(gt95.sum()),
                    "target_site": target_site or "not_specified",
                    "spearman_same_site_gt_0_95": int((gt95 & (best_site == target_site)).sum()) if (target_site and best_site is not None) else np.nan,
                    "spearman_cross_site_gt_0_95": int((gt95 & (best_site != target_site)).sum()) if (target_site and best_site is not None) else np.nan,
                    "median_zcos_best_r": np.nan,
                    "n_zcos_gt_0_85": np.nan,
                    "zcos_same_site_gt_0_85": np.nan,
                    "zcos_cross_site_gt_0_85": np.nan,
                    "zcos_unique_ref_rows_gt_0_85": np.nan,
                    "zcos_duplicate_ref_row_collisions": np.nan,
                    "median_zcos_margin_gt_0_85": np.nan,
                    "min_zcos_margin_gt_0_85": np.nan,
                }
            else:
                z_te_g = ((X_te_cand[ref_genes] - X_te_cand[ref_genes].mean()) / X_te_cand[ref_genes].std(ddof=0)).to_numpy(float)
                z_ref_g = ((panel_all - panel_all.mean()) / panel_all.std(ddof=0)).to_numpy(float)
                zsim = rows_unit(z_te_g) @ rows_unit(z_ref_g).T
                z_ord = np.argsort(-zsim, axis=1)
                z_best_r = zsim[np.arange(len(zsim)), z_ord[:, 0]]
                z_margin = z_best_r - zsim[np.arange(len(zsim)), z_ord[:, 1]]
                z_best_idx = panel_all.index[z_ord[:, 0]]
                z_best_site = ref_sites.loc[z_best_idx].to_numpy() if ref_sites is not None else None
                z_gt85 = z_best_r > 0.85
                n_gt85 = int(z_gt85.sum())
                n_uniq85 = int(len(set(z_best_idx[z_gt85])))
                n_coll85 = n_gt85 - n_uniq85
                min_m85 = float(np.min(z_margin[z_gt85])) if n_gt85 > 0 else np.nan

                warn_parts = []
                if not has_site_col:
                    warn_parts.append("missing_site_col_institutional_breakdown_unavailable")
                if len(ref_genes) < 25:
                    warn_parts.append(f"low_gene_count(p={len(ref_genes)}<25)")
                if len(te_ids) < 20:
                    warn_parts.append(f"small_test_cohort(n={len(te_ids)}<20)")
                if n_coll85 > 0:
                    warn_parts.append(f"duplicate_ref_row_collisions({n_coll85})")
                if n_gt85 > 0 and min_m85 < 0.10:
                    warn_parts.append(f"narrow_top2_margin(min={min_m85:.3f}<0.10)")

                overlap_summary = {
                    "overlap_status": "ok",
                    "overlap_warning": ";".join(warn_parts) if warn_parts else "ok",
                    "min_ref_genes": int(min_ref_genes),
                    "shared_reference_genes": len(ref_genes),
                    "reference_aliases_applied": json.dumps(ref_aliases, sort_keys=True),
                    "dropped_zero_var_or_na_genes": int(dropped_genes),
                    "reference_profiles": int(len(panel_all)),
                    "test_specimens": int(len(te_ids)),
                    "median_spearman_best_r": float(np.median(best_r)),
                    "n_spearman_gt_0_95": int(gt95.sum()),
                    "target_site": target_site or "not_specified",
                    "spearman_same_site_gt_0_95": int((gt95 & (best_site == target_site)).sum()) if (target_site and best_site is not None) else np.nan,
                    "spearman_cross_site_gt_0_95": int((gt95 & (best_site != target_site)).sum()) if (target_site and best_site is not None) else np.nan,
                    "median_zcos_best_r": float(np.median(z_best_r)),
                    "n_zcos_gt_0_85": n_gt85,
                    "zcos_same_site_gt_0_85": int((z_gt85 & (z_best_site == target_site)).sum()) if (target_site and z_best_site is not None) else np.nan,
                    "zcos_cross_site_gt_0_85": int((z_gt85 & (z_best_site != target_site)).sum()) if (target_site and z_best_site is not None) else np.nan,
                    "zcos_unique_ref_rows_gt_0_85": n_uniq85,
                    "zcos_duplicate_ref_row_collisions": n_coll85,
                    "median_zcos_margin_gt_0_85": float(np.median(z_margin[z_gt85])) if n_gt85 > 0 else np.nan,
                    "min_zcos_margin_gt_0_85": min_m85,
                }
            pd.DataFrame([overlap_summary]).to_csv(out_dir / "audit_overlap_summary.csv", index=False)

    return {
        "coverage": coverage,
        "discrimination": disc_df.to_dict(orient="records"),
        "calibration": cal_df.to_dict(orient="records"),
        "overlap": overlap_summary,
    }


def run_self_test() -> None:
    """Self-contained 4-module verification + 18 adversarial unit tests (works after `pip install .`
    and in GigaDB link-only mode; additionally runs exact <1e-8 MeningiomaRiskBench parity checks
    when local benchmark inputs/results are present)."""
    import tempfile

    # 1. Always run self-contained synthetic 4-module verification + 18 boundary tests
    sig_spec = dict(DEFAULT_SYNTHETIC_SIG)
    _run_edge_unit_tests(sig_spec)

    # 2. If full MeningiomaRiskBench benchmark data are present alongside this file, verify <1e-8 parity
    tr_p = ROOT / "input/expr/GSE16581_log2array_symbol.tsv.gz"
    te_p = ROOT / "input/expr/GSE136661_log2CPM_symbol.tsv.gz"
    u_p = ROOT / "input/expr/GSE183653_log2TPM_symbol.tsv.gz"
    cl_p = ROOT / "input/clinical/clinical_master.tsv"
    gm_p = ROOT / "results/grade_metrics.csv"
    cf_p = ROOT / "results/fixed_reference_calibration.csv"
    ed4f_p = ROOT / "input/ed4f_reference.csv"
    sig_file = ROOT / "examples" / "morshed11_signature.json"

    parity_notes = []
    if tr_p.exists() and te_p.exists() and cl_p.exists() and gm_p.exists():
        real_sig = json.loads(sig_file.read_text(encoding="utf-8")) if sig_file.exists() else sig_spec
        ref_arg = ed4f_p if ed4f_p.exists() else None
        with tempfile.TemporaryDirectory() as tmp:
            res = run_audit(
                train_expr_path=tr_p,
                train_clin_path=cl_p,
                test_expr_path=te_p,
                test_clin_path=cl_p,
                sig_spec=real_sig,
                id_col="sample_id",
                outcome_col="WHO_grade",
                positive_values={"2", "3"},
                out_dir=Path(tmp),
                reference_expr_path=ref_arg,
                site_col="Cohort",
                target_site="Baylor" if ref_arg else "",
                n_boot=200,
                n_null=200,
                seed=20261116,
            )
        cov = res["coverage"]
        require((cov["test_up_found"], cov["test_down_found"]) == (6, 5), f"Coverage mismatch: {cov}")
        require(cov["test_aliases_applied"] == {"CDC50B": "TMEM30B"}, f"Unexpected alias map: {cov}")
        require(cov["common_features_used"] == 10, f"Expected 10 common features, got {cov['common_features_used']}")
        require(cov["coverage_complete"] is False and cov["train_missing_signature_genes"] == ["LINC02593"], "Train missing check failed.")
        disc_r = {d["control"]: d for d in res["discrimination"]}
        require(abs(disc_r["matched_random_gene_sets"]["observed_auc"] - 0.8535706717524899) < 1e-8, "AUC parity failed.")
        cal_rows = {c["normalization"]: c for c in res["calibration"]}
        cal_full = cal_rows["within_cohort_z_full_test_panel"]
        gm = pd.read_csv(gm_p)
        ref_row = gm[(gm["cohort"] == "GSE136661") & (gm["subset"] == "all") & (gm["model"] == "Morshed11_P")].iloc[0]
        for metric in ("auc", "oe", "citl", "slope", "brier"):
            require(abs(cal_full[metric] - float(ref_row[metric])) < 1e-8, f"Full-panel parity mismatch on {metric}")
        parity_notes.append("GSE16581->GSE136661 parity (<1e-8)")

        if u_p.exists() and cf_p.exists():
            with tempfile.TemporaryDirectory() as tmp2:
                res_cf = run_audit(
                    train_expr_path=u_p,
                    train_clin_path=cl_p,
                    test_expr_path=te_p,
                    test_clin_path=cl_p,
                    sig_spec=real_sig,
                    id_col="sample_id",
                    outcome_col="WHO_grade",
                    positive_values={"2", "3"},
                    out_dir=Path(tmp2),
                    n_boot=20,
                    n_null=20,
                    seed=20261116,
                    strict_coverage=True,
                )
            cf_tbl = pd.read_csv(cf_p)
            cf_ref = cf_tbl[
                (cf_tbl["transfer_id"] == "cross_unit_ucsf_to_baylor")
                & (cf_tbl["model"] == "Morshed11_P")
                & (cf_tbl["normalization"] == "fixed_ref_z")
            ].iloc[0]
            cal_cf_row = {c["normalization"]: c for c in res_cf["calibration"]}["fixed_training_ref_z"]
            for metric in ("auc", "oe", "citl", "slope", "brier"):
                require(abs(cal_cf_row[metric] - float(cf_ref[metric])) < 1e-8, f"Fixed-ref parity mismatch on {metric}")
            parity_notes.append("GSE183653->GSE136661 fixed_ref_z parity (<1e-8)")

        if ref_arg is not None:
            ov = res["overlap"]
            require(ov["shared_reference_genes"] == 33, f"Expected 33 shared ED4f genes, got {ov['shared_reference_genes']}")
            require(ov["n_spearman_gt_0_95"] == 50 and ov["spearman_cross_site_gt_0_95"] == 48, "Spearman overlap parity failed.")
            require(ov["n_zcos_gt_0_85"] == 84 and ov["zcos_same_site_gt_0_85"] == 84 and ov["zcos_cross_site_gt_0_85"] == 0, "z-cos parity failed.")
            parity_notes.append("ED4f 33-gene overlap parity (Spearman 2/48 vs z-cos 84/0)")
        else:
            parity_notes.append("link_only_skipped: ed4f_reference.csv omitted")
    else:
        parity_notes.append("standalone installed-package mode (repo inputs not co-located)")

    print(
        f"SELF-TEST PASS (audit_signature.py v{__version__}): 18 self-contained unit & boundary tests verified "
        f"[{' | '.join(parity_notes)}]."
    )


def _run_edge_unit_tests(sig_spec: dict) -> None:
    """Verify 18 self-contained edge-case & regression guards using isolated synthetic fixtures."""
    import subprocess
    import tempfile

    # 0. Verify --help exits 0 (argparse %% escaping) and includes --strict-coverage & --reference-orient
    hp = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--help"], capture_output=True, text=True)
    require(
        hp.returncode == 0 and "--min-ref-genes" in hp.stdout and "--strict-coverage" in hp.stdout and "--reference-orient" in hp.stdout,
        f"--help failed: {hp.stderr}",
    )

    rng = np.random.default_rng(12345)
    genes = sorted(set(sig_spec["up_genes"] + sig_spec["down_genes"])) + [f"BG{i}" for i in range(40)]
    genes = [g if g != "TMEM30B" else "CDC50B" for g in genes]
    samples = [f"S{i:02d}" for i in range(24)]
    expr = pd.DataFrame(rng.normal(size=(len(genes), len(samples))), index=genes, columns=samples)
    # Inject true directional signal for positive samples S00..S11
    for g in sig_spec["up_genes"]:
        expr.loc[g, samples[:12]] += 1.5
    for g in sig_spec["down_genes"]:
        gg = "CDC50B" if g == "TMEM30B" else g
        expr.loc[gg, samples[:12]] -= 1.5
    y_bin = ["2.0"] * 12 + ["1.0"] * 12
    clin = pd.DataFrame({"sample_id": samples, "WHO_grade": y_bin})

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        ep = tdir / "expr.tsv"
        cp = tdir / "clin.tsv"
        expr.to_csv(ep, sep="\t")
        clin.to_csv(cp, sep="\t", index=False)

        # 1. Float outcome token '2.0' vs normalized '2' & explicit negative_values
        out1 = run_audit(ep, cp, ep, cp, sig_spec, "sample_id", "WHO_grade", {"2.0"}, tdir / "o1", negative_values={"1.0"}, n_boot=20, n_null=20, strict_coverage=True)
        require(out1["coverage"]["train_events"] == 12 and out1["coverage"]["coverage_complete"] is True, "Test 1 failed.")

        # 2. Ambiguous 'Unknown' outcome string raises ValueError
        clin_unk = clin.copy()
        clin_unk.loc[0, "WHO_grade"] = "Unknown"
        cp_unk = tdir / "clin_unk.tsv"
        clin_unk.to_csv(cp_unk, sep="\t", index=False)
        for bad_neg in (None, {"1"}):
            raised = False
            try:
                run_audit(ep, cp_unk, ep, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o2", negative_values=bad_neg, n_boot=20, n_null=20)
            except ValueError:
                raised = True
            require(raised, "Test 2 failed: Unknown outcome label must raise ValueError.")

        # 3. Duplicate sample_id raises ValueError
        clin_dup = pd.concat([clin, clin.iloc[[0]]], ignore_index=True)
        cp_dup = tdir / "clin_dup.tsv"
        clin_dup.to_csv(cp_dup, sep="\t", index=False)
        raised = False
        try:
            run_audit(ep, cp_dup, ep, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o3", n_boot=20, n_null=20)
        except ValueError:
            raised = True
        require(raised, "Test 3 failed: Duplicate clinical sample_id must raise ValueError.")

        # 4. NaN inside a background gene does not contaminate Module 2 null draws
        expr_nan = expr.copy()
        expr_nan.loc["BG0", "S00"] = np.nan
        ep_nan = tdir / "expr_nan.tsv"
        expr_nan.to_csv(ep_nan, sep="\t")
        out4 = run_audit(ep, cp, ep_nan, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o4", n_boot=20, n_null=50)
        rset_row = [d for d in out4["discrimination"] if d["control"] == "matched_random_gene_sets"][0]
        require(not np.isnan(rset_row["null_mean"]) and rset_row["null_mean"] > 0.25, "Test 4 failed.")

        # 5. Zero-variance gene in reference matrix dropped cleanly
        ref_cols = [f"BG{i}" for i in range(1, 26)]
        ref_df = pd.DataFrame(rng.normal(size=(30, len(ref_cols))), columns=ref_cols)
        ref_df["BG1"] = 5.0
        ref_df["Cohort"] = ["SiteA"] * 15 + ["SiteB"] * 15
        rp_zv = tdir / "ref_zv.csv"
        ref_df.to_csv(rp_zv, index=False)
        out5 = run_audit(ep, cp, ep, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o5", reference_expr_path=rp_zv, target_site="SiteA", n_boot=20, n_null=20)
        require(out5["overlap"]["overlap_status"] == "ok" and out5["overlap"]["dropped_zero_var_or_na_genes"] == 1, "Test 5 failed.")

        # 6. Single-row reference profile guard
        rp_1 = tdir / "ref_1row.csv"
        ref_df.iloc[[0]].to_csv(rp_1, index=False)
        out6 = run_audit(ep, cp, ep, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o6", reference_expr_path=rp_1, target_site="SiteA", n_boot=20, n_null=20)
        require(out6["overlap"]["overlap_status"] == "zcos_requires_at_least_2_reference_profiles", "Test 6 failed.")

        # 7. Low gene count (p = 5 < 20) guard
        rp_5 = tdir / "ref_5g.csv"
        ref_df[[f"BG{i}" for i in range(1, 6)] + ["Cohort"]].to_csv(rp_5, index=False)
        out7 = run_audit(ep, cp, ep, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o7", reference_expr_path=rp_5, target_site="SiteA", n_boot=20, n_null=20)
        require(out7["overlap"]["overlap_status"] == "skipped_low_dimensionality", "Test 7 failed.")

        # 8. Missing --site-col when --target-site provided raises ValueError
        rp_nosite = tdir / "ref_nosite.csv"
        ref_df[ref_cols].to_csv(rp_nosite, index=False)
        raised = False
        try:
            run_audit(ep, cp, ep, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o8", reference_expr_path=rp_nosite, site_col="Cohort", target_site="SiteA", n_boot=20, n_null=20)
        except ValueError:
            raised = True
        require(raised, "Test 8 failed.")

        # 9. Invalid numeric guards fail before creating output directory
        for kw in ({"min_ref_genes": 0}, {"n_boot": 0}, {"n_null": 1}):
            bad_out = tdir / f"bad_{list(kw.keys())[0]}"
            raised = False
            try:
                run_audit(ep, cp, ep, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, bad_out, **kw)
            except ValueError:
                raised = True
            require(raised and not bad_out.exists(), f"Test 9 failed for {kw}.")

        # 10. Whitespace stripping in site_col/target_site & gene row index (Bug C)
        expr_gws = expr.copy()
        expr_gws.index = [f" {g} " if g == "CDK6" else g for g in expr_gws.index]
        ep_gws = tdir / "expr_gws.tsv"
        expr_gws.to_csv(ep_gws, sep="\t")
        ref_ws = expr.loc[ref_cols].T.copy().reset_index(drop=True)
        ref_ws["Cohort"] = [" SiteA "] * len(ref_ws)
        rp_ws = tdir / "ref_ws.csv"
        ref_ws.to_csv(rp_ws, index=False)
        out10 = run_audit(ep_gws, cp, ep_gws, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o10", reference_expr_path=rp_ws, target_site="SiteA ", n_boot=20, n_null=20, strict_coverage=True)
        require(out10["coverage"]["coverage_complete"] is True and out10["overlap"]["zcos_same_site_gt_0_85"] == len(samples), "Test 10 failed.")

        # 11. Incomplete signature coverage & --strict-coverage
        expr_miss = expr.drop(index=["LINC02593"])
        ep_miss = tdir / "expr_miss.tsv"
        expr_miss.to_csv(ep_miss, sep="\t")
        out11 = run_audit(ep, cp, ep_miss, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o11", n_boot=20, n_null=20, strict_coverage=False)
        require(out11["coverage"]["coverage_complete"] is False and out11["coverage"]["test_missing_signature_genes"] == ["LINC02593"], "Test 11a failed.")
        raised = False
        try:
            run_audit(ep, cp, ep_miss, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o11s", n_boot=20, n_null=20, strict_coverage=True)
        except ValueError:
            raised = True
        require(raised, "Test 11b failed.")

        # 12. require() unconditionally raises RuntimeError (python -O safe)
        raised_rt = False
        try:
            require(False, "intentional_guard_check")
        except RuntimeError:
            raised_rt = True
        require(raised_rt, "Test 12 failed.")

        # 13. Zero-weight gene in weights_map must NOT be misclassified as missing (Bug A)
        sig_zw = {"name": "ZeroW", "weights": {"CDK6": 1.0, "PGR": -1.0, "BG0": 0.0}}
        out13 = run_audit(ep, cp, ep, cp, sig_zw, "sample_id", "WHO_grade", {"2"}, tdir / "o13", n_boot=20, n_null=20, strict_coverage=True)
        require(
            out13["coverage"]["coverage_complete"] is True
            and out13["coverage"]["train_missing_signature_genes"] == []
            and out13["coverage"]["zero_weight_genes_declared"] == ["BG0"],
            f"Test 13 (Bug A zero-weight) failed: {out13['coverage']}",
        )

        # 14. Module 4 applies alias_map to reference matrix columns (Bug B)
        ref_al_cols = ["CDC50B"] + [f"BG{i}" for i in range(1, 25)]
        ref_al = expr.loc[ref_al_cols].T.copy().reset_index(drop=True)
        ref_al["Cohort"] = ["SiteA"] * len(ref_al)
        rp_al = tdir / "ref_al.csv"
        ref_al.to_csv(rp_al, index=False)
        out14 = run_audit(ep, cp, ep, cp, sig_spec, "sample_id", "WHO_grade", {"2"}, tdir / "o14", reference_expr_path=rp_al, target_site="SiteA", n_boot=20, n_null=20)
        require(
            out14["overlap"]["shared_reference_genes"] == 25 and "CDC50B" in out14["overlap"]["reference_aliases_applied"],
            f"Test 14 (Bug B reference alias_map) failed: {out14['overlap']}",
        )

        # 15. Overlap between up_genes and down_genes must raise ValueError (Bug D1)
        sig_ov = {"name": "BadUD", "up_genes": ["CDK6", "PGR"], "down_genes": ["PGR"]}
        raised = False
        try:
            run_audit(ep, cp, ep, cp, sig_ov, "sample_id", "WHO_grade", {"2"}, tdir / "o15", n_boot=20, n_null=20)
        except ValueError:
            raised = True
        require(raised, "Test 15 (Bug D1 up/down overlap) failed.")

        # 16. Empty weights: {} paired with valid up_genes/down_genes falls back cleanly to direction-only (Bug D2)
        sig_ew = dict(sig_spec, weights={})
        out16 = run_audit(ep, cp, ep, cp, sig_ew, "sample_id", "WHO_grade", {"2"}, tdir / "o16", n_boot=20, n_null=20)
        require(out16["coverage"]["scoring_mode"] == "direction_only", "Test 16 (Bug D2 empty weights) failed.")

        # 17. Reversed signature orientation triggers explicit non-positive training slope warning (Bug E)
        sig_rev = {"name": "Reversed", "up_genes": sig_spec["down_genes"], "down_genes": sig_spec["up_genes"], "alias_map": sig_spec["alias_map"]}
        out17 = run_audit(ep, cp, ep, cp, sig_rev, "sample_id", "WHO_grade", {"2"}, tdir / "o17", n_boot=20, n_null=20)
        cal17 = out17["calibration"][0]
        require(
            cal17["train_logistic_slope"] < 0.0 and "NON_POSITIVE_TRAINING_SLOPE" in cal17["slope_sign_warning"],
            f"Test 17 (Bug E negative training slope warning) failed: {cal17}",
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reusable Cancer-Agnostic Binary-Outcome Transcriptomic Signature Audit CLI (MeningiomaRiskBench)"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-contained 4-module verification & boundary tests")
    parser.add_argument("--train-expr", type=Path, help="Training expression matrix (genes x samples, TSV/CSV, optional .gz)")
    parser.add_argument("--train-clinical", type=Path, help="Training clinical metadata table (TSV/CSV)")
    parser.add_argument("--test-expr", type=Path, help="Evaluation expression matrix (genes x samples, TSV/CSV, optional .gz)")
    parser.add_argument("--test-clinical", type=Path, help="Evaluation clinical metadata table (TSV/CSV)")
    parser.add_argument("--signature", type=Path, help="JSON file specifying name, up_genes/down_genes or weights, and optional alias_map")
    parser.add_argument("--id-col", type=str, default="sample_id", help="Sample ID column name in clinical tables")
    parser.add_argument("--outcome-col", type=str, default="outcome", help="Outcome column name in clinical tables")
    parser.add_argument("--positive-values", type=str, default="1", help="Comma-separated positive class values (e.g. '2,3' or '1')")
    parser.add_argument("--negative-values", type=str, default=None, help="Optional comma-separated negative class values for strict validation (e.g. '1' or '0')")
    parser.add_argument("--reference-expr", type=Path, default=None, help="Optional reference matrix for Module 4 overlap audit")
    parser.add_argument("--reference-orient", type=str, default="samples_by_genes", choices=["samples_by_genes", "genes_by_samples"], help="Orientation of --reference-expr (default: samples_by_genes)")
    parser.add_argument("--site-col", type=str, default="Cohort", help="Institution/site column name in reference matrix")
    parser.add_argument("--target-site", type=str, default="", help="Evaluation cohort's institution label in reference matrix")
    parser.add_argument("--min-ref-genes", type=int, default=20, help="Minimum shared valid reference genes required to run Module 4 overlap test (default: 20)")
    parser.add_argument("--n-boot", type=int, default=1000, help="Ordinary bootstrap resamples for AUC 95%% CI (must be >= 1)")
    parser.add_argument("--n-null", type=int, default=1000, help="Null draws for matched random gene sets & label permutations (must be >= 2)")
    parser.add_argument("--seed", type=int, default=20261116, help="Random seed")
    parser.add_argument("--strict-coverage", action="store_true", help="Fail with ValueError if any active signature gene is missing or zero-variance in train or test")
    parser.add_argument("--out-dir", type=Path, default=Path("audit_output"), help="Output directory for audit CSV/JSON files")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    req = [args.train_expr, args.train_clinical, args.test_expr, args.test_clinical, args.signature]
    if any(x is None for x in req):
        parser.error("Provide --self-test OR all of --train-expr, --train-clinical, --test-expr, --test-clinical, --signature.")

    sig_spec = json.loads(args.signature.read_text(encoding="utf-8"))
    pos_vals = {norm_token(v) for v in args.positive_values.split(",") if v.strip()}
    neg_vals = (
        {norm_token(v) for v in args.negative_values.split(",") if v.strip()}
        if args.negative_values is not None
        else None
    )
    res = run_audit(
        train_expr_path=args.train_expr,
        train_clin_path=args.train_clinical,
        test_expr_path=args.test_expr,
        test_clin_path=args.test_clinical,
        sig_spec=sig_spec,
        id_col=args.id_col,
        outcome_col=args.outcome_col,
        positive_values=pos_vals,
        negative_values=neg_vals,
        out_dir=args.out_dir,
        reference_expr_path=args.reference_expr,
        reference_orient=args.reference_orient,
        site_col=args.site_col,
        target_site=args.target_site,
        min_ref_genes=args.min_ref_genes,
        n_boot=args.n_boot,
        n_null=args.n_null,
        seed=args.seed,
        strict_coverage=args.strict_coverage,
    )
    print(f"Audit complete for {sig_spec.get('name', 'CustomSignature')}. Outputs written to {args.out_dir}")
    print(json.dumps(res["coverage"], indent=2))


if __name__ == "__main__":
    main()
