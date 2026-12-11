#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark.py (MeningiomaRiskBench v1.0.0 — GigaScience Research Article)
End-to-end public-data verifiability benchmark and reproducibility-audit suite
for meningioma molecular risk models.

Key methodological features:
  - Native two-zone GigaDB support: runs cleanly with exit code 0 in both full-archive
    mode (all Zone-A + Zone-B files present) and GigaDB link-only mode (when the 6
    Zone-B publisher-restricted files are omitted; skips only MOESM4 / Choudhury modules
    and logs `link_only_skipped`).
  - Zero bare `assert` statements (all runtime invariants enforced via `require()`, 100%
    safe under `python -O`).
  - Exact analytical DeLong paired ROC tests + correlation-preserving Westfall-Young maxT
    (shared resample weights across overlapping Baylor all/primary sets + separate
    10-contrast non-overlapping primary family).
  - Clean Layer-2 L2 refitting with strict fold-internal cohort z-standardisation,
    per-panel 5x5 CV regularisation grid (Olar18_L2, Olar10_L2, Olar8_undisc_L2,
    Morshed9_L2), Morshed9_L1 comparator, and 200 expression/variance-matched random L2 controls.
  - Clean without-replacement fine proliferation-correlation-matched random nulls
    (50-NN primary + 50-bin sensitivity, excluding PROLIF30 & target panel genes, with
    explicit matched-correlation diagnostics) plus nested logistic LRTs and meningioma
    neuropathology/CNV biology controls (MKI67 - PGR, 1p/6q/14q arm-loss proxies, MDM4,
    and 61-tumour non-overlapping Baylor residualisation).
  - Baylor primary (n=145) two-endpoint reconciliation including WHO grade + EOR
    (STR vs GTR) multivariable recurrence adjustment, overlap-stratified interaction,
    and Discovery vs Validation follow-up maturity audit.
  - Gene-centered cosine overlap forensics (z-cos) with threshold (0.80/0.85/0.90) and
    within-primary sensitivity, non-best-match background distribution checks, GSE189672
    cross-linkage (84/84), and single-model matched vs unmatched DD decomposition.
  - Joint calibrator+test bootstrap sensitivity (GSE16581 + external sets) and explicit
    separation accounting (n_valid_slopes, pct_slopes_separated, Firth penalized slope)
    in fixed-reference calibration counterfactuals.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2, kruskal, mannwhitneyu, norm, rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "input"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

ALIAS_MAP = {
    "CDC50B": "TMEM30B",
    "CYR61": "CCN1",
    "RP11-54O7.3": "LINC02593",
}

GROUPS = {
    "Olar18": (
        ["RUNDC3B", "ANGPT2", "PHLDA2", "CAV2", "EDNRA", "SCG2"],
        ["FMO2", "MLPH", "RHOBTB3", "LAMP5"],
    ),
    "Morshed11_P": (
        ["CDK6", "CDKN2C", "CKS2", "KIF20A", "PGK1", "TAGLN"],
        ["ARID1B", "ESR1", "LINC02593", "PGR", "TMEM30B"],
    ),
    "Morshed11_C": (
        ["CDK6", "CDKN2C", "CKS2", "KIF20A", "PGK1", "TAGLN"],
        ["ESR1", "PGR"],
    ),
}
OLAR10_PUB = GROUPS["Olar18"][0] + GROUPS["Olar18"][1]
OLAR8_UNDISC = ["C1QA", "CDKN1A", "DKK3", "EXT1", "FGF9", "SEMA3C", "SLC1A3", "TSPAN7"]
OLAR18_ALL = OLAR10_PUB + OLAR8_UNDISC

B = 2000
SEED = 20261116
NATMED_LAMBDA = 10.0
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"Benchmark invariant failed: {msg}")


def weighted_concordance_1d(w_row: np.ndarray, y: np.ndarray, s: np.ndarray) -> float:
    pos_m = y == 1
    neg_m = y == 0
    wp, wn = w_row[pos_m], w_row[neg_m]
    sp, sn = s[pos_m], s[neg_m]
    comp = (sp[:, None] > sn).astype(float) + 0.5 * (sp[:, None] == sn)
    return float((wp @ comp @ wn) / (wp.sum() * wn.sum()))


def weighted_auc_batch(W: np.ndarray, y: np.ndarray, s: np.ndarray) -> np.ndarray:
    npos = W @ y
    nneg = W @ (1 - y)
    pos, neg = s[y == 1], s[y == 0]
    comp = (pos[:, None] > neg).astype(float) + 0.5 * (pos[:, None] == neg)
    return np.sum((W[:, y == 1] @ comp) * W[:, y == 0], axis=1) / (npos * nneg)


def delong_paired_test(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> tuple[float, float, float, float, float]:
    """Exact analytical DeLong (1988) paired two-sided ROC AUC test; returns (delta, se, z, p_two, auc1)."""
    pos_m = y == 1
    neg_m = y == 0
    m = int(pos_m.sum())
    n = int(neg_m.sum())

    def _struct(s: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        sp, sn = s[pos_m], s[neg_m]
        comp = (sp[:, None] > sn).astype(float) + 0.5 * (sp[:, None] == sn)
        v10 = comp.mean(axis=1)
        v01 = comp.mean(axis=0)
        return float(v10.mean()), v10, v01

    a1, v10_1, v01_1 = _struct(s1)
    a2, v10_2, v01_2 = _struct(s2)
    diff_10 = v10_1 - v10_2
    diff_01 = v01_1 - v01_2
    s10 = float(np.var(diff_10, ddof=1)) if m > 1 else 0.0
    s01 = float(np.var(diff_01, ddof=1)) if n > 1 else 0.0
    var_d = s10 / m + s01 / n
    se_d = float(np.sqrt(max(var_d, 1e-18)))
    delta = a1 - a2
    z = delta / se_d
    p = float(2.0 * norm.sf(abs(z)))
    return delta, se_d, z, p, a1


def harmonize_gene_index(df: pd.DataFrame) -> pd.DataFrame:
    present = set(df.index)
    rename_dict = {
        alias: canon
        for alias, canon in ALIAS_MAP.items()
        if alias in present and canon not in present
    }
    if rename_dict:
        df = df.rename(index=rename_dict)
    require(df.index.is_unique, "Duplicate gene symbols after alias harmonization!")
    return df


def load_expr_subset(path: Path, keep_genes: set[str]) -> pd.DataFrame:
    fetch = set(keep_genes).union(ALIAS_MAP.keys())
    batches = pd.read_csv(path, sep="\t", index_col=0, chunksize=4000)
    sub = pd.concat([part.loc[part.index.isin(fetch)] for part in batches])
    sub = harmonize_gene_index(sub)
    sub = sub.loc[sub.index.isin(keep_genes)]
    return sub.T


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


def fit_firth_logistic_1d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact Firth (Jeffreys-prior) penalized 1D logistic regression with penalized-likelihood backtracking line search."""
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(2, dtype=float)

    def _firth_obj(b: np.ndarray) -> float:
        eta = np.clip(X @ b, -30.0, 30.0)
        ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        p_v = sigmoid(eta)
        w_v = np.clip(p_v * (1.0 - p_v), 1e-12, None)
        I_m = X.T @ (w_v[:, None] * X)
        det = float(np.linalg.det(I_m))
        return ll + 0.5 * float(np.log(max(det, 1e-30)))

    cur_obj = _firth_obj(beta)
    for _ in range(100):
        p = sigmoid(np.clip(X @ beta, -30.0, 30.0))
        w = np.clip(p * (1.0 - p), 1e-12, None)
        I = X.T @ (w[:, None] * X)
        if abs(np.linalg.det(I)) < 1e-12:
            I = I + np.eye(2) * 1e-8
        I_inv = np.linalg.inv(I)
        h = w * np.sum((X @ I_inv) * X, axis=1)
        g = X.T @ (y - p + h * (0.5 - p))
        step = I_inv @ g
        max_s = float(np.max(np.abs(step)))
        if max_s > 2.5:
            step = step * (2.5 / max_s)
        alpha = 1.0
        accepted = False
        for _ in range(20):
            cand = beta + alpha * step
            cand_obj = _firth_obj(cand)
            if np.isfinite(cand_obj) and cand_obj >= cur_obj - 1e-10:
                beta = cand
                cur_obj = cand_obj
                accepted = True
                break
            alpha *= 0.5
        if not accepted or float(np.max(np.abs(alpha * step))) < 1e-9:
            break
    return beta


def fit_l2_logistic(X_tr: np.ndarray, y_tr: np.ndarray, C: float) -> np.ndarray:
    X_aug = np.column_stack([np.ones(len(X_tr)), X_tr])
    beta = np.zeros(X_aug.shape[1], dtype=float)
    pen = np.diag([0.0] + [1.0 / C] * X_tr.shape[1])
    for _ in range(50):
        p = sigmoid(X_aug @ beta)
        step = np.linalg.solve(
            X_aug.T @ ((p * (1.0 - p))[:, None] * X_aug) + pen,
            X_aug.T @ (y_tr - p) - pen @ beta,
        )
        beta += step
        if np.max(np.abs(step)) < 1e-11:
            break
    return beta


def fit_citl_batch(W: np.ndarray, y: np.ndarray, lp: np.ndarray) -> np.ndarray:
    npos = W @ y
    alpha = np.zeros(len(W), dtype=float)
    for _ in range(20):
        q = sigmoid(lp[None, :] + alpha[:, None])
        grad = npos - (W * q).sum(axis=1)
        hess = np.clip((W * q * (1.0 - q)).sum(axis=1), 1e-12, None)
        step = grad / hess
        alpha += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return alpha


def fit_slope_batch(W: np.ndarray, y: np.ndarray, lp: np.ndarray) -> np.ndarray:
    a = np.zeros(len(W), dtype=float)
    b = np.ones(len(W), dtype=float)
    lp_row = lp[None, :]
    y_row = y[None, :]
    for _ in range(25):
        eta = np.clip(a[:, None] + b[:, None] * lp_row, -30.0, 30.0)
        q = sigmoid(eta)
        r = y_row - q
        v = np.clip(q * (1.0 - q), 1e-12, None)
        wv = W * v
        g0 = (W * r).sum(axis=1)
        g1 = (W * r * lp_row).sum(axis=1)
        h00 = wv.sum(axis=1)
        h01 = (wv * lp_row).sum(axis=1)
        h11 = (wv * lp_row * lp_row).sum(axis=1)
        det = h00 * h11 - h01 * h01
        bad = det < 1e-10
        h00_s = np.where(bad, h00 + 1e-6, h00)
        h11_s = np.where(bad, h11 + 1e-6, h11)
        det_s = h00_s * h11_s - h01 * h01
        da = np.clip((h11_s * g0 - h01 * g1) / det_s, -5.0, 5.0)
        db = np.clip((-h01 * g0 + h00_s * g1) / det_s, -5.0, 5.0)
        a += da
        b += db
        if np.max(np.abs(da)) < 1e-9 and np.max(np.abs(db)) < 1e-9:
            break
    return b


def ranks_unit(df: pd.DataFrame) -> np.ndarray:
    a = df.rank(axis=1).to_numpy(dtype=float)
    a = a - a.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(norms == 0, 1.0, norms)


def rows_unit(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0, 1.0, norms)


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = np.asarray(pvals, dtype=float)[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out.tolist()


def by_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1)))
    order = np.argsort(pvals)
    ranked = np.asarray(pvals, dtype=float)[order]
    q = ranked * m * c_m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out.tolist()


def fit_logistic_multi(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Unpenalized multivariable logistic regression; returns (beta, se, wald_p, loglik, linear_predictor)."""
    X_aug = np.column_stack([np.ones(len(y)), X])
    beta = np.zeros(X_aug.shape[1], dtype=float)
    H = np.eye(X_aug.shape[1], dtype=float)
    for _ in range(50):
        p = sigmoid(X_aug @ beta)
        w = np.clip(p * (1.0 - p), 1e-12, None)
        H = X_aug.T @ (w[:, None] * X_aug)
        if np.linalg.cond(H) > 1e12:
            H = H + np.eye(X_aug.shape[1]) * 1e-6
        step = np.linalg.solve(H, X_aug.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-11:
            break
    lp = X_aug @ beta
    p = np.clip(sigmoid(lp), 1e-15, 1.0 - 1e-15)
    ll = float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.clip(np.diag(cov), 1e-15, None))
    z = beta / se
    pvals = 2.0 * norm.sf(np.abs(z))
    return beta, se, pvals, ll, lp


def dunn_bh_test(groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Exact tie-corrected Dunn pairwise test with BH-FDR adjustment."""
    allv = np.concatenate(list(groups.values()))
    n = len(allv)
    ranks = rankdata(allv)
    idx_map, pos = {}, 0
    for k, v in groups.items():
        idx_map[k] = ranks[pos : pos + len(v)]
        pos += len(v)
    _, counts = np.unique(allv, return_counts=True)
    tie_sum = float(np.sum(counts ** 3 - counts))
    sigma2 = n * (n + 1) / 12.0 - tie_sum / (12.0 * (n - 1))
    keys = list(groups.keys())
    rows = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ka, kb = keys[i], keys[j]
            se = float(np.sqrt(sigma2 * (1.0 / len(groups[ka]) + 1.0 / len(groups[kb]))))
            z = float((idx_map[ka].mean() - idx_map[kb].mean()) / se) if se > 0 else np.nan
            p_raw = float(2.0 * norm.sf(abs(z))) if np.isfinite(z) else np.nan
            rows.append({"comparison": f"{ka} vs {kb}", "z": z, "p_raw": p_raw})
    df = pd.DataFrame(rows)
    df["p_BH"] = bh_fdr(df["p_raw"].tolist())
    return df


def cox_1d_efron(t: np.ndarray, e: np.ndarray, x: np.ndarray) -> tuple[float, float, float, float, float, float]:
    uniq_t = np.sort(np.unique(t[e == 1]))
    beta = 0.0
    hess = 1.0
    for _ in range(40):
        eb = np.exp(np.clip(beta * x, -30.0, 30.0))
        grad = 0.0
        hess = 0.0
        for ti in uniq_t:
            ev_mask = (t == ti) & (e == 1)
            d = int(np.sum(ev_mask))
            sum_x_d = float(np.sum(x[ev_mask]))
            risk = t >= ti
            S0 = float(np.sum(eb[risk]))
            S1 = float(np.sum((x * eb)[risk]))
            S2 = float(np.sum((x * x * eb)[risk]))
            D0 = float(np.sum(eb[ev_mask]))
            D1 = float(np.sum((x * eb)[ev_mask]))
            D2 = float(np.sum((x * x * eb)[ev_mask]))
            grad += sum_x_d
            for j in range(d):
                frac = j / d
                denom = max(S0 - frac * D0, 1e-12)
                num1 = S1 - frac * D1
                num2 = S2 - frac * D2
                mean_x = num1 / denom
                grad -= mean_x
                hess += num2 / denom - mean_x * mean_x
        step = grad / max(hess, 1e-12)
        beta += step
        if abs(step) < 1e-10:
            break
    se = 1.0 / np.sqrt(max(hess, 1e-12))
    z = beta / se
    p = float(2.0 * norm.sf(abs(z)))
    z95 = 1.959963984540054
    return (
        float(beta),
        float(se),
        float(np.exp(beta)),
        float(np.exp(beta - z95 * se)),
        float(np.exp(beta + z95 * se)),
        p,
    )


def logrank_2grp(t: np.ndarray, e: np.ndarray, g: np.ndarray) -> float:
    uniq_t = np.unique(t[e == 1])
    O1 = E1 = V = 0.0
    for ti in uniq_t:
        r0 = (t >= ti) & (g == 0)
        r1 = (t >= ti) & (g == 1)
        n0, n1 = float(np.sum(r0)), float(np.sum(r1))
        n = n0 + n1
        d1 = float(np.sum((t == ti) & (e == 1) & (g == 1)))
        d = float(np.sum((t == ti) & (e == 1)))
        O1 += d1
        E1 += d * (n1 / n)
        if n > 1.0:
            V += d * (n1 / n) * (n0 / n) * ((n - d) / (n - 1.0))
    stat = ((O1 - E1) ** 2) / max(V, 1e-12)
    return float(chi2.sf(stat, 1))


def harrell_c_index(t: np.ndarray, e: np.ndarray, risk_score: np.ndarray) -> float:
    num = 0.0
    den = 0.0
    for i in range(len(t)):
        if e[i] != 1:
            continue
        valid = (t > t[i]) | ((t == t[i]) & (e == 0))
        if not np.any(valid):
            continue
        den += float(np.sum(valid))
        num += float(np.sum(risk_score[i] > risk_score[valid])) + 0.5 * float(np.sum(risk_score[i] == risk_score[valid]))
    return num / den if den > 0 else float("nan")


def rev_km_median(t: np.ndarray, e: np.ndarray) -> float:
    c_ev = 1 - e
    uniq_t = np.sort(np.unique(t[c_ev == 1]))
    S = 1.0
    for ti in uniq_t:
        at_risk = float(np.sum(t >= ti))
        d = float(np.sum((t == ti) & (c_ev == 1)))
        S *= (1.0 - d / at_risk)
        if S <= 0.5:
            return float(ti)
    return float("nan")


def main() -> None:
    rng = np.random.default_rng(SEED)
    clinical = pd.read_csv(DATA / "clinical/clinical_master.tsv", sep="\t").set_index("sample_id")
    weights_ref_static = pd.read_csv(DATA / "natmed34_reconstructed_weights.csv").set_index("gene")
    patel = pd.read_csv(DATA / "patel_s1_linkage.csv").set_index("gsm")
    g189 = pd.read_csv(DATA / "gse189672_overlap_reconciliation.csv")
    require(patel.index.is_unique and len(patel) == 160, "patel_s1_linkage.csv must have 160 unique GSMs.")

    # Detect Zone-B link_only_upstream availability cleanly
    ed4f_path = DATA / "ed4f_reference.csv"
    fig1_path = DATA / "fig1_score_reference.csv"
    ed3_path = DATA / "ed3_identifiers.csv"
    choudhury_path = DATA / "labels/GSE183653_choudhury_labels.tsv"

    has_moesm4 = ed4f_path.exists() and fig1_path.exists()
    has_ed3 = ed3_path.exists()
    has_choudhury = choudhury_path.exists()
    if not has_moesm4:
        print("INFO [link_only_skipped]: Zone-B MOESM4 files absent; skipping NatMed34 reconstruction & ED4f overlap modules.")
    if not has_choudhury:
        print("INFO [link_only_skipped]: Zone-B Choudhury methylation labels absent; skipping cross-modal methylation module.")

    nat_genes = list(weights_ref_static.index)
    ref = pd.read_csv(ed4f_path) if has_moesm4 else None
    discovery = pd.read_csv(fig1_path) if has_moesm4 else None
    ed3_ids = set(pd.read_csv(ed3_path)["ED3_ID"].astype(str).str.strip()) if has_ed3 else set()
    ucsf_labels = pd.read_csv(choudhury_path, sep="\t").set_index("gsm") if has_choudhury else None

    # 0. Dynamically fit NatMed34 ridge & OLS weights from fig1_score_reference.csv (when Zone-B MOESM4 present)
    weights = weights_ref_static.copy()
    if has_moesm4:
        complete = discovery.dropna(subset=[*nat_genes, "RISK.SCORE"]).reset_index(drop=True)
        require(len(complete) == 1120, f"Expected 1120 complete Fig1c-e rows, got {len(complete)}")
        X_disc = complete[nat_genes].to_numpy(dtype=float)
        y_disc = complete["RISK.SCORE"].to_numpy(dtype=float)
        mu_disc = X_disc.mean(axis=0)
        sd_disc = X_disc.std(axis=0, ddof=0)
        Z_disc = (X_disc - mu_disc) / sd_disc
        w_disc = np.linalg.solve(
            Z_disc.T @ Z_disc + NATMED_LAMBDA * np.eye(Z_disc.shape[1]),
            Z_disc.T @ (y_disc - y_disc.mean()),
        )
        intercept_disc = float(y_disc.mean())
        weights = pd.DataFrame(
            {"mean": mu_disc, "sd": sd_disc, "weight_on_z": w_disc, "intercept": intercept_disc},
            index=nat_genes,
        )
        weights.index.name = "gene"
        weights.to_csv(OUT / "natmed34_reconstructed_weights_fitted.csv")
        require(
            float(np.max(np.abs(weights["weight_on_z"] - weights_ref_static["weight_on_z"]))) < 1e-5,
            "Dynamically fitted NatMed34 weights diverge from static reference!",
        )

        fid_rows = []
        for m_type, lam_val in [("ridge_lambda10", NATMED_LAMBDA), ("ols_lambda0", 0.0)]:
            w_m = np.linalg.solve(
                Z_disc.T @ Z_disc + lam_val * np.eye(Z_disc.shape[1]),
                Z_disc.T @ (y_disc - y_disc.mean()),
            )
            lin_m = intercept_disc + Z_disc @ w_m
            r2_m = 1.0 - float(((y_disc - lin_m) ** 2).sum() / ((y_disc - y_disc.mean()) ** 2).sum())
            rho_m = float(spearmanr(y_disc, lin_m).statistic)
            resid_sd_m = float(np.std(y_disc - lin_m, ddof=1))
            cv_rng = np.random.default_rng(42)
            perm = cv_rng.permutation(len(y_disc))
            preds_cv = np.zeros(len(y_disc))
            folds = np.array_split(perm, 5)
            for k_fold in range(5):
                te = folds[k_fold]
                tr_idx = np.concatenate([folds[j] for j in range(5) if j != k_fold])
                mu = X_disc[tr_idx].mean(axis=0)
                sd = np.where(X_disc[tr_idx].std(axis=0, ddof=0) > 0, X_disc[tr_idx].std(axis=0, ddof=0), 1.0)
                Z_tr = (X_disc[tr_idx] - mu) / sd
                Z_te = (X_disc[te] - mu) / sd
                y_tr_c = y_disc[tr_idx] - y_disc[tr_idx].mean()
                w_cv = np.linalg.solve(Z_tr.T @ Z_tr + lam_val * np.eye(Z_tr.shape[1]), Z_tr.T @ y_tr_c)
                preds_cv[te] = y_disc[tr_idx].mean() + Z_te @ w_cv
            r2_cv_m = 1.0 - float(((y_disc - preds_cv) ** 2).sum() / ((y_disc - y_disc.mean()) ** 2).sum())
            fid_rows.append({
                "model_type": m_type,
                "n_complete": len(complete),
                "ridge_lambda": lam_val,
                "in_sample_r_squared": r2_m,
                "in_sample_spearman_rho": rho_m,
                "in_sample_residual_sd": resid_sd_m,
                "cv5_r_squared": r2_cv_m,
            })
        pd.DataFrame(fid_rows).to_csv(OUT / "score_fidelity.csv", index=False)

    keep = set(nat_genes).union(g for pair in GROUPS.values() for genes in pair for g in genes).union(OLAR18_ALL)
    ed_genes_all = set(ref.columns.drop("Cohort")) if has_moesm4 else set()

    frames = []
    overlap_rows = []
    overlap_summary = []
    zcos_sens_rows = []
    cohort_gene_counts: dict[tuple[str, str], tuple[int, int]] = {}
    expr_subset_cache: dict[str, pd.DataFrame] = {}

    # 1. Load & score GSE16581, GSE136661, GSE183653 with 1-to-1 HGNC alias harmonization
    for cohort in ["GSE16581", "GSE136661", "GSE183653"]:
        path = next((DATA / "expr").glob(cohort + "_*.tsv.gz"))
        expr = load_expr_subset(path, keep)
        expr_subset_cache[cohort] = expr
        x = pd.DataFrame(index=expr.index)
        x["cohort"] = cohort
        x["grade"] = clinical.loc[x.index, "WHO_grade"].astype(int)
        x["y"] = (x["grade"] >= 2).astype(int)
        x["set"] = patel["cohort"].reindex(x.index) if cohort == "GSE136661" else "All"

        z = (expr - expr.mean()) / expr.std(ddof=0)
        for name, (up, down) in GROUPS.items():
            up_in = z.columns.intersection(up)
            dn_in = z.columns.intersection(down)
            cohort_gene_counts[(cohort, name)] = (len(up_in), len(dn_in))
            x[name] = z[up_in].mean(axis=1) - z[dn_in].mean(axis=1)

        if cohort in ("GSE136661", "GSE183653"):
            require(cohort_gene_counts[(cohort, "Morshed11_P")] == (6, 5), f"{cohort} Morshed11_P not 6+5!")

        if has_moesm4:
            available = expr.columns.intersection(weights.index)
            if cohort in ("GSE136661", "GSE183653"):
                require(len(available) == 34, f"{cohort} NatMed34 not 34/34!")
            w = weights.loc[available]
            site_map = {"GSE136661": "Baylor", "GSE183653": "UCSF"}
            for label, excluded in [("NatMed34", ""), ("NatMed34_site_sensitivity", site_map.get(cohort, ""))]:
                donor = ref.loc[ref["Cohort"] != excluded]
                mapped = pd.DataFrame(index=expr.index)
                for gene in available:
                    values = donor[gene] if gene in donor else discovery[gene]
                    quantiles = (expr[gene].rank() - 0.5) / len(expr)
                    mapped[gene] = np.quantile(values.dropna(), quantiles)
                z_mapped = (mapped - w["mean"]) / w["sd"]
                scale = weights["weight_on_z"].abs().sum() / w["weight_on_z"].abs().sum()
                x[label] = weights["intercept"].iloc[0] + scale * (z_mapped @ w["weight_on_z"])

            # ED4f 33-gene dual-mode overlap screen + threshold/background diagnostics
            if cohort in site_map:
                own_site = site_map[cohort]
                genes = sorted(expr.columns.intersection(ref.columns.drop("Cohort")))
                require(len(genes) == 33, f"{cohort} ED4f genes expected 33, got {len(genes)}")
                missing_ed = sorted(ed_genes_all - set(genes))
                panel_all = ref.loc[:, genes].dropna()
                r_expr = ranks_unit(expr[genes])
                r_all = ranks_unit(panel_all)
                sim_all = r_expr @ r_all.T
                best_idx = sim_all.argmax(axis=1)
                best_r = sim_all.max(axis=1)
                best_site = ref["Cohort"].iloc[panel_all.index[best_idx]].values

                panel_same = ref.loc[ref["Cohort"] == own_site, genes].dropna()
                panel_cross = ref.loc[ref["Cohort"] != own_site, genes].dropna()
                best_r_same = (r_expr @ ranks_unit(panel_same).T).max(axis=1)
                best_r_cross = (r_expr @ ranks_unit(panel_cross).T).max(axis=1)

                # Gene-centered cosine similarity (within cohort vs global ED4f reference)
                z_expr_g = ((expr[genes] - expr[genes].mean()) / expr[genes].std(ddof=0)).to_numpy(dtype=float)
                z_ref_g = ((panel_all - panel_all.mean()) / panel_all.std(ddof=0)).to_numpy(dtype=float)
                zsim_all = rows_unit(z_expr_g) @ rows_unit(z_ref_g).T
                z_order = np.argsort(-zsim_all, axis=1)
                z_best_idx = z_order[:, 0]
                z_second_idx = z_order[:, 1]
                z_best_r = zsim_all[np.arange(len(zsim_all)), z_best_idx]
                z_second_r = zsim_all[np.arange(len(zsim_all)), z_second_idx]
                z_margin = z_best_r - z_second_r
                z_best_site = ref["Cohort"].iloc[panel_all.index[z_best_idx]].values

                # Non-best-match background distribution test (same-site 2nd best vs cross-site 1st best)
                sites_all = ref["Cohort"].iloc[panel_all.index].to_numpy()
                same_mask = sites_all == own_site
                zsim_same = np.sort(zsim_all[:, same_mask], axis=1)
                zsim_cross = np.sort(zsim_all[:, ~same_mask], axis=1)
                same_2nd_med = float(np.median(zsim_same[:, -2]))
                cross_1st_med = float(np.median(zsim_cross[:, -1]))
                cross_1st_max = float(np.max(zsim_cross[:, -1]))

                matched = pd.DataFrame({
                    "gsm": x.index,
                    "cohort": cohort,
                    "own_site": own_site,
                    "shared_genes": len(genes),
                    "missing_ed4f_gene": ",".join(missing_ed) if missing_ed else "none",
                    "ED4f_excel_row": panel_all.index[best_idx] + 2,
                    "reference_site": best_site,
                    "best_r": best_r,
                    "best_r_same_site_only": best_r_same,
                    "best_r_cross_site_only": best_r_cross,
                    "zcos_ED4f_excel_row": panel_all.index[z_best_idx] + 2,
                    "zcos_site": z_best_site,
                    "zcos_best_r": z_best_r,
                    "zcos_second_r": z_second_r,
                    "zcos_margin": z_margin,
                })
                overlap_rows.append(matched)

                gt95 = matched[matched["best_r"] > 0.95]
                z_gt85 = matched[matched["zcos_best_r"] > 0.85]
                overlap_summary.append({
                    "cohort": cohort,
                    "own_site": own_site,
                    "n_specimens": len(matched),
                    "shared_genes": len(genes),
                    "missing_ed4f_gene": ",".join(missing_ed) if missing_ed else "none",
                    "n_ed4f_own_site": len(panel_same),
                    "n_ed4f_other_sites": len(panel_cross),
                    "median_r_all": float(np.median(best_r)),
                    "iqr_lo_all": float(np.quantile(best_r, 0.25)),
                    "iqr_hi_all": float(np.quantile(best_r, 0.75)),
                    "n_gt95_all": int((best_r > 0.95).sum()),
                    "n_gt95_matched_own_site": int((gt95["reference_site"] == own_site).sum()),
                    "n_gt95_matched_other_site": int((gt95["reference_site"] != own_site).sum()),
                    "median_r_same_site_only": float(np.median(best_r_same)),
                    "n_gt95_same_site_only": int((best_r_same > 0.95).sum()),
                    "median_r_cross_site_only": float(np.median(best_r_cross)),
                    "n_gt95_cross_site_only": int((best_r_cross > 0.95).sum()),
                    "median_zcos_all": float(np.median(z_best_r)),
                    "n_zcos_gt85_all": int((z_best_r > 0.85).sum()),
                    "n_zcos_gt85_same_site": int((z_gt85["zcos_site"] == own_site).sum()),
                    "n_zcos_gt85_cross_site": int((z_gt85["zcos_site"] != own_site).sum()),
                    "n_zcos_gt85_unique_ref_rows": int(z_gt85["zcos_ED4f_excel_row"].nunique()),
                    "median_zcos_margin_gt85": float(np.median(z_gt85["zcos_margin"])) if len(z_gt85) else np.nan,
                    "min_zcos_margin_gt85": float(np.min(z_gt85["zcos_margin"])) if len(z_gt85) else np.nan,
                    "bg_same_site_2nd_median_zcos": same_2nd_med,
                    "bg_cross_site_1st_median_zcos": cross_1st_med,
                    "bg_cross_site_1st_max_zcos": cross_1st_max,
                })

                # Threshold sensitivity (0.80 / 0.85 / 0.90) on full cohort z-scoring
                for thr in (0.80, 0.85, 0.90):
                    sub_t = matched[matched["zcos_best_r"] > thr]
                    n_all_t = len(sub_t)
                    n_uniq_t = int(sub_t["zcos_ED4f_excel_row"].nunique())
                    zcos_sens_rows.append({
                        "cohort": cohort,
                        "zscore_pool": "all_cohort_specimens",
                        "threshold": thr,
                        "n_specimens": len(matched),
                        "n_hits": n_all_t,
                        "n_same_site": int((sub_t["zcos_site"] == own_site).sum()),
                        "n_cross_site": int((sub_t["zcos_site"] != own_site).sum()),
                        "n_unique_ref_rows": n_uniq_t,
                        "n_collisions": n_all_t - n_uniq_t,
                        "median_margin": float(np.median(sub_t["zcos_margin"])) if n_all_t else np.nan,
                        "min_margin": float(np.min(sub_t["zcos_margin"])) if n_all_t else np.nan,
                        "bg_same_site_2nd_median": same_2nd_med,
                        "bg_cross_site_1st_median": cross_1st_med,
                    })

                # Additional primary-only (n=145) z-scoring sensitivity for Baylor
                if cohort == "GSE136661":
                    prim_gsms_13 = [g for g in x.index if patel.loc[g, "cohort"] != "Recurrence"]
                    ep13 = expr.loc[prim_gsms_13, genes]
                    zp13 = ((ep13 - ep13.mean()) / ep13.std(ddof=0)).to_numpy(dtype=float)
                    zsim_p13 = rows_unit(zp13) @ rows_unit(z_ref_g).T
                    zo_p = np.argsort(-zsim_p13, axis=1)
                    zbr_p = zsim_p13[np.arange(len(zsim_p13)), zo_p[:, 0]]
                    zmg_p = zbr_p - zsim_p13[np.arange(len(zsim_p13)), zo_p[:, 1]]
                    zrow_p = panel_all.index[zo_p[:, 0]] + 2
                    zst_p = ref["Cohort"].iloc[panel_all.index[zo_p[:, 0]]].values
                    own_p_cols = (ref["Cohort"].iloc[panel_all.index].values == own_site)
                    same_2nd_p13 = float(np.median(np.sort(zsim_p13[:, own_p_cols], axis=1)[:, -2]))
                    cross_1st_p13 = float(np.median(np.max(zsim_p13[:, ~own_p_cols], axis=1)))
                    for thr in (0.80, 0.85, 0.90):
                        m_t = zbr_p > thr
                        n_all_t = int(m_t.sum())
                        n_uniq_t = int(len(set(zrow_p[m_t])))
                        zcos_sens_rows.append({
                            "cohort": "GSE136661_primary_only",
                            "zscore_pool": "primary_145_only",
                            "threshold": thr,
                            "n_specimens": len(prim_gsms_13),
                            "n_hits": n_all_t,
                            "n_same_site": int((m_t & (zst_p == own_site)).sum()),
                            "n_cross_site": int((m_t & (zst_p != own_site)).sum()),
                            "n_unique_ref_rows": n_uniq_t,
                            "n_collisions": n_all_t - n_uniq_t,
                            "median_margin": float(np.median(zmg_p[m_t])) if n_all_t else np.nan,
                            "min_margin": float(np.min(zmg_p[m_t])) if n_all_t else np.nan,
                            "bg_same_site_2nd_median": same_2nd_p13,
                            "bg_cross_site_1st_median": cross_1st_p13,
                        })

        frames.append(x)

    scores = pd.concat(frames)
    scores.index.name = "gsm"
    overlap_df = pd.concat(overlap_rows, ignore_index=True) if overlap_rows else pd.DataFrame()
    if has_moesm4:
        overlap_df.to_csv(OUT / "reference_similarity.csv", index=False)
        pd.DataFrame(overlap_summary).to_csv(OUT / "reference_similarity_summary.csv", index=False)
        pd.DataFrame(zcos_sens_rows).to_csv(OUT / "zcos_sensitivity_and_background.csv", index=False)

    # 2. Clean Layer-2 L2 refits (strict fold-internal cohort z-scoring + per-panel CV grid + Olar8_undisc + Morshed9_L1)
    expr43_sub = load_expr_subset(next((DATA / "expr").glob("GSE43290_*.tsv.gz")), keep)
    g43_grade = clinical.loc[expr43_sub.index, "WHO_grade"]
    expr43_tum_sub = expr43_sub.loc[g43_grade.notna()].copy()
    expr_sub_4 = {
        "GSE16581": expr_subset_cache["GSE16581"],
        "GSE43290": expr43_tum_sub,
        "GSE136661": expr_subset_cache["GSE136661"],
        "GSE183653": expr_subset_cache["GSE183653"],
    }
    y_sub_4 = {co: (clinical.loc[df.index, "WHO_grade"].astype(int) >= 2).astype(int).to_numpy() for co, df in expr_sub_4.items()}
    dev_cohorts_arr = np.array(["GSE16581"] * len(y_sub_4["GSE16581"]) + ["GSE43290"] * len(y_sub_4["GSE43290"]))
    y_dev = np.concatenate([y_sub_4["GSE16581"], y_sub_4["GSE43290"]])
    require(len(y_dev) == 115, f"Expected 115 dev tumours (68 + 47), got {len(y_dev)}")

    # Build repeated 5x5 stratified CV splits on n=115 dev set
    pos_d = np.where(y_dev == 1)[0]
    neg_d = np.where(y_dev == 0)[0]
    cv_splits = []
    cv_split_rng = np.random.default_rng(SEED)
    for _ in range(5):
        pf = np.array_split(cv_split_rng.permutation(pos_d), 5)
        nf = np.array_split(cv_split_rng.permutation(neg_d), 5)
        for k_f in range(5):
            te_i = np.concatenate([pf[k_f], nf[k_f]])
            tr_i = np.setdiff1d(np.arange(len(y_dev)), te_i)
            cv_splits.append((tr_i, te_i))

    morshed_dev_common = [
        g for g in (GROUPS["Morshed11_P"][0] + GROUPS["Morshed11_P"][1])
        if g in expr_sub_4["GSE16581"].columns and g in expr_sub_4["GSE43290"].columns
    ]
    require(len(morshed_dev_common) == 9, f"Expected 9 shared dev Morshed genes, got {len(morshed_dev_common)}")

    def _fit_eval_l2_strict_cv(genes_list: list[str], c_val: float) -> tuple[float, float, dict[str, np.ndarray]]:
        """Strict fold-internal per-cohort z-scoring during 5x5 CV + full dev refit."""
        raw_16 = expr_sub_4["GSE16581"][genes_list].to_numpy(dtype=float)
        raw_43 = expr_sub_4["GSE43290"][genes_list].to_numpy(dtype=float)
        raw_dev = np.vstack([raw_16, raw_43])
        is16 = dev_cohorts_arr == "GSE16581"

        fold_aucs = []
        for tr_i, te_i in cv_splits:
            X_tr_f = np.empty((len(tr_i), len(genes_list)), dtype=float)
            X_te_f = np.empty((len(te_i), len(genes_list)), dtype=float)
            for co_flag in (True, False):
                tr_m = is16[tr_i] == co_flag
                te_m = is16[te_i] == co_flag
                sub_tr = raw_dev[tr_i[tr_m]]
                mu_c = sub_tr.mean(axis=0)
                sd_c = np.where(sub_tr.std(axis=0, ddof=0) > 0, sub_tr.std(axis=0, ddof=0), 1.0)
                X_tr_f[tr_m] = (sub_tr - mu_c) / sd_c
                if np.any(te_m):
                    X_te_f[te_m] = (raw_dev[te_i[te_m]] - mu_c) / sd_c
            # Standardize pooled training fold
            mf = X_tr_f.mean(axis=0)
            sf = np.where(X_tr_f.std(axis=0, ddof=0) > 0, X_tr_f.std(axis=0, ddof=0), 1.0)
            bf = fit_l2_logistic((X_tr_f - mf) / sf, y_dev[tr_i], c_val)
            sf_sc = bf[0] + ((X_te_f - mf) / sf) @ bf[1:]
            fold_aucs.append(concordance(sf_sc[y_dev[te_i] == 1], sf_sc[y_dev[te_i] == 0]))

        # Full dev fit (outcome-blind within-cohort z-scoring per series)
        z_by_co = {}
        for co, df_c in expr_sub_4.items():
            arr_c = df_c[genes_list].to_numpy(dtype=float)
            sd_c = np.where(arr_c.std(axis=0, ddof=0) > 0, arr_c.std(axis=0, ddof=0), 1.0)
            z_by_co[co] = (arr_c - arr_c.mean(axis=0)) / sd_c
        X_dev_full = np.vstack([z_by_co["GSE16581"], z_by_co["GSE43290"]])
        mu_d = X_dev_full.mean(axis=0)
        sd_d = np.where(X_dev_full.std(axis=0, ddof=0) > 0, X_dev_full.std(axis=0, ddof=0), 1.0)
        b_full = fit_l2_logistic((X_dev_full - mu_d) / sd_d, y_dev, c_val)
        ext_scores = {
            co: b_full[0] + ((z_by_co[co] - mu_d) / sd_d) @ b_full[1:]
            for co in ("GSE136661", "GSE183653")
        }
        return float(np.mean(fold_aucs)), float(np.std(fold_aucs, ddof=1)), ext_scores

    prim13_mask_160 = (patel.loc[expr_sub_4["GSE136661"].index, "cohort"] != "Recurrence").to_numpy()
    y13_all = y_sub_4["GSE136661"]
    y18_all = y_sub_4["GSE183653"]

    panel_l2_defs = [
        ("Olar18_L2", OLAR18_ALL),
        ("Olar10_L2", OLAR10_PUB),
        ("Olar8_undisc_L2", OLAR8_UNDISC),
        ("Morshed9_L2", morshed_dev_common),
    ]
    c_grid_rows = []
    olar18_cv_rows = []
    panel_best_C: dict[str, float] = {}
    panel_scores_c03: dict[str, dict[str, np.ndarray]] = {}
    panel_scores_opt: dict[str, dict[str, np.ndarray]] = {}

    for p_name, g_list in panel_l2_defs:
        best_auc_p = -1.0
        best_c_p = 0.3
        best_sc_p = None
        for c_val in C_GRID:
            m_cv, s_cv, ext_sc = _fit_eval_l2_strict_cv(g_list, c_val)
            a13 = concordance(ext_sc["GSE136661"][y13_all == 1], ext_sc["GSE136661"][y13_all == 0])
            a13p = concordance(ext_sc["GSE136661"][prim13_mask_160 & (y13_all == 1)], ext_sc["GSE136661"][prim13_mask_160 & (y13_all == 0)])
            a18 = concordance(ext_sc["GSE183653"][y18_all == 1], ext_sc["GSE183653"][y18_all == 0])
            c_grid_rows.append({
                "model": p_name, "n_genes": len(g_list), "C": c_val,
                "mean_cv5x5_auc": m_cv, "sd_cv5x5_auc": s_cv,
                "baylor_all_auc": a13, "baylor_primary_auc": a13p, "ucsf_all_auc": a18,
            })
            if p_name == "Olar18_L2":
                olar18_cv_rows.append({
                    "C": c_val, "n_dev": len(y_dev), "n_repeats": 5, "n_folds": 5,
                    "mean_cv_auc": m_cv, "sd_cv_auc": s_cv,
                })
            if c_val == 0.3:
                panel_scores_c03[p_name] = ext_sc
            if m_cv > best_auc_p:
                best_auc_p = m_cv
                best_c_p = c_val
                best_sc_p = ext_sc
        panel_best_C[p_name] = best_c_p
        panel_scores_opt[p_name] = best_sc_p

    c_grid_df = pd.DataFrame(c_grid_rows)
    c_grid_df["is_panel_cv_optimal"] = [r["C"] == panel_best_C[r["model"]] for _, r in c_grid_df.iterrows()]
    c_grid_df.to_csv(OUT / "layer2_c_grid_sensitivity.csv", index=False)

    cv_df = pd.DataFrame(olar18_cv_rows)
    best_C = panel_best_C["Olar18_L2"]
    cv_df["selected"] = cv_df["C"] == best_C
    cv_df.to_csv(OUT / "olar18_l2_cv.csv", index=False)
    require(best_C == 0.3, f"Expected Olar18_L2 optimal CV C=0.3 under strict fold-internal z-scoring, got {best_C}")

    # Store Layer-2 scores at fixed C=0.3 AND per-panel CV-optimal C, plus Morshed9_L1 direction-only comparator
    for p_name in ("Olar18_L2", "Olar10_L2", "Olar8_undisc_L2", "Morshed9_L2"):
        s_ser = pd.concat([
            pd.Series(panel_scores_c03[p_name]["GSE136661"], index=expr_sub_4["GSE136661"].index),
            pd.Series(panel_scores_c03[p_name]["GSE183653"], index=expr_sub_4["GSE183653"].index),
        ])
        scores[p_name] = s_ser.reindex(scores.index)
        s_opt = pd.concat([
            pd.Series(panel_scores_opt[p_name]["GSE136661"], index=expr_sub_4["GSE136661"].index),
            pd.Series(panel_scores_opt[p_name]["GSE183653"], index=expr_sub_4["GSE183653"].index),
        ])
        scores[p_name + "_optC"] = s_opt.reindex(scores.index)

    # Morshed9_L1 direction-only score (restricted to the exact 9 dev-shared genes)
    mor9_up = [g for g in GROUPS["Morshed11_P"][0] if g in morshed_dev_common]
    mor9_dn = [g for g in GROUPS["Morshed11_P"][1] if g in morshed_dev_common]
    mor9_l1_parts = []
    for co in ("GSE16581", "GSE136661", "GSE183653"):
        ec = expr_subset_cache[co]
        zc = (ec - ec.mean()) / ec.std(ddof=0)
        mor9_l1_parts.append(zc[mor9_up].mean(axis=1) - zc[mor9_dn].mean(axis=1))
    scores["Morshed9_L1"] = pd.concat(mor9_l1_parts).reindex(scores.index)

    # Export training-side checks explicitly so verify_r.R reads real Python outputs (no tautology!)
    train = scores[scores["cohort"] == "GSE16581"]
    z43_t = (expr43_tum_sub - expr43_tum_sub.mean()) / expr43_tum_sub.std(ddof=0)
    s43_olar = (z43_t[z43_t.columns.intersection(GROUPS["Olar18"][0])].mean(axis=1) -
                z43_t[z43_t.columns.intersection(GROUPS["Olar18"][1])].mean(axis=1)).to_numpy()
    y43_t = y_sub_4["GSE43290"]
    train_checks_rows = [
        {"cohort": "GSE16581", "model": "Olar18", "n": len(train), "events": int(train["y"].sum()),
         "auc": concordance(train.loc[train["y"] == 1, "Olar18"].to_numpy(), train.loc[train["y"] == 0, "Olar18"].to_numpy())},
        {"cohort": "GSE16581", "model": "Morshed11_P", "n": len(train), "events": int(train["y"].sum()),
         "auc": concordance(train.loc[train["y"] == 1, "Morshed11_P"].to_numpy(), train.loc[train["y"] == 0, "Morshed11_P"].to_numpy())},
        {"cohort": "GSE43290", "model": "Olar18", "n": len(y43_t), "events": int(y43_t.sum()),
         "auc": concordance(s43_olar[y43_t == 1], s43_olar[y43_t == 0])},
    ]
    for co_m9, sub_m9, fr_m9 in [
        ("GSE136661", "all", scores[scores["cohort"] == "GSE136661"]),
        ("GSE136661", "primary", scores[(scores["cohort"] == "GSE136661") & (scores["set"] != "Recurrence")]),
        ("GSE183653", "all", scores[scores["cohort"] == "GSE183653"]),
    ]:
        ym9 = fr_m9["y"].to_numpy()
        sm9 = fr_m9["Morshed9_L1"].to_numpy()
        train_checks_rows.append({
            "cohort": f"{co_m9}_{sub_m9}", "model": "Morshed9_L1",
            "n": len(ym9), "events": int(ym9.sum()),
            "auc": concordance(sm9[ym9 == 1], sm9[ym9 == 0]),
        })
    pd.DataFrame(train_checks_rows).to_csv(OUT / "training_side_checks.csv", index=False)

    # 3. Fit grade calibration models strictly on GSE16581
    cal_models = ["Olar18", "Morshed11_P", "Morshed11_C"] + (["NatMed34"] if has_moesm4 else [])
    cal_betas = {}
    for model in cal_models:
        beta = fit_logistic_1d(train[model].to_numpy(), train["y"].to_numpy())
        cal_betas[model] = beta
        scores["p_" + model] = sigmoid(beta[0] + scores[model] * beta[1])
    scores.to_csv(OUT / "specimen_scores.csv")

    # 4. Ordinary specimen-level bootstrap (B=2,000) + exact DeLong + correlation-preserving Westfall-Young maxT
    summary, contrasts, reference_checks, l2_rows = [], [], [], []
    eval_W: dict[tuple[str, str], np.ndarray] = {}
    eval_sets = [
        ("GSE136661", "all", scores[scores["cohort"] == "GSE136661"]),
        ("GSE136661", "primary", scores[(scores["cohort"] == "GSE136661") & (scores["set"] != "Recurrence")]),
        ("GSE183653", "all", scores[scores["cohort"] == "GSE183653"]),
    ]
    for cohort, group, frame in eval_sets:
        y = frame["y"].to_numpy()
        W = np.vstack([np.ones(len(y), int), rng.multinomial(len(y), np.full(len(y), 1.0 / len(y)), B)])
        npos = W @ y
        require(bool(np.all((npos > 0) & (npos < len(y)))), f"Degenerate bootstrap draw in {cohort}/{group}")
        eval_W[(cohort, group)] = W

    # Build correlation-preserving paired weights for Baylor primary sliced directly from Baylor all W
    baylor_all_frame = scores[scores["cohort"] == "GSE136661"]
    prim_slice_mask = (baylor_all_frame["set"] != "Recurrence").to_numpy()
    W_baylor_prim_paired = eval_W[("GSE136661", "all")][:, prim_slice_mask]
    require(
        bool(np.all((W_baylor_prim_paired @ baylor_all_frame.loc[prim_slice_mask, "y"].to_numpy()) > 0)),
        "Degenerate paired Baylor primary slice in correlation-preserving maxT!",
    )

    contrast_boot_t_corr15 = []
    contrast_obs_t_corr15 = []
    contrast_is_primary10 = []

    for cohort, group, frame in eval_sets:
        y = frame["y"].to_numpy()
        W = eval_W[(cohort, group)]
        npos = W @ y
        aucs = {}
        for model in cal_models:
            s = frame[model].to_numpy()
            a = weighted_auc_batch(W, y, s)
            aucs[model] = a
            p = frame["p_" + model].to_numpy()
            lp = np.log(p / (1.0 - p))
            oe = npos / (W @ p)
            citl = fit_citl_batch(W, y, lp)
            slope = fit_slope_batch(W, y, lp)
            brier = (W @ ((y - p) ** 2)) / len(y)

            row = dict(
                cohort=cohort, subset=group, model=model,
                n=len(y), high_grade=int(y.sum()),
                obs_prev=float(y.mean()), mean_pred=float(p.mean()),
            )
            for key, vals in [("auc", a), ("oe", oe), ("citl", citl), ("slope", slope), ("brier", brier)]:
                row[key] = float(vals[0])
                row[key + "_lo"], row[key + "_hi"] = [float(v) for v in np.quantile(vals[1:], [0.025, 0.975])]
            summary.append(row)

        a_l2 = weighted_auc_batch(W, y, frame["Olar18_L2"].to_numpy())
        aucs["Olar18_L2"] = a_l2
        l2_rows.append({
            "cohort": cohort, "subset": group, "n": len(y), "high_grade": int(y.sum()),
            "olar18_refit_auc": float(a_l2[0]),
            "lo": float(np.quantile(a_l2[1:], 0.025)),
            "hi": float(np.quantile(a_l2[1:], 0.975)),
        })

        # Paired weights for correlation-preserving maxT
        W_corr = W_baylor_prim_paired if (cohort == "GSE136661" and group == "primary") else W
        pair_specs = [("Morshed11_P - Olar18", "Morshed11_P", "Olar18")]
        if has_moesm4:
            pair_specs += [
                ("NatMed34 - Olar18", "NatMed34", "Olar18"),
                ("Morshed11_P - NatMed34", "Morshed11_P", "NatMed34"),
            ]
        pair_specs += [
            ("Olar18_L2 - Olar18", "Olar18_L2", "Olar18"),
            ("Olar18_L2 - Morshed11_P", "Olar18_L2", "Morshed11_P"),
        ]
        for label, m1, m2 in pair_specs:
            d = aucs[m1] - aucs[m2]
            obs_d, boot_d = float(d[0]), d[1:]
            # Exact analytical two-sided DeLong test (zero resampling floor!)
            _, se_dl, z_dl, p_dl, _ = delong_paired_test(y, frame[m1].to_numpy(), frame[m2].to_numpy())
            # Centered studentized bootstrap p (consistent with maxT pivot!)
            se_d = max(float(np.std(boot_d, ddof=1)), 1e-12)
            t_obs_own = abs(obs_d) / se_d
            t_boot_own = np.abs(boot_d - obs_d) / se_d
            p_stud = float((1 + np.sum(t_boot_own >= t_obs_own)) / (B + 1))

            # Correlation-preserving resamples for joint maxT across all 15 contrasts
            d_corr = weighted_auc_batch(W_corr, y, frame[m1].to_numpy()) - weighted_auc_batch(W_corr, y, frame[m2].to_numpy())
            se_corr = max(float(np.std(d_corr[1:], ddof=1)), 1e-12)
            contrast_obs_t_corr15.append(abs(float(d_corr[0])) / se_corr)
            contrast_boot_t_corr15.append(np.abs(d_corr[1:] - float(d_corr[0])) / se_corr)
            contrast_is_primary10.append(not (cohort == "GSE136661" and group == "all"))

            contrasts.append({
                "cohort": cohort, "subset": group, "n": len(y), "comparison": label,
                "delta_auc": obs_d,
                "lo": float(np.quantile(boot_d, 0.025)),
                "hi": float(np.quantile(boot_d, 0.975)),
                "delong_se": se_dl,
                "delong_z": z_dl,
                "p_delong": p_dl,
                "p_studentized_boot": p_stud,
            })

        if has_moesm4:
            for col in ["NatMed34", "NatMed34_site_sensitivity"]:
                pos = frame.loc[y == 1, col].to_numpy()
                neg = frame.loc[y == 0, col].to_numpy()
                reference_checks.append([cohort, group, col, concordance(pos, neg)])

    contrasts_df = pd.DataFrame(contrasts)
    # Apply BH-FDR and BY-FDR on exact DeLong p values (no 0.001 floor distortion!)
    contrasts_df["p_bh_fdr"] = bh_fdr(contrasts_df["p_delong"].tolist())
    contrasts_df["p_by_fdr"] = by_fdr(contrasts_df["p_delong"].tolist())
    # Correlation-preserving 15-contrast maxT + strictly non-overlapping 10-contrast primary family maxT
    max_t_15 = np.max(np.vstack(contrast_boot_t_corr15), axis=0)
    contrasts_df["p_maxT_corr15"] = [float((1 + np.sum(max_t_15 >= t_obs)) / (B + 1)) for t_obs in contrast_obs_t_corr15]
    prim10_idx = [i for i, fl in enumerate(contrast_is_primary10) if fl]
    max_t_10 = np.max(np.vstack([contrast_boot_t_corr15[i] for i in prim10_idx]), axis=0)
    p_maxt10 = [np.nan] * len(contrasts_df)
    for i in prim10_idx:
        p_maxt10[i] = float((1 + np.sum(max_t_10 >= contrast_obs_t_corr15[i])) / (B + 1))
    contrasts_df["p_maxT_primary10"] = p_maxt10

    pd.DataFrame(summary).to_csv(OUT / "grade_metrics.csv", index=False)
    contrasts_df.to_csv(OUT / "paired_grade_auc.csv", index=False)
    pd.DataFrame(l2_rows).to_csv(OUT / "rederived_grade_model.csv", index=False)
    if has_moesm4:
        pd.DataFrame(reference_checks, columns=["cohort", "subset", "variant", "auc"]).to_csv(
            OUT / "reference_sensitivity.csv", index=False
        )

    # 4a-extra. Joint calibrator + evaluation bootstrap sensitivity (simultaneously resampling GSE16581 n=68 + eval set)
    joint_rng = np.random.default_rng(SEED + 301)
    y_tr_16 = train["y"].to_numpy(dtype=int)
    W_tr_16 = joint_rng.multinomial(len(y_tr_16), np.full(len(y_tr_16), 1.0 / len(y_tr_16)), B)
    joint_rows = []
    for cohort, group, frame in eval_sets:
        y_ev = frame["y"].to_numpy(dtype=int)
        W_ev = eval_W[(cohort, group)][1:]  # B x n_ev
        for model in cal_models:
            s_tr = train[model].to_numpy(dtype=float)
            s_ev = frame[model].to_numpy(dtype=float)
            oe_j, citl_j, sl_j, br_j = [], [], [], []
            for bi in range(B):
                wt = W_tr_16[bi]
                if (wt @ y_tr_16) == 0 or (wt @ y_tr_16) == len(y_tr_16):
                    continue
                # Weighted 1D logistic fit on resampled GSE16581
                idx_tr = np.repeat(np.arange(len(y_tr_16)), wt)
                b_tr = fit_logistic_1d(s_tr[idx_tr], y_tr_16[idx_tr])
                lp_ev = b_tr[0] + b_tr[1] * s_ev
                idx_ev = np.repeat(np.arange(len(y_ev)), W_ev[bi])
                yb = y_ev[idx_ev]
                lpb = lp_ev[idx_ev]
                pb = sigmoid(lpb)
                oe_j.append(float(yb.sum() / max(float(pb.sum()), 1e-12)))
                av = 0.0
                for _ in range(15):
                    qv = sigmoid(lpb + av)
                    st = (yb.sum() - qv.sum()) / max(float((qv * (1.0 - qv)).sum()), 1e-12)
                    av += st
                    if abs(st) < 1e-8:
                        break
                citl_j.append(av)
                br_j.append(float(np.mean((yb - pb) ** 2)))
                sl_val = float(fit_logistic_1d(lpb, yb)[1])
                if np.isfinite(sl_val) and abs(sl_val) < 25.0:
                    sl_j.append(sl_val)
            # Conditional point estimates from summary
            srow = [r for r in summary if r["cohort"] == cohort and r["subset"] == group and r["model"] == model][0]
            joint_rows.append({
                "cohort": cohort, "subset": group, "model": model,
                "n_joint_resamples": len(oe_j), "n_valid_joint_slopes": len(sl_j),
                "oe": srow["oe"], "oe_joint_lo": float(np.quantile(oe_j, 0.025)), "oe_joint_hi": float(np.quantile(oe_j, 0.975)),
                "citl": srow["citl"], "citl_joint_lo": float(np.quantile(citl_j, 0.025)), "citl_joint_hi": float(np.quantile(citl_j, 0.975)),
                "slope": srow["slope"],
                "slope_cond_lo": srow["slope_lo"], "slope_cond_hi": srow["slope_hi"],
                "slope_joint_lo": float(np.quantile(sl_j, 0.025)), "slope_joint_hi": float(np.quantile(sl_j, 0.975)),
                "brier": srow["brier"], "brier_joint_lo": float(np.quantile(br_j, 0.025)), "brier_joint_hi": float(np.quantile(br_j, 0.975)),
            })
    pd.DataFrame(joint_rows).to_csv(OUT / "joint_calibrator_bootstrap.csv", index=False)

    # 4b & 4c. Overlap sensitivity tables (when Zone-B MOESM4 present; consistent bootstrap rules!)
    b13_prim = scores[(scores["cohort"] == "GSE136661") & (scores["set"] != "Recurrence")].copy()
    b13_match = pd.Series(False, index=b13_prim.index)
    u18 = scores[scores["cohort"] == "GSE183653"].copy()

    if has_moesm4:
        u18_ov = overlap_df[overlap_df["cohort"] == "GSE183653"].set_index("gsm")
        u18["M_id"] = clinical.loc[u18.index, "patient_id"].astype(str)
        u18["best_r_33g"] = u18_ov.loc[u18.index, "best_r"]
        u18["zcos_33g"] = u18_ov.loc[u18.index, "zcos_best_r"]
        u18["zcos_site"] = u18_ov.loc[u18.index, "zcos_site"]

        if has_ed3:
            u18["ed3_exact_match"] = u18["M_id"].isin(ed3_ids)
            require(int(u18["ed3_exact_match"].sum()) == 157, "Expected 157 UCSF ED3 exact matches!")
            ed3_subsets = [
                ("All GSE183653 (overlap cohort)", u18, "ordinary_bootstrap"),
                ("ED3 ID-matched subset (n=157)", u18[u18["ed3_exact_match"]], "stratified_bootstrap"),
                ("ED3 ID-unmatched subset (n=28)", u18[~u18["ed3_exact_match"]], "stratified_bootstrap"),
                ("33-gene r > 0.95 subset", u18[u18["best_r_33g"] > 0.95], "stratified_bootstrap"),
                ("33-gene r <= 0.95 subset", u18[u18["best_r_33g"] <= 0.95], "stratified_bootstrap"),
                ("Neither ID-matched nor r > 0.95", u18[(~u18["ed3_exact_match"]) & (u18["best_r_33g"] <= 0.95)], "stratified_bootstrap"),
                ("Gene-centered z-cos > 0.85 (UCSF)", u18[(u18["zcos_33g"] > 0.85) & (u18["zcos_site"] == "UCSF")], "stratified_bootstrap"),
                ("Gene-centered z-cos <= 0.85 (unmatched)", u18[~((u18["zcos_33g"] > 0.85) & (u18["zcos_site"] == "UCSF"))], "stratified_bootstrap"),
            ]
            ed3_rng = np.random.default_rng(SEED + 2)
            ed3_rows = []
            for lbl, sub, ci_m in ed3_subsets:
                ys = sub["y"].to_numpy()
                sv = sub["NatMed34"].to_numpy()
                if ci_m == "ordinary_bootstrap":
                    a_u = weighted_auc_batch(eval_W[("GSE183653", "all")], ys, sv)
                    obs_a, lo, hi = float(a_u[0]), float(np.quantile(a_u[1:], 0.025)), float(np.quantile(a_u[1:], 0.975))
                else:
                    obs_a = concordance(sv[ys == 1], sv[ys == 0])
                    idx_p, idx_n = np.where(ys == 1)[0], np.where(ys == 0)[0]
                    draws = [
                        concordance(sv[ed3_rng.choice(idx_p, len(idx_p), replace=True)],
                                    sv[ed3_rng.choice(idx_n, len(idx_n), replace=True)])
                        for _ in range(B)
                    ]
                    lo, hi = [float(v) for v in np.quantile(draws, [0.025, 0.975])]
                ed3_rows.append({
                    "subset": lbl, "ci_method": ci_m, "n": len(sub),
                    "n_G1": int((ys == 0).sum()), "n_G23": int((ys == 1).sum()),
                    "median_best_r_33g": float(np.median(sub["best_r_33g"])),
                    "median_zcos_33g": float(np.median(sub["zcos_33g"])),
                    "auc_natmed34": obs_a, "ci95_lo": lo, "ci95_hi": hi,
                })
            pd.DataFrame(ed3_rows).to_csv(OUT / "ed3_overlap_sensitivity.csv", index=False)

        b13_ov = overlap_df[overlap_df["cohort"] == "GSE136661"].set_index("gsm")
        b13_prim["zcos_33g"] = b13_ov.loc[b13_prim.index, "zcos_best_r"]
        b13_prim["zcos_site"] = b13_ov.loc[b13_prim.index, "zcos_site"]
        b13_match = (b13_prim["zcos_33g"] > 0.85) & (b13_prim["zcos_site"] == "Baylor")

        # Verify 84/84 Baylor z-cos > 0.85 hits fall 100% inside GSE189672 (101 matched primaries)
        g189_gsms = set(g189.loc[g189["in_GSE136661_by_title"].astype(str).str.lower() == "true", "gse136661_gsm"].str.strip())
        n_m84_in_g189 = int(b13_prim.index[b13_match].isin(g189_gsms).sum())
        n_non189_matched = int((b13_match & (~b13_prim.index.isin(g189_gsms))).sum())
        require(n_m84_in_g189 == 84 and n_non189_matched == 0, f"Expected 84/84 z-cos hits in GSE189672, got {n_m84_in_g189}/{n_non189_matched}")

        # Stratified bootstrap for <20-event matched/unmatched strata; unified eval_W for Baylor primary all
        bz_rng = np.random.default_rng(SEED + 3)
        bz_rows = []
        for lbl, sub, ci_m in [
            ("Baylor primary all", b13_prim, "ordinary_bootstrap"),
            ("Baylor primary z-cos > 0.85 (Baylor match)", b13_prim[b13_match], "stratified_bootstrap"),
            ("Baylor primary z-cos <= 0.85 (unmatched)", b13_prim[~b13_match], "stratified_bootstrap"),
        ]:
            ys = sub["y"].to_numpy()
            rec_s = (patel.loc[sub.index, "recurrence_or_primary_tumour_id"] == "Y").astype(int).to_numpy()
            in189_s = sub.index.isin(g189_gsms)
            for mod_k in ["Olar18", "Morshed11_P", "NatMed34"]:
                sv = sub[mod_k].to_numpy()
                if ci_m == "ordinary_bootstrap":
                    a_b = weighted_auc_batch(eval_W[("GSE136661", "primary")], ys, sv)
                    obs_a, lo, hi = float(a_b[0]), float(np.quantile(a_b[1:], 0.025)), float(np.quantile(a_b[1:], 0.975))
                else:
                    obs_a = concordance(sv[ys == 1], sv[ys == 0])
                    idx_p, idx_n = np.where(ys == 1)[0], np.where(ys == 0)[0]
                    draws = [
                        concordance(sv[bz_rng.choice(idx_p, len(idx_p), replace=True)],
                                    sv[bz_rng.choice(idx_n, len(idx_n), replace=True)])
                        for _ in range(B)
                    ]
                    lo, hi = [float(v) for v in np.quantile(draws, [0.025, 0.975])]
                bz_rows.append({
                    "subset": lbl, "ci_method": ci_m, "model": mod_k,
                    "n": len(ys), "n_G23": int(ys.sum()), "g23_pct": float(100.0 * ys.mean()),
                    "n_rec": int(rec_s.sum()), "rec_pct": float(100.0 * rec_s.mean()),
                    "n_in_gse189672": int(in189_s.sum()),
                    "auc": obs_a, "ci95_lo": lo, "ci95_hi": hi,
                })
        pd.DataFrame(bz_rows).to_csv(OUT / "baylor_zcos_overlap_sensitivity.csv", index=False)

    # 5. Deterministic 5-specimen deletion bounds in Baylor primary (n=145, ~140 patients)
    primary = scores[(scores["cohort"] == "GSE136661") & (scores["set"] != "Recurrence")]
    bounds = []
    for model in ["Olar18", "Morshed11_P"] + (["NatMed34"] if has_moesm4 else []):
        pos = np.sort(primary.loc[primary["y"] == 1, model].to_numpy())
        neg = np.sort(primary.loc[primary["y"] == 0, model].to_numpy())
        for remove_pos in range(6):
            remove_neg = 5 - remove_pos
            lo = concordance(pos[: len(pos) - remove_pos], neg[remove_neg:])
            hi = concordance(pos[remove_pos:], neg[: len(neg) - remove_neg])
            bounds.append([model, remove_pos, remove_neg, lo, hi])
    pd.DataFrame(bounds, columns=["model", "removed_high_grade", "removed_grade1", "lower", "upper"]).to_csv(
        OUT / "specimen_deletion_bounds.csv", index=False
    )

    # 6. Baylor primary sensitivity: within-primary re-standardization + descriptive untimed recurrence
    expr13_full = harmonize_gene_index(
        pd.read_csv(next((DATA / "expr").glob("GSE136661_*.tsv.gz")), sep="\t", index_col=0)
    )
    prim_ids = primary.index
    e13_p = expr13_full.loc[expr13_full.index.isin(keep), prim_ids].T
    z_p = (e13_p - e13_p.mean()) / e13_p.std(ddof=0)
    y_p = primary["y"].to_numpy()
    restd_rows = []
    for m_name in ["Olar18", "Morshed11_P"]:
        up, down = GROUPS[m_name]
        s_re = (z_p[z_p.columns.intersection(up)].mean(axis=1) - z_p[z_p.columns.intersection(down)].mean(axis=1)).to_numpy()
        beta = cal_betas[m_name]
        p_re = sigmoid(beta[0] + s_re * beta[1])
        lp_re = np.log(p_re / (1.0 - p_re))
        W1 = np.ones((1, len(y_p)), int)
        restd_rows.append({
            "analysis": "within_primary_restandardized_grade", "subset": "Baylor primary (n=145)",
            "model": m_name, "ci_method": "point_only", "n": len(y_p), "events": int(y_p.sum()),
            "auc": concordance(s_re[y_p == 1], s_re[y_p == 0]), "auc_lo": np.nan, "auc_hi": np.nan,
            "mean_pred": float(p_re.mean()), "oe": float(y_p.sum() / p_re.sum()),
            "citl": float(fit_citl_batch(W1, y_p, lp_re)[0]),
            "slope": float(fit_slope_batch(W1, y_p, lp_re)[0]),
            "brier": float(np.mean((y_p - p_re) ** 2)),
        })
    if has_moesm4:
        mapped_p = pd.DataFrame(index=prim_ids)
        for gene in nat_genes:
            values = ref[gene] if gene in ref else discovery[gene]
            quantiles = (e13_p[gene].rank() - 0.5) / len(e13_p)
            mapped_p[gene] = np.quantile(values.dropna(), quantiles)
        s_nm_re = (weights["intercept"].iloc[0] + ((mapped_p - weights["mean"]) / weights["sd"]) @ weights["weight_on_z"]).to_numpy()
        beta_nm = cal_betas["NatMed34"]
        p_nm_re = sigmoid(beta_nm[0] + s_nm_re * beta_nm[1])
        lp_nm_re = np.log(p_nm_re / (1.0 - p_nm_re))
        W1 = np.ones((1, len(y_p)), int)
        restd_rows.append({
            "analysis": "within_primary_restandardized_grade", "subset": "Baylor primary (n=145)",
            "model": "NatMed34", "ci_method": "point_only", "n": len(y_p), "events": int(y_p.sum()),
            "auc": concordance(s_nm_re[y_p == 1], s_nm_re[y_p == 0]), "auc_lo": np.nan, "auc_hi": np.nan,
            "mean_pred": float(p_nm_re.mean()), "oe": float(y_p.sum() / p_nm_re.sum()),
            "citl": float(fit_citl_batch(W1, y_p, lp_nm_re)[0]),
            "slope": float(fit_slope_batch(W1, y_p, lp_nm_re)[0]),
            "brier": float(np.mean((y_p - p_nm_re) ** 2)),
        })

    p_clin = primary.join(patel[["pathology", "extent_of_resection", "recurrence_or_primary_tumour_id"]])
    rec_subsets = [
        ("Baylor primary all (untimed binary Y/N)", p_clin, "ordinary_bootstrap"),
        ("Baylor primary WHO I all (untimed binary Y/N)", p_clin[p_clin["pathology"] == "WHO I"], "stratified_bootstrap"),
        ("Baylor primary WHO I GTR (untimed binary Y/N)", p_clin[(p_clin["pathology"] == "WHO I") & (p_clin["extent_of_resection"] == "GTR")], "stratified_bootstrap"),
    ]
    rec_rng = np.random.default_rng(SEED + 1)
    rec_models = ["Olar18", "Morshed11_P"] + (["NatMed34"] if has_moesm4 else [])
    for sub_label, df_sub, ci_m in rec_subsets:
        yr = (df_sub["recurrence_or_primary_tumour_id"] == "Y").astype(int).to_numpy()
        idx_pos, idx_neg = np.where(yr == 1)[0], np.where(yr == 0)[0]
        for m_name in rec_models:
            sv = df_sub[m_name].to_numpy()
            if ci_m == "ordinary_bootstrap":
                ra_vec = weighted_auc_batch(eval_W[("GSE136661", "primary")], yr, sv)
                obs_a, lo, hi = float(ra_vec[0]), float(np.quantile(ra_vec[1:], 0.025)), float(np.quantile(ra_vec[1:], 0.975))
            else:
                obs_a = concordance(sv[yr == 1], sv[yr == 0])
                draws = [
                    concordance(sv[rec_rng.choice(idx_pos, len(idx_pos), replace=True)],
                                sv[rec_rng.choice(idx_neg, len(idx_neg), replace=True)])
                    for _ in range(B)
                ]
                lo, hi = [float(v) for v in np.quantile(draws, [0.025, 0.975])]
            restd_rows.append({
                "analysis": "descriptive_untimed_binary_recurrence", "subset": sub_label,
                "model": m_name, "ci_method": ci_m, "n": len(yr), "events": int(yr.sum()),
                "auc": obs_a, "auc_lo": lo, "auc_hi": hi,
                "mean_pred": np.nan, "oe": np.nan, "citl": np.nan, "slope": np.nan, "brier": np.nan,
            })
    pd.DataFrame(restd_rows).to_csv(OUT / "baylor_primary_sensitivity.csv", index=False)

    # 7. Standard Negative Controls in GSE136661 (1,000 draws: exact matched random gene sets vs label permutation)
    mat = expr13_full.loc[expr13_full.std(axis=1) > 0, scores.index[scores["cohort"] == "GSE136661"]]
    mat = ((mat.T - mat.mean(axis=1)) / mat.std(axis=1, ddof=0)).T.to_numpy()
    y13 = scores.loc[scores["cohort"] == "GSE136661", "y"].to_numpy()
    null_rng = np.random.default_rng(SEED)
    nulls, draw_cols = [], {}
    for model in ["Olar18", "Morshed11_P"]:
        n_up, n_dn = cohort_gene_counts[("GSE136661", model)]
        total_k = n_up + n_dn
        s = scores.loc[scores["cohort"] == "GSE136661", model].to_numpy()
        obs_a = concordance(s[y13 == 1], s[y13 == 0])
        rset, lperm = [], []
        for _ in range(1000):
            genes_pick = null_rng.choice(len(mat), total_k, replace=False)
            r = mat[genes_pick[:n_up]].mean(axis=0) - mat[genes_pick[n_up:]].mean(axis=0)
            rset.append(concordance(r[y13 == 1], r[y13 == 0]))
            yp = null_rng.permutation(y13)
            lperm.append(concordance(s[yp == 1], s[yp == 0]))
        draw_cols[f"{model}_random_set"] = rset
        draw_cols[f"{model}_label_perm"] = lperm
        for name, spec, draws in [("matched gene sets", f"{n_up}+{n_dn}", rset), ("label permutation", "fixed score", lperm)]:
            arr = np.asarray(draws)
            k = int((arr >= obs_a).sum())
            nulls.append({
                "model": model, "control": name, "gene_set_spec": spec, "auc": obs_a,
                "null_mean": float(arr.mean()), "null_sd": float(arr.std(ddof=1)),
                "null_p95": float(np.quantile(arr, 0.95)), "k_of_1000": k, "p": (k + 1) / 1001.0,
            })
    pd.DataFrame(nulls).to_csv(OUT / "negative_controls.csv", index=False)
    pd.DataFrame(draw_cols).to_csv(OUT / "negative_control_draws.csv", index=False)

    # 8. Fixed-reference single-sample standardization counterfactuals
    def _eval_cal_1d(y_arr: np.ndarray, lp_arr: np.ndarray) -> dict[str, float]:
        p_arr = sigmoid(lp_arr)
        auc_v = concordance(lp_arr[y_arr == 1], lp_arr[y_arr == 0])
        oe_v = float(y_arr.sum() / p_arr.sum())
        a_v = 0.0
        for _ in range(30):
            q_v = sigmoid(lp_arr + a_v)
            step_v = (y_arr.sum() - q_v.sum()) / max(float((q_v * (1.0 - q_v)).sum()), 1e-12)
            a_v += step_v
            if abs(step_v) < 1e-10:
                break
        sl_v = float(fit_logistic_1d(lp_arr, y_arr)[1])
        br_v = float(np.mean((p_arr - y_arr) ** 2))
        return {"mean_pred": float(p_arr.mean()), "auc": auc_v, "oe": oe_v, "citl": float(a_v), "slope": sl_v, "brier": br_v}

    def _score_z(z_df: pd.DataFrame, up_g: list[str], dn_g: list[str]) -> tuple[np.ndarray, int]:
        u_in = z_df.columns.intersection(up_g)
        d_in = z_df.columns.intersection(dn_g)
        require(len(u_in) > 0 and len(d_in) > 0, f"Insufficient signature coverage in _score_z: up={len(u_in)}, down={len(d_in)}")
        return (z_df[u_in].mean(axis=1) - z_df[d_in].mean(axis=1)).to_numpy(), len(u_in) + len(d_in)

    cf_keep = set(g for m_k in ("Olar18", "Morshed11_P") for gs in GROUPS[m_k] for g in gs)
    cf_exprs = {co: expr_sub_4[co][expr_sub_4[co].columns.intersection(cf_keep)] for co in ("GSE16581", "GSE43290", "GSE136661", "GSE183653")}
    cf_ys = y_sub_4

    patel_13 = patel.loc[cf_exprs["GSE136661"].index]
    is_rec_baylor = (patel_13["cohort"] == "Recurrence").to_numpy()
    rec_linked_pids = set(
        patel_13.loc[is_rec_baylor, "recurrence_or_primary_tumour_id"]
        .astype(str).str.strip().str.strip("*").str.upper()
    )
    prim_spec_norm = patel_13["specimen"].astype(str).str.strip().str.strip("*").str.upper()
    is_disjoint_prim = (~is_rec_baylor) & (~prim_spec_norm.isin(rec_linked_pids).to_numpy())
    require(int(is_disjoint_prim.sum()) == 136, f"Expected 136 disjoint primary specimens, got {int(is_disjoint_prim.sum())}")

    cf_transfers = [
        ("same_assay_baylor_prim_to_rec", "GSE136661_primary", "GSE136661_recurrence",
         "Same pipeline (log2-CPM): Baylor primary -> recurrent",
         cf_exprs["GSE136661"].loc[~is_rec_baylor], cf_ys["GSE136661"][~is_rec_baylor],
         cf_exprs["GSE136661"].loc[is_rec_baylor], cf_ys["GSE136661"][is_rec_baylor]),
        ("same_assay_baylor_prim_disjoint_to_rec", "GSE136661_primary_disjoint", "GSE136661_recurrence",
         "Same pipeline (log2-CPM): Baylor primary excluding 9 recurrent-linked primaries -> recurrent",
         cf_exprs["GSE136661"].loc[is_disjoint_prim], cf_ys["GSE136661"][is_disjoint_prim],
         cf_exprs["GSE136661"].loc[is_rec_baylor], cf_ys["GSE136661"][is_rec_baylor]),
        ("cross_unit_baylor_to_ucsf", "GSE136661", "GSE183653",
         "Cross-site/pipeline/unit RNA-seq: Baylor log2-CPM -> UCSF log2-TPM",
         cf_exprs["GSE136661"], cf_ys["GSE136661"],
         cf_exprs["GSE183653"], cf_ys["GSE183653"]),
        ("cross_unit_ucsf_to_baylor", "GSE183653", "GSE136661",
         "Cross-site/pipeline/unit RNA-seq: UCSF log2-TPM -> Baylor log2-CPM",
         cf_exprs["GSE183653"], cf_ys["GSE183653"],
         cf_exprs["GSE136661"], cf_ys["GSE136661"]),
        ("cross_array_gse16581_to_gse43290", "GSE16581", "GSE43290",
         "Cross-array Affymetrix: GSE16581 U133Plus2 -> GSE43290 U133A",
         cf_exprs["GSE16581"], cf_ys["GSE16581"],
         cf_exprs["GSE43290"], cf_ys["GSE43290"]),
    ]

    cf_rows = []
    for t_id, tr_lbl, te_lbl, t_desc, X_tr, y_tr, X_te, y_te in cf_transfers:
        common_g = X_tr.columns.intersection(X_te.columns)
        X_tr_c, X_te_c = X_tr[common_g], X_te[common_g]
        mu_tr, sd_tr = X_tr_c.mean(), X_tr_c.std(ddof=0)
        Z_tr = (X_tr_c - mu_tr) / sd_tr
        Z_te_within = (X_te_c - X_te_c.mean()) / X_te_c.std(ddof=0)
        Z_te_fixed = (X_te_c - mu_tr) / sd_tr
        for m_k in ("Olar18", "Morshed11_P"):
            up_g, dn_g = GROUPS[m_k]
            s_tr_cf, n_comm = _score_z(Z_tr, up_g, dn_g)
            beta_cf = fit_logistic_1d(s_tr_cf, y_tr)
            for norm_mode, Z_te_use in [("within_cohort_z", Z_te_within), ("fixed_ref_z", Z_te_fixed)]:
                s_te_cf, _ = _score_z(Z_te_use, up_g, dn_g)
                lp_te = beta_cf[0] + beta_cf[1] * s_te_cf
                met = _eval_cal_1d(y_te, lp_te)
                cf_rows.append({
                    "transfer_id": t_id, "description": t_desc, "train_cohort": tr_lbl, "test_cohort": te_lbl,
                    "train_n": len(y_tr), "train_prev": float(y_tr.mean()),
                    "test_n": len(y_te), "test_prev": float(y_te.mean()),
                    "model": m_k, "n_common_genes": n_comm, "normalization": norm_mode, **met,
                })
    pd.DataFrame(cf_rows).to_csv(OUT / "fixed_reference_calibration.csv", index=False)

    # Controlled same-pipeline case-mix shift inside GSE183653 (500 repeated splits)
    cf_rng = np.random.default_rng(SEED + 101)
    X_u, y_u = cf_exprs["GSE183653"], cf_ys["GSE183653"]
    pos_u, neg_u = np.where(y_u == 1)[0], np.where(y_u == 0)[0]
    shift_summary, shift_draws = [], []
    for sc_id, sc_lbl, n_tp, n_tn in [
        ("shift_50_to_20", "Low-prevalence shift (50% -> 20%, n=45)", 9, 36),
        ("shift_50_to_80", "High-prevalence shift (50% -> 80%, n=45)", 36, 9),
    ]:
        target_prev = n_tp / (n_tp + n_tn)
        bayes_offset = float(np.log(target_prev / (1.0 - target_prev)) - np.log(0.5 / 0.5))
        for m_k in ("Olar18", "Morshed11_P"):
            up_g, dn_g = GROUPS[m_k]
            recs = {"within_cohort_z": [], "fixed_ref_z": []}
            for rep in range(500):
                pp = cf_rng.permutation(pos_u)
                nn = cf_rng.permutation(neg_u)
                tr_i = np.concatenate([pp[:50], nn[:50]])
                te_i = np.concatenate([pp[50 : 50 + n_tp], nn[50 : 50 + n_tn]])
                Xtr_s, ytr_s = X_u.iloc[tr_i], y_u[tr_i]
                Xte_s, yte_s = X_u.iloc[te_i], y_u[te_i]
                mu_s, sd_s = Xtr_s.mean(), Xtr_s.std(ddof=0)
                s_tr_s, _ = _score_z((Xtr_s - mu_s) / sd_s, up_g, dn_g)
                beta_s = fit_logistic_1d(s_tr_s, ytr_s)
                for norm_mode, Zte_s in [
                    ("within_cohort_z", (Xte_s - Xte_s.mean()) / Xte_s.std(ddof=0)),
                    ("fixed_ref_z", (Xte_s - mu_s) / sd_s),
                ]:
                    s_te_s, _ = _score_z(Zte_s, up_g, dn_g)
                    lp_s = beta_s[0] + beta_s[1] * s_te_s
                    ms = _eval_cal_1d(yte_s, lp_s)
                    recs[norm_mode].append(ms)
                    shift_draws.append({
                        "scenario_id": sc_id, "model": m_k, "normalization": norm_mode,
                        "replicate": rep + 1, **ms,
                    })
            for norm_mode in ("within_cohort_z", "fixed_ref_z"):
                df_m = pd.DataFrame(recs[norm_mode])
                shift_summary.append({
                    "scenario_id": sc_id, "scenario_label": sc_lbl,
                    "train_prev": 0.50, "test_prev": target_prev,
                    "bayes_prior_shift_logit": bayes_offset, "model": m_k,
                    "normalization": norm_mode, "n_splits": len(df_m),
                    "mean_pred_median": float(df_m["mean_pred"].median()),
                    "oe_median": float(df_m["oe"].median()),
                    "oe_iqr_lo": float(df_m["oe"].quantile(0.25)), "oe_iqr_hi": float(df_m["oe"].quantile(0.75)),
                    "citl_median": float(df_m["citl"].median()),
                    "citl_iqr_lo": float(df_m["citl"].quantile(0.25)), "citl_iqr_hi": float(df_m["citl"].quantile(0.75)),
                    "slope_median": float(df_m["slope"].median()),
                    "brier_median": float(df_m["brier"].median()),
                    "brier_iqr_lo": float(df_m["brier"].quantile(0.25)), "brier_iqr_hi": float(df_m["brier"].quantile(0.75)),
                    "auc_median": float(df_m["auc"].median()),
                })
    pd.DataFrame(shift_summary).to_csv(OUT / "controlled_casemix_shift.csv", index=False)
    pd.DataFrame(shift_draws).to_csv(OUT / "controlled_casemix_shift_draws.csv", index=False)

    # 9. Dynamic GSE16181 surrogate survival recomputation (apparent C-index + bootstrap 95% CI; no single-binary optimism!)
    g16 = pd.read_csv(DATA / "historical/gse16181_metadata.csv")
    g16["implausible_time"] = g16["implausible_time"].astype(str).str.lower().isin(["true", "1"])
    g16_rows = []
    for label, sub in [
        ("Raw cohort (all n=252; 92 events)", g16.copy()),
        ("Conservative cohort (truly excluding 10 implausible times; n=242; 82 events)", g16[~g16["implausible_time"]].copy()),
    ]:
        t_d = sub["time_days"].to_numpy(dtype=float)
        t_y = sub["time_years"].to_numpy(dtype=float)
        ev = sub["recurrence_event"].to_numpy(dtype=int)
        gb = sub["grade_binary"].to_numpy(dtype=int)
        beta_c, se_c, hr_c, hr_lo, hr_hi, cox_p = cox_1d_efron(t_d, ev, gb.astype(float))
        lr_p = logrank_2grp(t_d, ev, gb)
        c_app = harrell_c_index(t_d, ev, beta_c * gb.astype(float))
        rk_med = rev_km_median(t_y, ev)

        boot_rng = np.random.default_rng(SEED)
        c_boots = []
        for _ in range(500):
            bi = boot_rng.choice(len(sub), len(sub), replace=True)
            if ev[bi].sum() < 5 or len(np.unique(gb[bi])) < 2:
                continue
            c_boots.append(harrell_c_index(t_d[bi], ev[bi], gb[bi].astype(float)))
        g16_rows.append({
            "cohort_version": label, "n": len(sub),
            "n_G1": int((gb == 0).sum()), "events_G1": int(ev[gb == 0].sum()),
            "n_G23": int((gb == 1).sum()), "events_G23": int(ev[gb == 1].sum()),
            "n_events": int(ev.sum()), "rev_km_median_followup_yr": rk_med,
            "logrank_p": lr_p, "HR": hr_c, "HR_ci95_lo": hr_lo, "HR_ci95_hi": hr_hi, "cox_p": cox_p,
            "c_index_apparent": c_app,
            "c_index_ci95_lo": float(np.quantile(c_boots, 0.025)),
            "c_index_ci95_hi": float(np.quantile(c_boots, 0.975)),
        })
    pd.DataFrame(g16_rows).to_csv(OUT / "gse16181_survival.csv", index=False)

    # 10. Dynamic cross-modal summary (joins Zone-B Choudhury labels at runtime; computes Dunn+BH dynamically!)
    if has_choudhury:
        f5 = pd.read_csv(DATA / "F5_scores.csv")
        f5["choudhury_group"] = ucsf_labels.loc[f5["gsm"], "choudhury_class"].to_numpy()
        f6 = pd.read_csv(DATA / "F6_scores.csv")
        f6_u = f6[f6["dataset"] == "GSE183653"].copy()
        f6_u["choudhury_group"] = ucsf_labels.loc[f6_u["sample_id"], "choudhury_class"].to_numpy()
        gsva = pd.read_csv(DATA / "historical/gsva_scores.csv").set_index("sample_id")

        groups_order = ["Merlin-intact", "Immune-enriched", "Hypermitotic"]
        mp_vals = [f5.loc[f5["choudhury_group"] == g, "MPscore_A"].to_numpy() for g in groups_order]
        kw_mp_stat, kw_mp_p = kruskal(*mp_vals)
        y_hyper_mp = (f5["choudhury_group"] == "Hypermitotic").astype(int).to_numpy()
        s_mp_py = f5["MPscore_A"].to_numpy()
        auc_mp_py = concordance(s_mp_py[y_hyper_mp == 1], s_mp_py[y_hyper_mp == 0])
        s_mp_r = gsva.loc[f5["gsm"], "MPscore_A"].to_numpy()
        auc_mp_r = concordance(s_mp_r[y_hyper_mp == 1], s_mp_r[y_hyper_mp == 0])

        # Benchmark Morshed11_P on Hypermitotic directly for fair context
        s_mor_u = scores.loc[f5["gsm"], "Morshed11_P"].to_numpy()
        auc_mor_hyper = concordance(s_mor_u[y_hyper_mp == 1], s_mor_u[y_hyper_mp == 0])

        f5_g1 = f5[f5["grade"] == 1].copy()
        g1_groups = {g: f5_g1.loc[f5_g1["choudhury_group"] == g, "MPscore_A"].to_numpy() for g in groups_order}
        kw_g1_stat, kw_g1_p = kruskal(*g1_groups.values())
        dunn_g1 = dunn_bh_test(g1_groups)
        yh_g1 = (f5_g1["choudhury_group"] == "Hypermitotic").astype(int).to_numpy()
        smp_g1 = f5_g1["MPscore_A"].to_numpy()
        auc_mp_g1 = concordance(smp_g1[yh_g1 == 1], smp_g1[yh_g1 == 0])
        smor_g1 = scores.loc[f5_g1["gsm"], "Morshed11_P"].to_numpy()
        auc_mor_g1_hyper = concordance(smor_g1[yh_g1 == 1], smor_g1[yh_g1 == 0])

        n_vals = [f6_u.loc[f6_u["choudhury_group"] == g, "proxy_ssgsea"].to_numpy() for g in groups_order]
        kw_n_stat, kw_n_p = kruskal(*n_vals)
        y_hyper_n = (f6_u["choudhury_group"] == "Hypermitotic").astype(int).to_numpy()
        sn_raw = f6_u["proxy_ssgsea"].to_numpy()
        auc_n_raw = concordance(sn_raw[y_hyper_n == 1], sn_raw[y_hyper_n == 0])
        auc_n_py = concordance((-sn_raw)[y_hyper_n == 1], (-sn_raw)[y_hyper_n == 0])

        pd.DataFrame([{
            "n_gse183653": len(f5), "n_hypermitotic": int(y_hyper_mp.sum()),
            "mp_kw_stat": float(kw_mp_stat), "mp_kw_p": float(kw_mp_p),
            "mp_med_merlin": float(np.median(mp_vals[0])), "mp_med_immune": float(np.median(mp_vals[1])), "mp_med_hyper": float(np.median(mp_vals[2])),
            "mp_hyper_auc_py": auc_mp_py, "mp_hyper_auc_r_gsva": auc_mp_r,
            "morshed11_hyper_auc": auc_mor_hyper, "morshed11_g1_hyper_auc": auc_mor_g1_hyper,
            "mp_g1_n": len(f5_g1), "mp_g1_hyper_n": int(yh_g1.sum()),
            "mp_g1_kw_stat": float(kw_g1_stat), "mp_g1_kw_p": float(kw_g1_p),
            "mp_g1_hyper_auc": auc_mp_g1, "mp_g1_max_dunn_bh_p": float(dunn_g1["p_BH"].max()),
            "niche_kw_stat": float(kw_n_stat), "niche_kw_p": float(kw_n_p),
            "niche_med_merlin": float(np.median(n_vals[0])), "niche_med_immune": float(np.median(n_vals[1])), "niche_med_hyper": float(np.median(n_vals[2])),
            "niche_hyper_auc_raw_py": auc_n_raw, "niche_hyper_auc_py": auc_n_py,
            "niche_orientation": "inverted_expected_lower_in_hypermitotic",
        }]).to_csv(OUT / "cross_modal_summary.csv", index=False)

    # =========================================================================
    # 11. Extended Audit Methodology Controls (PROLIF30 LRT + clean 50-NN/50-bin
    #     matching, meningioma neuropathology/CNV biology controls, Layer-2
    #     random controls, Baylor two-endpoint + EOR, overlap DD, fixed-ref CIs)
    # =========================================================================
    q3_meta = json.loads((DATA / "q3_gene_sets.json").read_text(encoding="utf-8"))
    prolif30_genes = q3_meta["PROLIF30_positive_control"]["PROLIF30"]
    prolif6_genes = q3_meta["PROLIF30_positive_control"]["PROLIF6"]
    all_model_genes = set(OLAR18_ALL) | set(GROUPS["Morshed11_P"][0]) | set(GROUPS["Morshed11_P"][1]) | set(nat_genes)
    require(len(prolif30_genes) == 30 and len(set(prolif30_genes) & all_model_genes) == 0, "PROLIF30 must have 30 genes with 0 overlap!")
    require(len(prolif6_genes) == 6 and len(set(prolif6_genes) & all_model_genes) == 0, "PROLIF6 must have 6 genes with 0 overlap!")

    expr18_full = harmonize_gene_index(
        pd.read_csv(next((DATA / "expr").glob("GSE183653_*.tsv.gz")), sep="\t", index_col=0)
    )
    full_expr_map = {"GSE136661": expr13_full, "GSE183653": expr18_full}

    # 11a. Proliferation positive controls + nested LRT + residualised delta-AUC + clean fine matched nulls
    prolif_ctrl_rows, prolif_null_rows, prolif_resid_delta_rows = [], [], []
    prolif_rng = np.random.default_rng(SEED + 201)
    active_eval_models = ("Olar18", "Morshed11_P", "NatMed34") if has_moesm4 else ("Olar18", "Morshed11_P")

    for coh_p, sub_p, df_p in [
        ("GSE136661", "all", scores[scores["cohort"] == "GSE136661"]),
        ("GSE136661", "primary", scores[(scores["cohort"] == "GSE136661") & (scores["set"] != "Recurrence")]),
        ("GSE183653", "all", scores[scores["cohort"] == "GSE183653"]),
    ]:
        sids = list(df_p.index)
        y_arr = df_p["y"].to_numpy(dtype=int)
        X_sub = full_expr_map[coh_p][sids]
        X_sub = X_sub.loc[X_sub.std(axis=1, ddof=0) > 0]
        Z_sub = X_sub.sub(X_sub.mean(axis=1), axis=0).div(X_sub.std(axis=1, ddof=0), axis=0)

        p30_in = [g for g in prolif30_genes if g in Z_sub.index]
        p6_in = [g for g in prolif6_genes if g in Z_sub.index]
        require(len(p30_in) == 30 and len(p6_in) == 6, f"Missing PROLIF genes in {coh_p}/{sub_p}")
        s_p30 = Z_sub.loc[p30_in].mean(axis=0).to_numpy(dtype=float)
        s_p6 = Z_sub.loc[p6_in].mean(axis=0).to_numpy(dtype=float)
        s_mki = Z_sub.loc["MKI67"].to_numpy(dtype=float)

        for ctrl_name, ctrl_vec in [("PROLIF30", s_p30), ("PROLIF6", s_p6), ("MKI67", s_mki)]:
            ctrl_auc = concordance(ctrl_vec[y_arr == 1], ctrl_vec[y_arr == 0])
            z_cv = (ctrl_vec - ctrl_vec.mean()) / max(ctrl_vec.std(ddof=0), 1e-12)
            _, _, _, ll_null, _ = fit_logistic_multi(z_cv[:, None], y_arr)
            for mod_name in active_eval_models:
                sv = df_p[mod_name].to_numpy(dtype=float)
                obs_m_auc = concordance(sv[y_arr == 1], sv[y_arr == 0])
                rho_c = float(spearmanr(sv, ctrl_vec).statistic)
                Xd = np.column_stack([np.ones(len(ctrl_vec)), ctrl_vec])
                b_ols, *_ = np.linalg.lstsq(Xd, sv, rcond=None)
                resid = sv - Xd @ b_ols
                r2_c = float(1.0 - np.var(resid) / max(np.var(sv), 1e-12))
                auc_resid = concordance(resid[y_arr == 1], resid[y_arr == 0])
                z_sv = (sv - sv.mean()) / max(sv.std(ddof=0), 1e-12)
                b_ml, se_ml, p_ml, ll_full, lp_comb = fit_logistic_multi(np.column_stack([z_sv, z_cv]), y_arr)
                lrt_stat = max(0.0, 2.0 * (ll_full - ll_null))
                lrt_p = float(chi2.sf(lrt_stat, 1))
                comb_auc = concordance(lp_comb[y_arr == 1], lp_comb[y_arr == 0])
                prolif_ctrl_rows.append({
                    "cohort": coh_p, "subset": sub_p, "n": len(y_arr), "events": int(y_arr.sum()),
                    "prolif_control": ctrl_name, "prolif_auc": ctrl_auc,
                    "model": mod_name, "model_auc": obs_m_auc, "delta_model_minus_prolif": obs_m_auc - ctrl_auc,
                    "spearman_rho_with_prolif": rho_c, "r_squared_with_prolif": r2_c,
                    "residualized_auc": auc_resid,
                    "prolif_adjusted_or_per_sd": float(np.exp(b_ml[1])),
                    "prolif_adjusted_or_lo": float(np.exp(b_ml[1] - 1.959964 * se_ml[1])),
                    "prolif_adjusted_or_hi": float(np.exp(b_ml[1] + 1.959964 * se_ml[1])),
                    "prolif_adjusted_p": float(p_ml[1]),
                    "nested_lrt_chi2": lrt_stat, "nested_lrt_p": lrt_p, "nested_combined_auc": comb_auc,
                })

        # Paired bootstrap PROLIF30-residualised delta-AUC
        W_cur = eval_W[(coh_p, sub_p)]
        n_cur = float(len(y_arr))
        x_p30 = s_p30
        x_bar = (W_cur @ x_p30) / n_cur
        x_var = np.clip((W_cur @ (x_p30 * x_p30)) / n_cur - x_bar * x_bar, 1e-12, None)
        raw_aucs_p, resid_aucs_p = {}, {}
        for mod_name in active_eval_models:
            sv = df_p[mod_name].to_numpy(dtype=float)
            raw_aucs_p[mod_name] = weighted_auc_batch(W_cur, y_arr, sv)
            s_bar = (W_cur @ sv) / n_cur
            cov_xs = (W_cur @ (x_p30 * sv)) / n_cur - x_bar * s_bar
            slope_b = cov_xs / x_var
            inter_b = s_bar - slope_b * x_bar
            ra_arr = np.empty(len(W_cur), dtype=float)
            for bi in range(len(W_cur)):
                r_vec = sv - (inter_b[bi] + slope_b[bi] * x_p30)
                ra_arr[bi] = weighted_concordance_1d(W_cur[bi], y_arr, r_vec)
            resid_aucs_p[mod_name] = ra_arr
        comp_list_r = [("Morshed11_P - Olar18", "Morshed11_P", "Olar18")]
        if has_moesm4:
            comp_list_r += [("NatMed34 - Olar18", "NatMed34", "Olar18"), ("Morshed11_P - NatMed34", "Morshed11_P", "NatMed34")]
        for comp_lbl, m1, m2 in comp_list_r:
            raw_d0 = float(raw_aucs_p[m1][0] - raw_aucs_p[m2][0])
            res_d = resid_aucs_p[m1] - resid_aucs_p[m2]
            res_d0, res_db = float(res_d[0]), res_d[1:]
            se_r = max(float(np.std(res_db, ddof=1)), 1e-12)
            p_res = float((1 + np.sum(np.abs(res_db - res_d0) / se_r >= abs(res_d0) / se_r)) / (B + 1))
            att_abs = raw_d0 - res_d0
            att_pct = (100.0 * (1.0 - res_d0 / raw_d0)) if abs(raw_d0) > 1e-6 else np.nan
            prolif_resid_delta_rows.append({
                "cohort": coh_p, "subset": sub_p, "n": len(y_arr), "events": int(y_arr.sum()),
                "prolif_control": "PROLIF30", "comparison": comp_lbl,
                "raw_delta_auc": raw_d0, "resid_delta_auc": res_d0,
                "resid_delta_lo": float(np.quantile(res_db, 0.025)), "resid_delta_hi": float(np.quantile(res_db, 0.975)),
                "resid_p_two_sided": p_res, "attenuation_abs": att_abs, "attenuation_pct": att_pct,
            })

        # Clean without-replacement fine PROLIF30-correlation-matched random gene-set nulls (50-NN primary + 50-bin sensitivity)
        if sub_p == "all":
            A = Z_sub.to_numpy(dtype=float)
            g_names = np.array(Z_sub.index)
            g_idx_map = {g: i for i, g in enumerate(g_names)}
            p30_z = (s_p30 - s_p30.mean()) / max(s_p30.std(ddof=0), 1e-12)
            A_z = (A - A.mean(axis=1, keepdims=True)) / np.where(A.std(axis=1, ddof=0, keepdims=True) > 0, A.std(axis=1, ddof=0, keepdims=True), 1.0)
            corr30 = (A_z @ p30_z) / len(p30_z)
            auc_p30_val = concordance(s_p30[y_arr == 1], s_p30[y_arr == 0])
            auc_mki_val = concordance(s_mki[y_arr == 1], s_mki[y_arr == 0])

            for mod_name in ("Olar18", "Morshed11_P"):
                up_g, dn_g = GROUPS[mod_name]
                up_idx = [g_idx_map[g] for g in up_g if g in g_idx_map]
                dn_idx = [g_idx_map[g] for g in dn_g if g in g_idx_map]
                excl_set = set(prolif30_genes) | set(up_g) | set(dn_g)
                cand_mask = np.array([g not in excl_set for g in g_names])
                cand_indices = np.where(cand_mask)[0]
                cand_corrs = corr30[cand_indices]

                sv_obs = df_p[mod_name].to_numpy(dtype=float)
                sv_obs_z = (sv_obs - sv_obs.mean()) / max(sv_obs.std(ddof=0), 1e-12)
                target_r = float((sv_obs_z @ p30_z) / len(p30_z))
                obs_a = concordance(sv_obs[y_arr == 1], sv_obs[y_arr == 0])

                # Design 1: Per-gene 50-NN fine correlation matching (clean pool, without replacement)
                nn_pools_u = [cand_indices[np.argsort(np.abs(cand_corrs - corr30[i]))[:50]] for i in up_idx]
                nn_pools_d = [cand_indices[np.argsort(np.abs(cand_corrs - corr30[i]))[:50]] for i in dn_idx]

                # Design 2: 50-bin equal-frequency quantile matching (clean pool, without replacement)
                bin50_cand = pd.qcut(pd.Series(cand_corrs).rank(method="first"), 50, labels=False).to_numpy()
                bin50_pools = [cand_indices[bin50_cand == b] for b in range(50)]
                bin50_edges = [float(np.max(cand_corrs[bin50_cand == b])) for b in range(50)]

                def _assign_bin50(r_val: float) -> int:
                    for bi_k, ed in enumerate(bin50_edges):
                        if r_val <= ed:
                            return bi_k
                    return 49

                b50_u = [_assign_bin50(float(corr30[i])) for i in up_idx]
                b50_d = [_assign_bin50(float(corr30[i])) for i in dn_idx]

                for design_lbl, pools_u, pools_d in [
                    ("PROLIF30_50NN_clean_wor", nn_pools_u, nn_pools_d),
                    ("PROLIF30_50bin_clean_wor", [bin50_pools[b] for b in b50_u], [bin50_pools[b] for b in b50_d]),
                ]:
                    draws_pm, null_rs = [], []
                    for _ in range(1000):
                        used_g: set[int] = set()
                        iu, idn = [], []
                        for pl in pools_u:
                            avail = [int(x) for x in pl if int(x) not in used_g]
                            pick = int(prolif_rng.choice(avail))
                            iu.append(pick)
                            used_g.add(pick)
                        for pl in pools_d:
                            avail = [int(x) for x in pl if int(x) not in used_g]
                            pick = int(prolif_rng.choice(avail))
                            idn.append(pick)
                            used_g.add(pick)
                        sc_d = A[iu].mean(axis=0) - A[idn].mean(axis=0)
                        sc_dz = (sc_d - sc_d.mean()) / max(sc_d.std(ddof=0), 1e-12)
                        null_rs.append(float((sc_dz @ p30_z) / len(p30_z)))
                        draws_pm.append(concordance(sc_d[y_arr == 1], sc_d[y_arr == 0]))
                    arr_pm = np.asarray(draws_pm)
                    arr_nr = np.asarray(null_rs)
                    k_pm = int((arr_pm >= obs_a).sum())
                    prolif_null_rows.append({
                        "cohort": coh_p, "model": mod_name, "null_design": design_lbl,
                        "gene_set_spec": f"{len(up_idx)}+{len(dn_idx)}",
                        "target_prolif_r": target_r,
                        "null_prolif_r_mean": float(arr_nr.mean()),
                        "null_prolif_r_sd": float(arr_nr.std(ddof=1)),
                        "observed_auc": obs_a,
                        "null_mean": float(arr_pm.mean()), "null_sd": float(arr_pm.std(ddof=1)),
                        "null_p95": float(np.quantile(arr_pm, 0.95)),
                        "k_of_1000": k_pm, "empirical_p": (k_pm + 1) / 1001.0,
                        "PROLIF30_auc": auc_p30_val,
                        "MKI67_auc": auc_mki_val,
                    })

    pd.DataFrame(prolif_ctrl_rows).to_csv(OUT / "proliferation_controls.csv", index=False)
    pd.DataFrame(prolif_null_rows).to_csv(OUT / "proliferation_matched_nulls.csv", index=False)
    pd.DataFrame(prolif_resid_delta_rows).to_csv(OUT / "proliferation_residualized_delta.csv", index=False)

    # 11a2. Meningioma neuropathology/CNV biology controls & 61-tumour non-overlapping Baylor residualisation
    bio_rows = []
    bio_strata = [
        ("GSE136661", "all", scores[scores["cohort"] == "GSE136661"]),
        ("GSE136661", "primary", scores[(scores["cohort"] == "GSE136661") & (scores["set"] != "Recurrence")]),
    ]
    if has_moesm4:
        bio_strata += [
            ("GSE136661", "primary_ED4f_matched_n84", b13_prim[b13_match]),
            ("GSE136661", "primary_ED4f_unmatched_n61", b13_prim[~b13_match]),
        ]
    bio_strata += [
        ("GSE183653", "all", scores[scores["cohort"] == "GSE183653"]),
        ("GSE183653", "G2_vs_G1_excl_G3", scores[(scores["cohort"] == "GSE183653") & (scores["grade"] <= 2)]),
    ]
    for co_b, sub_b, fr_b in bio_strata:
        sids_b = list(fr_b.index)
        yb = fr_b["y"].to_numpy(dtype=int)
        Xb = full_expr_map[co_b][sids_b]
        Xb = Xb.loc[Xb.std(axis=1, ddof=0) > 0]
        Zb = Xb.sub(Xb.mean(axis=1), axis=0).div(Xb.std(axis=1, ddof=0), axis=0)

        sp30_b = Zb.loc[prolif30_genes].mean(axis=0).to_numpy(float)
        z_mki = Zb.loc["MKI67"].to_numpy(float)
        z_pgr = Zb.loc["PGR"].to_numpy(float)
        z_1p = Zb.loc["LINC02593"].to_numpy(float)
        z_14q = Zb.loc["TMEM30B"].to_numpy(float)
        z_6q_a = Zb.loc["ARID1B"].to_numpy(float)
        z_6q_e = Zb.loc["ESR1"].to_numpy(float)
        s_m11 = fr_b["Morshed11_P"].to_numpy(float)

        # Strictly 0-overlap external chromosomal-arm expression proxy (chr1p, chr6q, chr14q; 0/15 overlap with all signatures)
        cnv_spec = q3_meta["CNV_arm_0overlap_15"]
        arm1p_ext = cnv_spec["chr1p_6"]
        arm6q_ext = cnv_spec["chr6q_4"]
        arm14q_ext = cnv_spec["chr14q_5"]
        all_ext_arm = arm1p_ext + arm6q_ext + arm14q_ext
        require(len(set(all_ext_arm) & (all_model_genes | set(prolif30_genes))) == 0, "External CNV arm genes must have 0 overlap")
        z_1p_ext = Zb.loc[arm1p_ext].mean(axis=0).to_numpy(float)
        z_6q_ext = Zb.loc[arm6q_ext].mean(axis=0).to_numpy(float)
        z_14q_ext = Zb.loc[arm14q_ext].mean(axis=0).to_numpy(float)
        sp30_std = (sp30_b - sp30_b.mean()) / max(sp30_b.std(ddof=0), 1e-12)
        arm_comb_ext = (z_1p_ext + z_6q_ext + z_14q_ext) / 3.0
        arm_comb_std = (arm_comb_ext - arm_comb_ext.mean()) / max(arm_comb_ext.std(ddof=0), 1e-12)
        s_ext0ov = sp30_std - arm_comb_std

        s_mki_pgr = z_mki - z_pgr
        s_p30_pgr = sp30_std - z_pgr
        s_5g_cnv = z_mki - (z_pgr + z_1p + z_14q + z_6q_a) / 4.0

        # Residualize Morshed11_P on: (1) PROLIF30 alone; (2) strictly 0-overlap PROLIF30 + external 1p/6q/14q;
        # (3) 0-overlap PROLIF30 + external 1p/6q/14q + clinical IHC marker PGR; and (4) in-panel full-axis decomposition
        X1 = np.column_stack([np.ones(len(yb)), sp30_b])
        r1 = s_m11 - X1 @ np.linalg.lstsq(X1, s_m11, rcond=None)[0]
        r2_p30 = float(1.0 - np.var(r1) / max(np.var(s_m11), 1e-12))
        auc_r1 = concordance(r1[yb == 1], r1[yb == 0])
        p_mw_r1 = float(mannwhitneyu(r1[yb == 1], r1[yb == 0], alternative="two-sided").pvalue)

        X_ext0 = np.column_stack([np.ones(len(yb)), sp30_b, z_1p_ext, z_6q_ext, z_14q_ext])
        r_ext0 = s_m11 - X_ext0 @ np.linalg.lstsq(X_ext0, s_m11, rcond=None)[0]
        r2_ext0 = float(1.0 - np.var(r_ext0) / max(np.var(s_m11), 1e-12))
        auc_rext0 = concordance(r_ext0[yb == 1], r_ext0[yb == 0])
        p_mw_rext0 = float(mannwhitneyu(r_ext0[yb == 1], r_ext0[yb == 0], alternative="two-sided").pvalue)

        X_ext0_pgr = np.column_stack([np.ones(len(yb)), sp30_b, z_1p_ext, z_6q_ext, z_14q_ext, z_pgr])
        r_ext0_pgr = s_m11 - X_ext0_pgr @ np.linalg.lstsq(X_ext0_pgr, s_m11, rcond=None)[0]
        r2_ext0_pgr = float(1.0 - np.var(r_ext0_pgr) / max(np.var(s_m11), 1e-12))
        auc_rext0_pgr = concordance(r_ext0_pgr[yb == 1], r_ext0_pgr[yb == 0])
        p_mw_rext0_pgr = float(mannwhitneyu(r_ext0_pgr[yb == 1], r_ext0_pgr[yb == 0], alternative="two-sided").pvalue)

        X_bio = np.column_stack([np.ones(len(yb)), sp30_b, z_pgr, z_1p, z_14q, z_6q_a, z_6q_e])
        r_bio = s_m11 - X_bio @ np.linalg.lstsq(X_bio, s_m11, rcond=None)[0]
        r2_bio = float(1.0 - np.var(r_bio) / max(np.var(s_m11), 1e-12))
        auc_rbio = concordance(r_bio[yb == 1], r_bio[yb == 0])
        p_mw_rbio = float(mannwhitneyu(r_bio[yb == 1], r_bio[yb == 0], alternative="two-sided").pvalue)

        d_ext0, _, _, p_dl_ext0, _ = delong_paired_test(yb, s_m11, s_ext0ov)
        d_mki_pgr, _, _, p_dl_mki_pgr, _ = delong_paired_test(yb, s_m11, s_mki_pgr)
        d_5g, _, _, p_dl_5g, _ = delong_paired_test(yb, s_m11, s_5g_cnv)

        bio_rows.append({
            "cohort": co_b, "subset": sub_b, "n": len(yb), "events": int(yb.sum()),
            "morshed11_auc": concordance(s_m11[yb == 1], s_m11[yb == 0]),
            "prolif30_auc": concordance(sp30_b[yb == 1], sp30_b[yb == 0]),
            "ext0ov_prolif30_arm_auc": concordance(s_ext0ov[yb == 1], s_ext0ov[yb == 0]),
            "delta_morshed_minus_ext0ov": d_ext0, "p_delong_ext0ov": p_dl_ext0,
            "r2_morshed_by_ext0ov": r2_ext0,
            "morshed_resid_ext0ov_auc": auc_rext0, "morshed_resid_ext0ov_mw_p": p_mw_rext0,
            "r2_morshed_by_ext0ov_plus_pgr": r2_ext0_pgr,
            "morshed_resid_ext0ov_plus_pgr_auc": auc_rext0_pgr, "morshed_resid_ext0ov_plus_pgr_mw_p": p_mw_rext0_pgr,
            "neg_pgr_auc": concordance((-z_pgr)[yb == 1], (-z_pgr)[yb == 0]),
            "mki67_minus_pgr_auc": concordance(s_mki_pgr[yb == 1], s_mki_pgr[yb == 0]),
            "prolif30_minus_pgr_auc": concordance(s_p30_pgr[yb == 1], s_p30_pgr[yb == 0]),
            "classic_5g_mki67_pgr_1p6q14q_auc": concordance(s_5g_cnv[yb == 1], s_5g_cnv[yb == 0]),
            "delta_morshed_minus_mki67_pgr": d_mki_pgr, "p_delong_mki67_pgr": p_dl_mki_pgr,
            "delta_morshed_minus_5g_cnv": d_5g, "p_delong_5g_cnv": p_dl_5g,
            "r2_morshed_by_prolif30": r2_p30,
            "morshed_resid_prolif30_auc": auc_r1, "morshed_resid_prolif30_mw_p": p_mw_r1,
            "r2_morshed_by_prolif30_plus_pgr_1p6q14q": r2_bio,
            "morshed_resid_full_bio_auc": auc_rbio, "morshed_resid_full_bio_mw_p": p_mw_rbio,
        })
    pd.DataFrame(bio_rows).to_csv(OUT / "meningioma_biology_controls.csv", index=False)

    # Single-gene mechanistic breakdown on Baylor primary (n=145) for WHO grade vs untimed recurrence
    y_gr145_b = p_clin["y"].to_numpy(int)
    y_rc145_b = (p_clin["recurrence_or_primary_tumour_id"] == "Y").astype(int).to_numpy()
    e13_p_all = expr13_full[list(p_clin.index)]
    sg_rows = []
    for g_sym, g_dir, g_loc in [
        ("MDM4", +1, "chr1q32.1 (NatMed34 unique)"),
        ("USF1", +1, "chr1q23.3 (NatMed34 unique)"),
        ("CKS2", +1, "chr9q22.2 (mitotic/shared)"),
        ("KIF20A", +1, "chr5q31.2 (mitotic/shared)"),
        ("LINC02593", -1, "chr1p36.33 (1p loss proxy/shared)"),
        ("TMEM30B", -1, "chr14q23.1 (14q loss proxy/shared)"),
        ("ARID1B", -1, "chr6q25.3 (6q loss proxy/shared)"),
        ("PGR", -1, "chr11q22.1 (PR loss/shared)"),
        ("CDKN2C", +1, "chr1p32.3 (Morshed + / NatMed34 -)"),
        ("ESR1", -1, "chr6q25.1 (Morshed - / NatMed34 +)"),
    ]:
        gv = g_dir * e13_p_all.loc[g_sym].to_numpy(float)
        ga_g = concordance(gv[y_gr145_b == 1], gv[y_gr145_b == 0])
        ra_g = concordance(gv[y_rc145_b == 1], gv[y_rc145_b == 0])
        sg_rows.append({
            "gene": g_sym, "signed_direction": "+" if g_dir > 0 else "-", "locus_role": g_loc,
            "baylor_primary_grade_auc": ga_g, "baylor_primary_rec_auc": ra_g, "rec_minus_grade": ra_g - ga_g,
        })
    pd.DataFrame(sg_rows).to_csv(OUT / "baylor_single_gene_mechanisms.csv", index=False)

    # 11b. Layer-2 expression/variance-matched random 18-gene & 9-gene controls (200 draws; strict fold-internal CV)
    expr16_full = harmonize_gene_index(pd.read_csv(next((DATA / "expr").glob("GSE16581_*.tsv.gz")), sep="\t", index_col=0))
    expr43_full = harmonize_gene_index(pd.read_csv(next((DATA / "expr").glob("GSE43290_*.tsv.gz")), sep="\t", index_col=0))
    g43_valid_ids = [s for s in expr43_full.columns if pd.notna(clinical.loc[s, "WHO_grade"])]
    expr43_tum = expr43_full[g43_valid_ids]
    prim13_ids = list(primary.index)
    prim13_mask = np.isin(list(expr13_full.columns), prim13_ids)

    raw_mats_l2 = {"GSE16581": expr16_full, "GSE43290": expr43_tum, "GSE136661": expr13_full, "GSE183653": expr18_full}
    shared_l2_genes = sorted(set.intersection(*[set(m.index[m.std(axis=1, ddof=0) > 0]) for m in raw_mats_l2.values()]))
    raw_arrs_l2 = {co: raw_mats_l2[co].loc[shared_l2_genes].to_numpy(dtype=float) for co in raw_mats_l2}
    z_mats_l2 = {
        co: ((a - a.mean(axis=1, keepdims=True)) / np.where(a.std(axis=1, ddof=0, keepdims=True) > 0, a.std(axis=1, ddof=0, keepdims=True), 1.0))
        for co, a in raw_arrs_l2.items()
    }
    y_vecs_l2 = {co: (clinical.loc[m.columns, "WHO_grade"].astype(float) >= 2).astype(int).to_numpy() for co, m in raw_mats_l2.items()}
    gene_pos_l2 = {g: i for i, g in enumerate(shared_l2_genes)}
    dev_raw_concat = np.hstack([raw_arrs_l2["GSE16581"], raw_arrs_l2["GSE43290"]])
    mu_pool = pd.Series(dev_raw_concat.mean(axis=1), index=shared_l2_genes)
    var_pool = pd.Series(dev_raw_concat.var(axis=1, ddof=0), index=shared_l2_genes)
    q_mu = pd.qcut(mu_pool.rank(method="first"), 10, labels=False)
    q_va = pd.qcut(var_pool.rank(method="first"), 10, labels=False)
    cell_series = pd.Series(list(zip(q_mu, q_va)), index=shared_l2_genes)
    cell_pools = {c: [gene_pos_l2[g] for g in cell_series.index[cell_series == c]] for c in cell_series.unique()}

    def _run_l2_eval(feat_idx: list[int], c_reg: float = 0.3) -> dict[str, float]:
        r_dev = np.vstack([raw_arrs_l2["GSE16581"][feat_idx].T, raw_arrs_l2["GSE43290"][feat_idx].T])
        is16 = dev_cohorts_arr == "GSE16581"
        f_aucs = []
        for tr_i, te_i in cv_splits:
            Xtr_f = np.empty((len(tr_i), len(feat_idx)), dtype=float)
            Xte_f = np.empty((len(te_i), len(feat_idx)), dtype=float)
            for fl in (True, False):
                tm, em = is16[tr_i] == fl, is16[te_i] == fl
                st = r_dev[tr_i[tm]]
                mc = st.mean(axis=0)
                sc = np.where(st.std(axis=0, ddof=0) > 0, st.std(axis=0, ddof=0), 1.0)
                Xtr_f[tm] = (st - mc) / sc
                if np.any(em):
                    Xte_f[em] = (r_dev[te_i[em]] - mc) / sc
            mf = Xtr_f.mean(axis=0)
            sf = np.where(Xtr_f.std(axis=0, ddof=0) > 0, Xtr_f.std(axis=0, ddof=0), 1.0)
            bf = fit_l2_logistic((Xtr_f - mf) / sf, y_dev[tr_i], c_reg)
            sf_sc = bf[0] + ((Xte_f - mf) / sf) @ bf[1:]
            f_aucs.append(concordance(sf_sc[y_dev[te_i] == 1], sf_sc[y_dev[te_i] == 0]))
        X_dev_z = np.vstack([z_mats_l2["GSE16581"][feat_idx].T, z_mats_l2["GSE43290"][feat_idx].T])
        mu_d = X_dev_z.mean(axis=0)
        sd_d = np.where(X_dev_z.std(axis=0, ddof=0) > 0, X_dev_z.std(axis=0, ddof=0), 1.0)
        b_full = fit_l2_logistic((X_dev_z - mu_d) / sd_d, y_dev, c_reg)
        s13 = b_full[0] + ((z_mats_l2["GSE136661"][feat_idx].T - mu_d) / sd_d) @ b_full[1:]
        s18 = b_full[0] + ((z_mats_l2["GSE183653"][feat_idx].T - mu_d) / sd_d) @ b_full[1:]
        y13_l, y18_l = y_vecs_l2["GSE136661"], y_vecs_l2["GSE183653"]
        return {
            "dev_cv5x5": float(np.mean(f_aucs)),
            "GSE136661_all": concordance(s13[y13_l == 1], s13[y13_l == 0]),
            "GSE136661_primary": concordance(s13[prim13_mask & (y13_l == 1)], s13[prim13_mask & (y13_l == 0)]),
            "GSE183653_all": concordance(s18[y18_l == 1], s18[y18_l == 0]),
        }

    for out_fname, gene_set, c_list, seed_off, prefix in [
        ("olar18_l2_random18_control.csv", OLAR18_ALL, [best_C], 202, "olar18"),
        ("morshed9_l2_random9_control.csv", morshed_dev_common, [best_C, panel_best_C["Morshed9_L2"]], 207, "morshed9"),
    ]:
        cells_g = [cell_series[g] for g in gene_set]
        lrng = np.random.default_rng(SEED + seed_off)
        sampled_panels = []
        for _ in range(200):
            chosen, used_s = [], set()
            for ck in cells_g:
                pl = [idx for idx in cell_pools[ck] if idx not in used_s] or [idx for idx in range(len(shared_l2_genes)) if idx not in used_s]
                pk = int(lrng.choice(pl))
                chosen.append(pk)
                used_s.add(pk)
            sampled_panels.append(chosen)
        rows_r = []
        k_tag = f"random{len(gene_set)}"
        for c_use in c_list:
            obs_ev = _run_l2_eval([gene_pos_l2[g] for g in gene_set], c_use)
            draws_d = {k: [] for k in obs_ev}
            for chosen in sampled_panels:
                rr = _run_l2_eval(chosen, c_use)
                for k, v in rr.items():
                    draws_d[k].append(v)
            for ek, ov in obs_ev.items():
                ar = np.asarray(draws_d[ek])
                kx = int((ar >= ov).sum())
                rows_r.append({
                    "evaluation_set": ek, "n_shared_gene_pool": len(shared_l2_genes), "n_draws": 200, "C_reg": c_use,
                    f"{prefix}_l2_auc": ov, f"{k_tag}_mean": float(ar.mean()), f"{k_tag}_sd": float(ar.std(ddof=1)),
                    f"{k_tag}_median": float(np.median(ar)), f"{k_tag}_p95": float(np.quantile(ar, 0.95)),
                    f"{prefix}_percentile": float(100.0 * (ar <= ov).mean()), "k_exceed": kx, "empirical_p": (kx + 1) / 201.0,
                })
        pd.DataFrame(rows_r).to_csv(OUT / out_fname, index=False)

    # 11c. Two-endpoint reconciliation on n=145 Baylor primaries (+ WHO grade + EOR multivariable model!)
    y_grade_145 = p_clin["y"].to_numpy(dtype=int)
    y_rec_145 = (p_clin["recurrence_or_primary_tumour_id"] == "Y").astype(int).to_numpy()
    is_g1_145 = (p_clin["pathology"] == "WHO I").to_numpy()
    is_g1_gtr_145 = is_g1_145 & (p_clin["extent_of_resection"] == "GTR").to_numpy()
    eor_known = p_clin["extent_of_resection"].isin(["GTR", "STR"]).to_numpy()
    require(int(eor_known.sum()) == 144, f"Expected 144 Baylor primaries with GTR/STR EOR, got {int(eor_known.sum())}")
    is_str_144 = (p_clin.loc[eor_known, "extent_of_resection"] == "STR").astype(float).to_numpy()
    y_gr_144 = y_grade_145[eor_known].astype(float)
    y_rc_144 = y_rec_145[eor_known]

    # Discovery vs Validation follow-up maturity summary
    is_disc_145 = (p_clin["set"] == "Discovery").to_numpy()
    is_val_145 = (p_clin["set"] == "Validation").to_numpy()
    disc_rec_pct = float(100.0 * y_rec_145[is_disc_145].mean())
    val_rec_pct = float(100.0 * y_rec_145[is_val_145].mean())

    W_145 = eval_W[("GSE136661", "primary")]
    npos_rec_145 = W_145 @ y_rec_145
    require(bool(np.all((npos_rec_145 > 0) & (npos_rec_145 < len(y_rec_145)))), "Degenerate recurrence draw in W_145")

    two_ep_rows, rec_boot_aucs, grade_boot_aucs = [], {}, {}
    for mod_k in rec_models:
        sv = p_clin[mod_k].to_numpy(dtype=float)
        ga = weighted_auc_batch(W_145, y_grade_145, sv)
        ra = weighted_auc_batch(W_145, y_rec_145, sv)
        grade_boot_aucs[mod_k], rec_boot_aucs[mod_k] = ga, ra
        z_sv = (sv - sv.mean()) / max(sv.std(ddof=0), 1e-12)
        b_un, se_un, p_un, _, _ = fit_logistic_multi(z_sv[:, None], y_rec_145)
        b_ad, se_ad, p_ad, _, _ = fit_logistic_multi(np.column_stack([z_sv, y_grade_145.astype(float)]), y_rec_145)
        # Joint WHO grade + EOR (STR vs GTR) adjustment on n=144 known-EOR primaries
        sv_144 = sv[eor_known]
        z_sv_144 = (sv_144 - sv_144.mean()) / max(sv_144.std(ddof=0), 1e-12)
        b_ge, se_ge, p_ge, _, _ = fit_logistic_multi(np.column_stack([z_sv_144, y_gr_144, is_str_144]), y_rc_144)

        sv_g1, yr_g1 = sv[is_g1_145], y_rec_145[is_g1_145]
        sv_gtr, yr_gtr = sv[is_g1_gtr_145], y_rec_145[is_g1_gtr_145]
        two_ep_rows.append({
            "model": mod_k, "n_primary": len(y_grade_145), "grade_events": int(y_grade_145.sum()),
            "grade_auc": float(ga[0]), "grade_auc_lo": float(np.quantile(ga[1:], 0.025)), "grade_auc_hi": float(np.quantile(ga[1:], 0.975)),
            "recurrence_events": int(y_rec_145.sum()),
            "recurrence_auc": float(ra[0]), "recurrence_auc_lo": float(np.quantile(ra[1:], 0.025)), "recurrence_auc_hi": float(np.quantile(ra[1:], 0.975)),
            "auc_drop_grade_minus_rec": float(ga[0] - ra[0]),
            "rec_unadj_or_per_sd": float(np.exp(b_un[1])), "rec_unadj_p": float(p_un[1]),
            "rec_grade_adj_or_per_sd": float(np.exp(b_ad[1])),
            "rec_grade_adj_or_lo": float(np.exp(b_ad[1] - 1.959964 * se_ad[1])),
            "rec_grade_adj_or_hi": float(np.exp(b_ad[1] + 1.959964 * se_ad[1])),
            "rec_grade_adj_p": float(p_ad[1]),
            "n_eor_known": int(eor_known.sum()),
            "rec_grade_eor_adj_or_per_sd": float(np.exp(b_ge[1])),
            "rec_grade_eor_adj_or_lo": float(np.exp(b_ge[1] - 1.959964 * se_ge[1])),
            "rec_grade_eor_adj_or_hi": float(np.exp(b_ge[1] + 1.959964 * se_ge[1])),
            "rec_grade_eor_adj_p": float(p_ge[1]),
            "eor_str_vs_gtr_or": float(np.exp(b_ge[3])), "eor_str_vs_gtr_p": float(p_ge[3]),
            "discovery_rec_pct": disc_rec_pct, "validation_rec_pct": val_rec_pct,
            "who_g1_n": int(len(yr_g1)), "who_g1_events": int(yr_g1.sum()),
            "who_g1_rec_auc": concordance(sv_g1[yr_g1 == 1], sv_g1[yr_g1 == 0]),
            "who_g1_gtr_n": int(len(yr_gtr)), "who_g1_gtr_events": int(yr_gtr.sum()),
            "who_g1_gtr_rec_auc": concordance(sv_gtr[yr_gtr == 1], sv_gtr[yr_gtr == 0]),
        })
    pd.DataFrame(two_ep_rows).to_csv(OUT / "baylor_two_endpoint_reconciliation.csv", index=False)

    two_ep_pair_rows = []
    pair_list_145 = [("Morshed11_P - Olar18", "Morshed11_P", "Olar18")]
    if has_moesm4:
        pair_list_145 += [("NatMed34 - Olar18", "NatMed34", "Olar18"), ("NatMed34 - Morshed11_P", "NatMed34", "Morshed11_P")]
    for ep_lbl, adict, y_ep in [("WHO_grade", grade_boot_aucs, y_grade_145), ("untimed_recurrence", rec_boot_aucs, y_rec_145)]:
        for lbl_c, m1, m2 in pair_list_145:
            dd = adict[m1] - adict[m2]
            obs_dd, b_dd = float(dd[0]), dd[1:]
            _, _, _, p_dl_ep, _ = delong_paired_test(y_ep, p_clin[m1].to_numpy(), p_clin[m2].to_numpy())
            se_ep = max(float(np.std(b_dd, ddof=1)), 1e-12)
            p_st_ep = float((1 + np.sum(np.abs(b_dd - obs_dd) / se_ep >= abs(obs_dd) / se_ep)) / (B + 1))
            two_ep_pair_rows.append({
                "endpoint": ep_lbl, "comparison": lbl_c, "delta_auc": obs_dd,
                "lo": float(np.quantile(b_dd, 0.025)), "hi": float(np.quantile(b_dd, 0.975)),
                "p_two_sided": p_st_ep, "p_delong": p_dl_ep,
            })
    for lbl_c, m1, m2 in pair_list_145:
        inter_dd = (rec_boot_aucs[m1] - rec_boot_aucs[m2]) - (grade_boot_aucs[m1] - grade_boot_aucs[m2])
        obs_id, b_id = float(inter_dd[0]), inter_dd[1:]
        se_id = max(float(np.std(b_id, ddof=1)), 1e-12)
        p_id = float((1 + np.sum(np.abs(b_id - obs_id) / se_id >= abs(obs_id) / se_id)) / (B + 1))
        two_ep_pair_rows.append({
            "endpoint": "interaction_rec_minus_grade", "comparison": lbl_c, "delta_auc": obs_id,
            "lo": float(np.quantile(b_id, 0.025)), "hi": float(np.quantile(b_id, 0.975)),
            "p_two_sided": p_id, "p_delong": np.nan,
        })
    # Overlap-stratified interaction_rec_minus_grade (n=84 ED4f-matched vs n=61 unmatched)
    if has_moesm4:
        int_rng = np.random.default_rng(SEED + 305)
        for st_lbl, mask_s in [("interaction_zcos_matched_n84", b13_match.to_numpy()), ("interaction_zcos_unmatched_n61", (~b13_match).to_numpy())]:
            sub_i = p_clin.loc[mask_s]
            yg_s = sub_i["y"].to_numpy(int)
            yr_s = (sub_i["recurrence_or_primary_tumour_id"] == "Y").astype(int).to_numpy()
            # Ordinary resamples guarding non-degenerate both endpoints
            W_s_list = []
            while len(W_s_list) < B:
                draw_w = int_rng.multinomial(len(yg_s), np.full(len(yg_s), 1.0 / len(yg_s)), B)
                ok_m = ((draw_w @ yg_s) > 0) & ((draw_w @ (1 - yg_s)) > 0) & ((draw_w @ yr_s) > 0) & ((draw_w @ (1 - yr_s)) > 0)
                W_s_list.extend(draw_w[ok_m])
            W_s = np.vstack([np.ones(len(yg_s), int), np.asarray(W_s_list[:B])])
            for lbl_c, m1, m2 in [("NatMed34 - Morshed11_P", "NatMed34", "Morshed11_P"), ("Morshed11_P - Olar18", "Morshed11_P", "Olar18")]:
                g1, g2 = weighted_auc_batch(W_s, yg_s, sub_i[m1].to_numpy()), weighted_auc_batch(W_s, yg_s, sub_i[m2].to_numpy())
                r1, r2 = weighted_auc_batch(W_s, yr_s, sub_i[m1].to_numpy()), weighted_auc_batch(W_s, yr_s, sub_i[m2].to_numpy())
                idd = (r1 - r2) - (g1 - g2)
                o_i, b_i = float(idd[0]), idd[1:]
                se_i = max(float(np.std(b_i, ddof=1)), 1e-12)
                p_i = float((1 + np.sum(np.abs(b_i - o_i) / se_i >= abs(o_i) / se_i)) / (B + 1))
                two_ep_pair_rows.append({
                    "endpoint": st_lbl, "comparison": lbl_c, "delta_auc": o_i,
                    "lo": float(np.quantile(b_i, 0.025)), "hi": float(np.quantile(b_i, 0.975)),
                    "p_two_sided": p_i, "p_delong": np.nan,
                })
    pd.DataFrame(two_ep_pair_rows).to_csv(OUT / "baylor_two_endpoint_paired_delta.csv", index=False)

    # 11d. Same-rule Layer-2 comparison (both fixed C=0.3 AND per-panel CV-optimal C, plus Olar8_undisc)
    same_rule_rows = []
    for co_s, sub_s, fr_s in eval_sets:
        ys = fr_s["y"].to_numpy(dtype=int)
        Ws = eval_W[(co_s, sub_s)]
        for c_mode, suffix in [("fixed_C0.3", ""), ("per_panel_cv_optimal_C", "_optC")]:
            a_o18 = weighted_auc_batch(Ws, ys, fr_s["Olar18_L2" + suffix].to_numpy())
            a_o10 = weighted_auc_batch(Ws, ys, fr_s["Olar10_L2" + suffix].to_numpy())
            a_o8 = weighted_auc_batch(Ws, ys, fr_s["Olar8_undisc_L2" + suffix].to_numpy())
            a_m9 = weighted_auc_batch(Ws, ys, fr_s["Morshed9_L2" + suffix].to_numpy())
            d_m9_o18 = a_m9 - a_o18
            d_o18_o10 = a_o18 - a_o10
            d_m9_o10 = a_m9 - a_o10

            _, _, _, p_dl_m9_o18, _ = delong_paired_test(ys, fr_s["Morshed9_L2" + suffix].to_numpy(), fr_s["Olar18_L2" + suffix].to_numpy())
            _, _, _, p_dl_o18_o10, _ = delong_paired_test(ys, fr_s["Olar18_L2" + suffix].to_numpy(), fr_s["Olar10_L2" + suffix].to_numpy())
            _, _, _, p_dl_m9_o10, _ = delong_paired_test(ys, fr_s["Morshed9_L2" + suffix].to_numpy(), fr_s["Olar10_L2" + suffix].to_numpy())

            same_rule_rows.append({
                "cohort": co_s, "subset": sub_s, "regularization_mode": c_mode,
                "n": len(ys), "events": int(ys.sum()),
                "olar18_C": best_C if c_mode == "fixed_C0.3" else panel_best_C["Olar18_L2"],
                "olar10_C": best_C if c_mode == "fixed_C0.3" else panel_best_C["Olar10_L2"],
                "olar8_C": best_C if c_mode == "fixed_C0.3" else panel_best_C["Olar8_undisc_L2"],
                "morshed9_C": best_C if c_mode == "fixed_C0.3" else panel_best_C["Morshed9_L2"],
                "olar18_l2_auc": float(a_o18[0]), "olar18_l2_lo": float(np.quantile(a_o18[1:], 0.025)), "olar18_l2_hi": float(np.quantile(a_o18[1:], 0.975)),
                "olar10_l2_auc": float(a_o10[0]), "olar10_l2_lo": float(np.quantile(a_o10[1:], 0.025)), "olar10_l2_hi": float(np.quantile(a_o10[1:], 0.975)),
                "olar8_undisc_l2_auc": float(a_o8[0]), "olar8_undisc_l2_lo": float(np.quantile(a_o8[1:], 0.025)), "olar8_undisc_l2_hi": float(np.quantile(a_o8[1:], 0.975)),
                "morshed9_l2_auc": float(a_m9[0]), "morshed9_l2_lo": float(np.quantile(a_m9[1:], 0.025)), "morshed9_l2_hi": float(np.quantile(a_m9[1:], 0.975)),
                "delta_morshed9_minus_olar18_l2": float(d_m9_o18[0]),
                "delta_morshed9_minus_olar18_lo": float(np.quantile(d_m9_o18[1:], 0.025)),
                "delta_morshed9_minus_olar18_hi": float(np.quantile(d_m9_o18[1:], 0.975)),
                "p_morshed9_minus_olar18": p_dl_m9_o18,
                "delta_olar18_minus_olar10_l2": float(d_o18_o10[0]),
                "delta_olar18_minus_olar10_lo": float(np.quantile(d_o18_o10[1:], 0.025)),
                "delta_olar18_minus_olar10_hi": float(np.quantile(d_o18_o10[1:], 0.975)),
                "p_olar18_minus_olar10": p_dl_o18_o10,
                "delta_morshed9_minus_olar10_l2": float(d_m9_o10[0]),
                "delta_morshed9_minus_olar10_lo": float(np.quantile(d_m9_o10[1:], 0.025)),
                "delta_morshed9_minus_olar10_hi": float(np.quantile(d_m9_o10[1:], 0.975)),
                "p_morshed9_minus_olar10": p_dl_m9_o10,
            })
    pd.DataFrame(same_rule_rows).to_csv(OUT / "same_rule_l2_comparison.csv", index=False)

    # Overlap-stratified delta, single-model matched-vs-unmatched differences, and DD (when MOESM4 present)
    if has_moesm4:
        ov_dd_rng = np.random.default_rng(SEED + 205)
        ov_dd_rows = []
        ov_splits = [
            ("Baylor_primary_zcos85", b13_prim[b13_match], b13_prim[~b13_match]),
            ("UCSF_zcos85", u18[(u18["zcos_33g"] > 0.85) & (u18["zcos_site"] == "UCSF")], u18[~((u18["zcos_33g"] > 0.85) & (u18["zcos_site"] == "UCSF"))]),
        ]
        if has_ed3:
            ov_splits.append(("UCSF_ED3_ID", u18[u18["ed3_exact_match"]], u18[~u18["ed3_exact_match"]]))
        for grp_lbl, df_m, df_u in ov_splits:
            ym, yu = df_m["y"].to_numpy(int), df_u["y"].to_numpy(int)
            pm_i, nm_i = np.where(ym == 1)[0], np.where(ym == 0)[0]
            pu_i, nu_i = np.where(yu == 1)[0], np.where(yu == 0)[0]
            bm_idx = np.hstack([ov_dd_rng.choice(pm_i, (B, len(pm_i)), replace=True), ov_dd_rng.choice(nm_i, (B, len(nm_i)), replace=True)])
            bu_idx = np.hstack([ov_dd_rng.choice(pu_i, (B, len(pu_i)), replace=True), ov_dd_rng.choice(nu_i, (B, len(nu_i)), replace=True)])

            # Single-model matched vs unmatched decomposition first
            for mod_s in ("Olar18", "Morshed11_P", "NatMed34"):
                sm, su = df_m[mod_s].to_numpy(), df_u[mod_s].to_numpy()
                am0, au0 = concordance(sm[ym == 1], sm[ym == 0]), concordance(su[yu == 1], su[yu == 0])
                am_b = np.array([concordance(sm[im[:len(pm_i)]], sm[im[len(pm_i):]]) for im in bm_idx])
                au_b = np.array([concordance(su[iu[:len(pu_i)]], su[iu[len(pu_i):]]) for iu in bu_idx])
                diff_b = am_b - au_b
                obs_df = am0 - au0
                se_df = max(float(np.std(diff_b, ddof=1)), 1e-12)
                p_df = float((1 + np.sum(np.abs(diff_b - obs_df) / se_df >= abs(obs_df) / se_df)) / (B + 1))
                ov_dd_rows.append({
                    "stratum_split": grp_lbl, "analysis_type": "single_model_matched_vs_unmatched", "comparison": mod_s,
                    "n_matched": len(ym), "events_matched": int(ym.sum()),
                    "delta_matched": am0, "delta_matched_lo": float(np.quantile(am_b, 0.025)), "delta_matched_hi": float(np.quantile(am_b, 0.975)),
                    "n_unmatched": len(yu), "events_unmatched": int(yu.sum()),
                    "delta_unmatched": au0, "delta_unmatched_lo": float(np.quantile(au_b, 0.025)), "delta_unmatched_hi": float(np.quantile(au_b, 0.975)),
                    "dd_matched_minus_unmatched": obs_df, "dd_lo": float(np.quantile(diff_b, 0.025)), "dd_hi": float(np.quantile(diff_b, 0.975)),
                    "dd_p_two_sided": p_df,
                })

            for comp_lbl, m1, m2 in [("Morshed11_P - Olar18", "Morshed11_P", "Olar18"), ("NatMed34 - Olar18", "NatMed34", "Olar18")]:
                s1m, s2m = df_m[m1].to_numpy(), df_m[m2].to_numpy()
                s1u, s2u = df_u[m1].to_numpy(), df_u[m2].to_numpy()
                obs_dm = concordance(s1m[ym == 1], s1m[ym == 0]) - concordance(s2m[ym == 1], s2m[ym == 0])
                obs_du = concordance(s1u[yu == 1], s1u[yu == 0]) - concordance(s2u[yu == 1], s2u[yu == 0])
                obs_dd = obs_dm - obs_du
                dm_b = np.array([concordance(s1m[im[:len(pm_i)]], s1m[im[len(pm_i):]]) - concordance(s2m[im[:len(pm_i)]], s2m[im[len(pm_i):]]) for im in bm_idx])
                du_b = np.array([concordance(s1u[iu[:len(pu_i)]], s1u[iu[len(pu_i):]]) - concordance(s2u[iu[:len(pu_i)]], s2u[iu[len(pu_i):]]) for iu in bu_idx])
                dd_b = dm_b - du_b
                se_dd = max(float(np.std(dd_b, ddof=1)), 1e-12)
                p_dd = float((1 + np.sum(np.abs(dd_b - obs_dd) / se_dd >= abs(obs_dd) / se_dd)) / (B + 1))
                ov_dd_rows.append({
                    "stratum_split": grp_lbl, "analysis_type": "paired_difference_in_differences", "comparison": comp_lbl,
                    "n_matched": len(ym), "events_matched": int(ym.sum()),
                    "delta_matched": obs_dm, "delta_matched_lo": float(np.quantile(dm_b, 0.025)), "delta_matched_hi": float(np.quantile(dm_b, 0.975)),
                    "n_unmatched": len(yu), "events_unmatched": int(yu.sum()),
                    "delta_unmatched": obs_du, "delta_unmatched_lo": float(np.quantile(du_b, 0.025)), "delta_unmatched_hi": float(np.quantile(du_b, 0.975)),
                    "dd_matched_minus_unmatched": obs_dd, "dd_lo": float(np.quantile(dd_b, 0.025)), "dd_hi": float(np.quantile(dd_b, 0.975)),
                    "dd_p_two_sided": p_dd,
                })
        pd.DataFrame(ov_dd_rows).to_csv(OUT / "overlap_stratified_delta.csv", index=False)

    # 11e. Fixed-reference calibration 95% CIs (explicitly reporting n_valid_slopes, pct_slopes_separated, AND Firth penalized slope!)
    cf_ci_rng = np.random.default_rng(SEED + 206)
    rec_pat_clusters = (
        patel_13.loc[is_rec_baylor, "recurrence_or_primary_tumour_id"]
        .astype(str).str.strip().str.strip("*").str.upper().to_numpy()
    )
    uniq_rec_pats = sorted(set(rec_pat_clusters))
    require(len(uniq_rec_pats) == 9, f"Expected 9 unique recurrent patients, got {len(uniq_rec_pats)}")
    cf_ci_rows = []
    for t_id, tr_lbl, te_lbl, t_desc, X_tr, y_tr, X_te, y_te in cf_transfers:
        common_g = X_tr.columns.intersection(X_te.columns)
        X_tr_c, X_te_c = X_tr[common_g], X_te[common_g]
        mu_tr, sd_tr = X_tr_c.mean(), X_tr_c.std(ddof=0)
        Z_tr = (X_tr_c - mu_tr) / sd_tr
        Z_te_within = (X_te_c - X_te_c.mean()) / X_te_c.std(ddof=0)
        Z_te_fixed = (X_te_c - mu_tr) / sd_tr
        is_rec_test = (te_lbl == "GSE136661_recurrence")

        boot_modes = [("specimen_bootstrap", None)]
        if is_rec_test:
            boot_modes.append(("patient_cluster_9_bootstrap", rec_pat_clusters))

        for m_k in ("Olar18", "Morshed11_P"):
            up_g, dn_g = GROUPS[m_k]
            s_tr_cf, _ = _score_z(Z_tr, up_g, dn_g)
            beta_cf = fit_logistic_1d(s_tr_cf, y_tr)
            for norm_mode, Z_te_use in [("within_cohort_z", Z_te_within), ("fixed_ref_z", Z_te_fixed)]:
                s_te_cf, _ = _score_z(Z_te_use, up_g, dn_g)
                lp_te = beta_cf[0] + beta_cf[1] * s_te_cf
                p_te = sigmoid(lp_te)
                pt_met = _eval_cal_1d(y_te, lp_te)
                firth_pt = float(fit_firth_logistic_1d(lp_te, y_te)[1])
                for bmode, clusters in boot_modes:
                    aucs_b, oes_b, citls_b, slopes_b, firth_b, briers_b = [], [], [], [], [], []
                    for _ in range(B):
                        if clusters is None:
                            idx_b = cf_ci_rng.integers(0, len(y_te), size=len(y_te))
                        else:
                            chosen_p = cf_ci_rng.choice(uniq_rec_pats, size=len(uniq_rec_pats), replace=True)
                            idx_b = np.concatenate([np.where(clusters == cp)[0] for cp in chosen_p])
                        yb = y_te[idx_b]
                        if yb.sum() == 0 or yb.sum() == len(yb):
                            continue
                        lpb = lp_te[idx_b]
                        pb = p_te[idx_b]
                        aucs_b.append(concordance(lpb[yb == 1], lpb[yb == 0]))
                        oes_b.append(float(yb.sum() / pb.sum()))
                        av = 0.0
                        for _ in range(15):
                            qv = sigmoid(lpb + av)
                            st = (yb.sum() - qv.sum()) / max(float((qv * (1.0 - qv)).sum()), 1e-12)
                            av += st
                            if abs(st) < 1e-8:
                                break
                        citls_b.append(av)
                        briers_b.append(float(np.mean((yb - pb) ** 2)))
                        slv = float(fit_logistic_1d(lpb, yb)[1])
                        if np.isfinite(slv) and abs(slv) < 20.0:
                            slopes_b.append(slv)
                        firth_b.append(float(fit_firth_logistic_1d(lpb, yb)[1]))
                    n_val = len(aucs_b)
                    n_sl = len(slopes_b)
                    pct_sep = 100.0 * (n_val - n_sl) / max(n_val, 1)
                    cf_ci_rows.append({
                        "transfer_id": t_id, "model": m_k, "normalization": norm_mode, "ci_method": bmode,
                        "n_valid_resamples": n_val, "n_valid_slopes": n_sl, "pct_slopes_separated": pct_sep,
                        "auc": pt_met["auc"], "auc_lo": float(np.quantile(aucs_b, 0.025)), "auc_hi": float(np.quantile(aucs_b, 0.975)),
                        "oe": pt_met["oe"], "oe_lo": float(np.quantile(oes_b, 0.025)), "oe_hi": float(np.quantile(oes_b, 0.975)),
                        "citl": pt_met["citl"], "citl_lo": float(np.quantile(citls_b, 0.025)), "citl_hi": float(np.quantile(citls_b, 0.975)),
                        "slope": pt_met["slope"],
                        "slope_lo": float(np.quantile(slopes_b, 0.025)) if slopes_b else np.nan,
                        "slope_hi": float(np.quantile(slopes_b, 0.975)) if slopes_b else np.nan,
                        "firth_slope": firth_pt,
                        "firth_slope_lo": float(np.quantile(firth_b, 0.025)),
                        "firth_slope_hi": float(np.quantile(firth_b, 0.975)),
                        "brier": pt_met["brier"], "brier_lo": float(np.quantile(briers_b, 0.025)), "brier_hi": float(np.quantile(briers_b, 0.975)),
                    })
    pd.DataFrame(cf_ci_rows).to_csv(OUT / "fixed_reference_calibration_ci.csv", index=False)

    # 12. Summary printout
    inv = pd.read_csv(DATA / "inventory.csv")
    mc = pd.read_csv(DATA / "model_counts.csv")
    n_g189_ov = int(g189["in_GSE136661_by_title"].astype(str).str.lower().eq("true").sum())
    prim_mc = mc[mc["entry_category"].str.contains("primary", case=False)]
    mode_tag = "FULL" if (has_moesm4 and has_choudhury) else "LINK-ONLY"
    print(f"\n=== MeningiomaRiskBench v1.0.0 ({mode_tag} MODE) COMPLETE ===")
    print(f"Gene counts in GSE136661: Olar18={cohort_gene_counts[('GSE136661','Olar18')]}, Morshed11_P={cohort_gene_counts[('GSE136661','Morshed11_P')]}")
    print(f"Gene counts in GSE183653: Olar18={cohort_gene_counts[('GSE183653','Olar18')]}, Morshed11_P={cohort_gene_counts[('GSE183653','Morshed11_P')]}")
    print(f"Per-panel CV-optimal C: {panel_best_C}")
    print(
        f"Inventory: {len(inv)} rows ({inv['n_accessions'].sum()} accessions) | upper={inv['n_upper'].sum()} | "
        f"dedup_within_family={inv['n_dedup'].sum()} | dedup_cross_study={inv['n_dedup'].sum() - n_g189_ov} | "
        f"geo_grade_raw={inv['geo_verified_grade_n'].sum()} | geo_grade_dedup={inv['geo_verified_grade_n'].sum() - n_g189_ov}"
    )
    print(
        f"Models: {len(mc)} entries ({len(prim_mc)} primary, {(prim_mc['is_expression_primary']=='Y').sum()} expression primary) | "
        f"strict features Y={(prim_mc['feature_list_public']=='Y').sum()}/{len(prim_mc)} | "
        f"source code Y={(prim_mc['source_code_public']=='Y').sum()}/{len(prim_mc)} | "
        f"container Y={(prim_mc['executable_artifact_public']=='Y').sum()}/{len(prim_mc)}"
    )
    gm = pd.DataFrame(summary)
    print("\nPrimary grade_metrics summary:")
    print(gm[gm["model"] != "Morshed11_C"][["cohort", "subset", "model", "n", "high_grade", "auc", "oe", "citl", "slope", "brier"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
