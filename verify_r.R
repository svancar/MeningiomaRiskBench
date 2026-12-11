# verify_r.R (MeningiomaRiskBench — GigaScience release v1.0.0)
# Pure Base-R independent verification (zero external CRAN/Bioconductor packages).
# Supports BOTH full mode (Zone A + Zone B upstream publisher tables) and
# GigaDB link-only mode (Zone A only, gracefully skipping Zone-B-dependent checks
# and exiting 0 when Zone B files are absent).

args <- commandArgs(FALSE)
script <- sub("^--file=", "", grep("^--file=", args, value = TRUE)[1])
base <- if (is.na(script) || !nzchar(script)) getwd() else dirname(normalizePath(script))
out <- file.path(base, "results")
dir.create(out, showWarnings = FALSE, recursive = TRUE)

alias_map <- c(
  "CDC50B"      = "TMEM30B",
  "CYR61"       = "CCN1",
  "RP11-54O7.3" = "LINC02593"
)

ref_path   <- file.path(base, "input", "ed4f_reference.csv")
fb_path    <- file.path(base, "input", "fig1_score_reference.csv")
lbl_path   <- file.path(base, "input", "labels", "GSE183653_choudhury_labels.tsv")
has_natmed <- file.exists(ref_path) && file.exists(fb_path)
has_ucsf_lbl <- file.exists(lbl_path)
mode_str <- if (has_natmed && has_ucsf_lbl) "FULL MODE" else "LINK-ONLY MODE"

scores   <- read.csv(file.path(out, "specimen_scores.csv"), stringsAsFactors = FALSE)
clinical <- read.delim(file.path(base, "input", "clinical", "clinical_master.tsv"), row.names = NULL, stringsAsFactors = FALSE)
patel    <- read.csv(file.path(base, "input", "patel_s1_linkage.csv"), stringsAsFactors = FALSE)
w_static <- read.csv(file.path(base, "input", "natmed34_reconstructed_weights.csv"), row.names = 1, stringsAsFactors = FALSE)

# Verify Zone-A clinical_master.tsv does not mirror restricted Choudhury labels
stopifnot(all(is.na(clinical$choudhury_class) | clinical$choudhury_class == "" | clinical$choudhury_class == "NA"))

parts <- list(
  Olar18      = list(c("RUNDC3B","ANGPT2","PHLDA2","CAV2","EDNRA","SCG2"),
                     c("FMO2","MLPH","RHOBTB3","LAMP5")),
  Morshed11_P = list(c("CDK6","CDKN2C","CKS2","KIF20A","PGK1","TAGLN"),
                     c("ARID1B","ESR1","LINC02593","PGR","TMEM30B")),
  Morshed11_C = list(c("CDK6","CDKN2C","CKS2","KIF20A","PGK1","TAGLN"),
                     c("ESR1","PGR"))
)
olar10_pub <- c(parts$Olar18[[1]], parts$Olar18[[2]])
olar8_undisc <- c("C1QA","CDKN1A","DKK3","EXT1","FGF9","SEMA3C","SLC1A3","TSPAN7")
olar18_all <- c(olar10_pub, olar8_undisc)
mor11_all  <- c(parts$Morshed11_P[[1]], parts$Morshed11_P[[2]])

# Parse PROLIF30 dynamically from input/q3_gene_sets.json using pure Base R
q3_txt <- paste(readLines(file.path(base, "input", "q3_gene_sets.json"), warn = FALSE), collapse = "\n")
m_p30 <- regexec('"PROLIF30"[[:space:]]*:[[:space:]]*\\[([^\\]]+)\\]', q3_txt, perl = TRUE)
p30_block <- regmatches(q3_txt, m_p30)[[1]][2]
prolif30_genes <- gsub('"', '', regmatches(p30_block, gregexpr('"([A-Za-z0-9_.-]+)"', p30_block, perl = TRUE))[[1]])
stopifnot(
  length(prolif30_genes) == 30,
  length(intersect(prolif30_genes, c(olar18_all, mor11_all, rownames(w_static)))) == 0
)

aux_rows <- list()
add_aux <- function(grp, ctype, met, r_val, py_val, tol = 1e-6) {
  diff_v <- abs(as.numeric(r_val) - as.numeric(py_val))
  if (is.na(diff_v) || diff_v >= tol) {
    stop(sprintf("MISMATCH in %s/%s: R=%.10f vs Py=%.10f (diff=%.3e >= %.1e)",
                 grp, met, as.numeric(r_val), as.numeric(py_val), diff_v, tol))
  }
  aux_rows[[length(aux_rows) + 1]] <<- data.frame(
    check_group = grp,
    check_type = ctype,
    metric = met,
    R_value = as.numeric(r_val),
    Python_value = as.numeric(py_val),
    absolute_difference = diff_v,
    stringsAsFactors = FALSE
  )
}

# 1. Dynamic ridge & OLS reconstruction of NatMed34 weights when Zone-B files exist
w <- NULL
ref <- NULL
fallback <- NULL
if (has_natmed) {
  ref      <- read.csv(ref_path, stringsAsFactors = FALSE)
  fallback <- read.csv(fb_path, stringsAsFactors = FALSE)
  nat_genes <- rownames(w_static)
  comp <- fallback[complete.cases(fallback[, c(nat_genes, "RISK.SCORE")]), ]
  stopifnot(nrow(comp) == 1120)
  X_disc <- as.matrix(comp[, nat_genes])
  y_disc <- as.numeric(comp$RISK.SCORE)
  mu_d <- colMeans(X_disc)
  sd_d <- apply(X_disc, 2, sd) * sqrt((nrow(X_disc) - 1) / nrow(X_disc))
  Z_disc <- sweep(sweep(X_disc, 2, mu_d, "-"), 2, sd_d, "/")
  w_r <- solve(crossprod(Z_disc) + diag(10.0, ncol(Z_disc)), crossprod(Z_disc, y_disc - mean(y_disc)))[, 1]
  int_r <- mean(y_disc)
  w <- data.frame(
    mean = mu_d,
    sd = sd_d,
    weight_on_z = w_r,
    intercept = rep(int_r, length(nat_genes)),
    row.names = nat_genes
  )
  stopifnot(max(abs(w$weight_on_z - w_static$weight_on_z)) < 1e-5)

  lin_in <- int_r + as.numeric(Z_disc %*% w_r)
  r2_in_r <- 1 - sum((y_disc - lin_in)^2) / sum((y_disc - mean(y_disc))^2)
  rho_in_r <- cor(y_disc, lin_in, method = "spearman")
  w_ols_r <- solve(crossprod(Z_disc), crossprod(Z_disc, y_disc - mean(y_disc)))[, 1]
  lin_ols <- int_r + as.numeric(Z_disc %*% w_ols_r)
  r2_ols_r <- 1 - sum((y_disc - lin_ols)^2) / sum((y_disc - mean(y_disc))^2)
  fid_py <- read.csv(file.path(out, "score_fidelity.csv"), stringsAsFactors = FALSE)
  fid_ridge <- fid_py[fid_py$model_type == "ridge_lambda10", ]
  fid_ols   <- fid_py[fid_py$model_type == "ols_lambda0", ]
  add_aux("score_fidelity", "recomputed", "ridge_in_sample_r_squared", r2_in_r, fid_ridge$in_sample_r_squared[1])
  add_aux("score_fidelity", "recomputed", "ridge_in_sample_spearman_rho", rho_in_r, fid_ridge$in_sample_spearman_rho[1])
  add_aux("score_fidelity", "recomputed", "ols_in_sample_r_squared", r2_ols_r, fid_ols$in_sample_r_squared[1])
}

parse_json_str_array <- function(txt, key) {
  m <- regexec(paste0('"', key, '"[[:space:]]*:[[:space:]]*\\[([^\\]]+)\\]'), txt, perl = TRUE)
  blk <- regmatches(txt, m)[[1]][2]
  gsub('"', '', regmatches(blk, gregexpr('"([A-Za-z0-9_.-]+)"', blk, perl = TRUE))[[1]])
}
arm1p_ext <- parse_json_str_array(q3_txt, "chr1p_6")
arm6q_ext <- parse_json_str_array(q3_txt, "chr6q_4")
arm14q_ext <- parse_json_str_array(q3_txt, "chr14q_5")
ext_arm15 <- c(arm1p_ext, arm6q_ext, arm14q_ext)
stopifnot(length(ext_arm15) == 15, length(intersect(ext_arm15, c(olar18_all, mor11_all, rownames(w_static), prolif30_genes))) == 0)

all_tokens <- unique(c(unlist(parts), olar18_all, rownames(w_static), names(alias_map), prolif30_genes, ext_arm15,
                       "MKI67", "PGR", "LINC02593", "ARID1B", "TMEM30B", "MDM4", "USF1"))
escaped_tokens <- gsub("([.|()\\^{}+$*?\\[\\]])", "\\\\\\1", all_tokens)
gene_pattern <- paste0("^(", paste(escaped_tokens, collapse = "|"), ")\t")

load_harmonized_expr <- function(co) {
  conn <- gzfile(Sys.glob(file.path(base, "input", "expr", paste0(co, "_*.tsv.gz"))), "rt")
  raw <- readLines(conn, warn = FALSE)
  close(conn)
  x <- t(as.matrix(read.delim(
    text = paste(c(raw[1], grep(gene_pattern, raw, value = TRUE)), collapse = "\n"),
    row.names = 1, check.names = FALSE
  )))
  cn <- colnames(x)
  for (al in names(alias_map)) {
    canon <- unname(alias_map[al])
    if ((al %in% cn) && !(canon %in% cn)) {
      cn[cn == al] <- canon
    }
  }
  colnames(x) <- cn
  stopifnot(!anyDuplicated(colnames(x)))
  x
}

calc_auc <- function(y, s) {
  (sum(rank(s)[y == 1]) - sum(y) * (sum(y) + 1) / 2) / (sum(y) * sum(1 - y))
}

# Exact DeLong paired AUC difference variance & two-sided p-value (Sun & Xu 2014 / DeLong 1988)
delong_paired_r <- function(y, s1, s2) {
  pos <- which(y == 1)
  neg <- which(y == 0)
  m <- length(pos); n <- length(neg)
  v_mats <- function(s) {
    sp <- s[pos]; sn <- s[neg]
    # V10[i] = mean(sp[i] > sn) + 0.5*mean(sp[i] == sn)
    cmp <- outer(sp, sn, ">") + 0.5 * outer(sp, sn, "==")
    v10 <- rowMeans(cmp)
    v01 <- colMeans(cmp)
    list(auc = mean(v10), v10 = v10, v01 = v01)
  }
  a1 <- v_mats(s1); a2 <- v_mats(s2)
  d10 <- a1$v10 - a2$v10
  d01 <- a1$v01 - a2$v01
  var_d <- var(d10) / m + var(d01) / n
  se <- sqrt(max(var_d, 0))
  delta <- a1$auc - a2$auc
  z <- if (se > 0) delta / se else 0
  p <- if (se > 0) 2 * pnorm(-abs(z)) else 1.0
  c(delta = delta, se = se, z = z, p = p)
}

z_pop <- function(v) {
  as.numeric(scale(v)) * sqrt(length(v) / (length(v) - 1))
}

calc_cal_metrics <- function(y, lp) {
  p <- plogis(lp)
  auc <- calc_auc(y, lp)
  citl  <- unname(coef(glm(y ~ 1 + offset(lp), family = binomial())))
  slope <- unname(coef(glm(y ~ lp, family = binomial()))["lp"])
  c(auc = auc, oe = sum(y) / sum(p), citl = citl, slope = slope, brier = mean((p - y)^2))
}

# Firth penalized 1-predictor logistic regression (Jeffreys invariant prior) in pure Base R
fit_firth_slope_r <- function(y, lp) {
  X <- cbind(1, lp)
  beta <- c(0.0, 1.0)
  for (it in 1:60) {
    eta <- pmin(pmax(as.numeric(X %*% beta), -25), 25)
    p <- plogis(eta)
    w_v <- pmax(p * (1 - p), 1e-12)
    I_mat <- crossprod(X, X * w_v) + diag(1e-10, 2)
    I_inv <- solve(I_mat)
    h <- rowSums((X %*% I_inv) * X) * w_v
    U <- as.numeric(crossprod(X, (y - p) + h * (0.5 - p)))
    step <- as.numeric(I_inv %*% U)
    ms <- max(abs(step))
    if (ms > 1.0) step <- step / ms
    beta <- beta + step
    if (max(abs(step)) < 1e-9) break
  }
  unname(beta[2])
}

expr_cache <- list()
for (co in unique(scores$cohort)) {
  x <- load_harmonized_expr(co)
  expr_cache[[co]] <- x
  target <- which(scores$cohort == co)
  x <- x[scores$gsm[target], , drop = FALSE]
  grade <- clinical$WHO_grade[match(rownames(x), clinical$sample_id)]
  stopifnot(all(as.integer(grade >= 2) == scores$y[target]))
  if (co == "GSE136661") {
    stopifnot(all(patel$cohort[match(rownames(x), patel$gsm)] == scores$set[target]))
  }
  if (co %in% c("GSE136661", "GSE183653")) {
    stopifnot(length(intersect(colnames(x), mor11_all)) == 11)
    stopifnot(length(intersect(colnames(x), rownames(w_static))) == 34)
  }

  z <- scale(x) * sqrt(nrow(x) / (nrow(x) - 1))
  for (sc in names(parts)) {
    g <- parts[[sc]]
    res <- rowMeans(z[, intersect(colnames(x), g[[1]]), drop = FALSE]) -
           rowMeans(z[, intersect(colnames(x), g[[2]]), drop = FALSE])
    stopifnot(max(abs(res - scores[target, sc])) < 1e-8)
    scores[target, sc] <- res
  }
  if (has_natmed) {
    used <- intersect(rownames(w), colnames(x))
    linear <- rep(0, nrow(x))
    for (g in used) {
      dist <- if (g %in% names(ref)) ref[[g]] else fallback[[g]]
      mapped <- quantile(dist, probs = (rank(x[, g]) - 0.5) / nrow(x), na.rm = TRUE, names = FALSE)
      linear <- linear + w[g, "weight_on_z"] * (mapped - w[g, "mean"]) / w[g, "sd"]
    }
    linear <- w$intercept[1] + linear * sum(abs(w$weight_on_z)) / sum(abs(w[used, "weight_on_z"]))
    stopifnot(max(abs(linear - scores$NatMed34[target])) < 1e-6)
    scores$NatMed34[target] <- linear
  }
}

# Primary core verification (60 checks in full mode, 45 in link-only mode)
metrics <- read.csv(file.path(out, "grade_metrics.csv"), stringsAsFactors = FALSE)
if (!has_natmed) metrics <- metrics[metrics$model != "NatMed34", ]
train <- subset(scores, cohort == "GSE16581")
checks <- list()
for (i in seq_len(nrow(metrics))) {
  row <- metrics[i, ]
  test <- scores[scores$cohort == row$cohort, ]
  if (row$subset == "primary") test <- test[test$set != "Recurrence", ]
  fit <- glm(reformulate(row$model, "y"), data = train, family = binomial())
  lp  <- as.numeric(predict(fit, newdata = test, type = "link"))
  est <- calc_cal_metrics(test$y, lp)
  for (nm in names(est)) {
    checks[[length(checks) + 1]] <- data.frame(
      cohort = row$cohort,
      subset = row$subset,
      model = row$model,
      metric = nm,
      R_value = unname(est[nm]),
      Python_value = row[[nm]],
      stringsAsFactors = FALSE
    )
  }
}
checks <- do.call(rbind, checks)
checks$absolute_difference <- abs(checks$R_value - checks$Python_value)
write.csv(checks, file.path(out, "R_verification.csv"), row.names = FALSE)
expected_primary <- if (has_natmed) 60L else 45L
stopifnot(nrow(checks) == expected_primary, all(checks$absolute_difference < 1e-6))

# Helper for clean Layer-2 ridge logistic refit (excluding 4 GSE43290 normal meninges PRIOR to z-scoring)
expr_cache[["GSE43290"]] <- load_harmonized_expr("GSE43290")
fit_l2_panel_r <- function(gene_vec, C_val = 0.3) {
  blks <- list()
  for (co in c("GSE16581", "GSE43290", "GSE136661", "GSE183653")) {
    xm <- expr_cache[[co]][, gene_vec, drop = FALSE]
    gr <- clinical$WHO_grade[match(rownames(xm), clinical$sample_id)]
    keep_idx <- !is.na(gr)
    xm <- xm[keep_idx, , drop = FALSE]
    zm <- scale(xm) * sqrt(nrow(xm) / (nrow(xm) - 1))
    df_b <- as.data.frame(zm)
    df_b$y <- as.integer(gr[keep_idx] >= 2)
    df_b$cohort <- co
    df_b$gsm <- rownames(xm)
    blks[[co]] <- df_b
  }
  des <- do.call(rbind, blks)
  dev_df <- des[des$cohort %in% c("GSE16581", "GSE43290"), ]
  mu_v <- colMeans(dev_df[, gene_vec, drop = FALSE])
  sd_v <- apply(dev_df[, gene_vec, drop = FALSE], 2, sd) * sqrt((nrow(dev_df) - 1) / nrow(dev_df))
  X_all <- sweep(sweep(as.matrix(des[, gene_vec, drop = FALSE]), 2, mu_v, "-"), 2, sd_v, "/")
  X_dev <- cbind(1, X_all[des$cohort %in% c("GSE16581", "GSE43290"), , drop = FALSE])
  beta <- rep(0, ncol(X_dev))
  pen <- diag(c(0, rep(1 / C_val, length(gene_vec))))
  for (it in 1:60) {
    p_d <- plogis(as.numeric(X_dev %*% beta))
    H_d <- crossprod(X_dev, X_dev * (p_d * (1 - p_d))) + pen
    g_d <- crossprod(X_dev, dev_df$y - p_d) - pen %*% beta
    st <- solve(H_d, g_d)[, 1]
    beta <- beta + st
    if (max(abs(st)) < 1e-11) break
  }
  des$score_l2 <- beta[1] + as.numeric(X_all %*% beta[-1])
  des
}

# Verify training_side_checks.csv (FIXED: compares Base-R against Python CSV, zero self-comparison!)
tsc_py <- read.csv(file.path(out, "training_side_checks.csv"), stringsAsFactors = FALSE)
x43 <- expr_cache[["GSE43290"]]
gr43 <- clinical$WHO_grade[match(rownames(x43), clinical$sample_id)]
x43 <- x43[!is.na(gr43), , drop = FALSE]
y43 <- as.integer(gr43[!is.na(gr43)] >= 2)
z43 <- scale(x43) * sqrt(nrow(x43) / (nrow(x43) - 1))
s43_olar <- rowMeans(z43[, intersect(colnames(z43), parts$Olar18[[1]]), drop = FALSE]) -
            rowMeans(z43[, intersect(colnames(z43), parts$Olar18[[2]]), drop = FALSE])
add_aux("training_check", "recomputed", "gse16581_olar18_l1_auc",
        calc_auc(train$y, train$Olar18),
        tsc_py$auc[tsc_py$cohort == "GSE16581" & tsc_py$model == "Olar18"][1])
add_aux("training_check", "recomputed", "gse16581_morshed11_l1_auc",
        calc_auc(train$y, train$Morshed11_P),
        tsc_py$auc[tsc_py$cohort == "GSE16581" & tsc_py$model == "Morshed11_P"][1])
add_aux("training_check", "recomputed", "gse43290_olar18_l1_auc",
        calc_auc(y43, s43_olar),
        tsc_py$auc[tsc_py$cohort == "GSE43290" & tsc_py$model == "Olar18"][1])

mor_comm <- Reduce(intersect, list(mor11_all, colnames(expr_cache[["GSE16581"]]), colnames(expr_cache[["GSE43290"]])))
stopifnot(length(mor_comm) == 9)
mor_comm_up <- intersect(parts$Morshed11_P[[1]], mor_comm)
mor_comm_dn <- intersect(parts$Morshed11_P[[2]], mor_comm)
prim_gsms <- patel$gsm[patel$cohort != "Recurrence"]

for (spec_m9 in list(c("GSE136661", "all", "GSE136661_all"),
                     c("GSE136661", "primary", "GSE136661_primary"),
                     c("GSE183653", "all", "GSE183653_all"))) {
  co <- spec_m9[1]; sb <- spec_m9[2]; tag_py <- spec_m9[3]
  xm <- expr_cache[[co]]
  zm <- scale(xm) * sqrt(nrow(xm) / (nrow(xm) - 1))
  sm9 <- rowMeans(zm[, mor_comm_up, drop = FALSE]) - rowMeans(zm[, mor_comm_dn, drop = FALSE])
  sub_sc <- scores[scores$cohort == co, ]
  if (sb == "primary") sub_sc <- sub_sc[sub_sc$set != "Recurrence", ]
  add_aux("training_check", "recomputed", paste0(tag_py, "_morshed9_l1_auc"),
          calc_auc(sub_sc$y, sm9[sub_sc$gsm]),
          tsc_py$auc[tsc_py$cohort == tag_py & tsc_py$model == "Morshed9_L1"][1])
}

# Verify same_rule_l2_comparison.csv (ALL 6 rows: fixed_C0.3 + per_panel_cv_optimal_C; Olar18/Olar10/Olar8_undisc/Morshed9)
l2_py <- read.csv(file.path(out, "rederived_grade_model.csv"), stringsAsFactors = FALSE)
sr_py <- read.csv(file.path(out, "same_rule_l2_comparison.csv"), stringsAsFactors = FALSE)
l2_cache <- list()
get_l2_r <- function(key, gvec, cval) {
  ck <- paste(key, cval, sep = "_")
  if (is.null(l2_cache[[ck]])) l2_cache[[ck]] <<- fit_l2_panel_r(gvec, cval)
  l2_cache[[ck]]
}
for (i in seq_len(nrow(sr_py))) {
  row <- sr_py[i, ]
  tag <- paste(row$cohort, row$subset, row$regularization_mode, sep = "_")
  eval_sub <- function(df_l2) {
    s <- df_l2[df_l2$cohort == row$cohort, ]
    if (row$subset == "primary") s <- s[s$gsm %in% prim_gsms, ]
    calc_auc(s$y, s$score_l2)
  }
  a_o18 <- eval_sub(get_l2_r("o18", olar18_all, row$olar18_C))
  a_o10 <- eval_sub(get_l2_r("o10", olar10_pub, row$olar10_C))
  a_o8  <- eval_sub(get_l2_r("o8",  olar8_undisc, row$olar8_C))
  a_m9  <- eval_sub(get_l2_r("m9",  mor_comm, row$morshed9_C))
  if (row$regularization_mode == "fixed_C0.3") {
    l2_row <- l2_py[l2_py$cohort == row$cohort & l2_py$subset == row$subset, ]
    stopifnot(abs(a_o18 - l2_row$olar18_refit_auc[1]) < 1e-6)
  }
  add_aux("same_rule_l2", "recomputed", paste0("olar18_", tag), a_o18, row$olar18_l2_auc)
  add_aux("same_rule_l2", "recomputed", paste0("olar10_", tag), a_o10, row$olar10_l2_auc)
  add_aux("same_rule_l2", "recomputed", paste0("olar8_undisc_", tag), a_o8, row$olar8_undisc_l2_auc)
  add_aux("same_rule_l2", "recomputed", paste0("morshed9_", tag), a_m9, row$morshed9_l2_auc)
}

# Verify exact DeLong SE and two-sided p-value in paired_grade_auc.csv
pg_py <- read.csv(file.path(out, "paired_grade_auc.csv"), stringsAsFactors = FALSE)
des_o18_03 <- get_l2_r("o18", olar18_all, 0.3)
for (i in seq_len(nrow(pg_py))) {
  row <- pg_py[i, ]
  pts <- strsplit(row$comparison, " - ")[[1]]
  sub_sc <- scores[scores$cohort == row$cohort, ]
  if (row$subset == "primary") sub_sc <- sub_sc[sub_sc$set != "Recurrence", ]
  get_vec <- function(mname) {
    if (mname == "Olar18_L2") {
      d <- des_o18_03[des_o18_03$cohort == row$cohort, ]
      return(d$score_l2[match(sub_sc$gsm, d$gsm)])
    }
    sub_sc[[mname]]
  }
  dl <- delong_paired_r(sub_sc$y, get_vec(pts[1]), get_vec(pts[2]))
  tag <- paste(row$cohort, row$subset, gsub(" ", "", row$comparison), sep = "_")
  add_aux("delong_paired", "recomputed", paste0("se_", tag), dl["se"], row$delong_se)
  add_aux("delong_paired", "recomputed", paste0("p_", tag), dl["p"], row$p_delong)
}

# Fixed-reference counterfactual 100-check verification + Firth slope verification
get_cohort_xy <- function(lbl) {
  if (lbl == "GSE136661_primary") {
    x <- expr_cache[["GSE136661"]]
    x <- x[intersect(rownames(x), prim_gsms), , drop = FALSE]
  } else if (lbl == "GSE136661_primary_disjoint") {
    x <- expr_cache[["GSE136661"]]
    rec_rows <- patel[patel$cohort == "Recurrence", ]
    rec_pids <- toupper(gsub("^\\*+|\\*+$", "", trimws(rec_rows$recurrence_or_primary_tumour_id)))
    prim_rows <- patel[patel$cohort != "Recurrence", ]
    prim_spec <- toupper(gsub("^\\*+|\\*+$", "", trimws(prim_rows$specimen)))
    keep <- prim_rows$gsm[!(prim_spec %in% rec_pids)]
    stopifnot(length(keep) == 136)
    x <- x[intersect(rownames(x), keep), , drop = FALSE]
  } else if (lbl == "GSE136661_recurrence") {
    x <- expr_cache[["GSE136661"]]
    keep <- patel$gsm[patel$cohort == "Recurrence"]
    x <- x[intersect(rownames(x), keep), , drop = FALSE]
  } else if (lbl == "GSE43290") {
    x <- expr_cache[["GSE43290"]]
    gr <- clinical$WHO_grade[match(rownames(x), clinical$sample_id)]
    x <- x[!is.na(gr), , drop = FALSE]
  } else {
    x <- expr_cache[[lbl]]
  }
  gr <- clinical$WHO_grade[match(rownames(x), clinical$sample_id)]
  list(x = x, y = as.integer(gr >= 2))
}

score_mat <- function(z, g) {
  rowMeans(z[, intersect(colnames(z), g[[1]]), drop = FALSE]) -
    rowMeans(z[, intersect(colnames(z), g[[2]]), drop = FALSE])
}

cf_py <- read.csv(file.path(out, "fixed_reference_calibration.csv"), stringsAsFactors = FALSE)
cf_ci_py <- read.csv(file.path(out, "fixed_reference_calibration_ci.csv"), stringsAsFactors = FALSE)
cf_checks <- list()
for (i in seq_len(nrow(cf_py))) {
  row <- cf_py[i, ]
  tr <- get_cohort_xy(row$train_cohort)
  te <- get_cohort_xy(row$test_cohort)
  common_g <- intersect(colnames(tr$x), colnames(te$x))
  Xtr <- tr$x[, common_g, drop = FALSE]
  Xte <- te$x[, common_g, drop = FALSE]
  mu_tr <- colMeans(Xtr)
  sd_tr <- apply(Xtr, 2, sd) * sqrt((nrow(Xtr) - 1) / nrow(Xtr))
  Ztr <- sweep(sweep(Xtr, 2, mu_tr, "-"), 2, sd_tr, "/")
  if (row$normalization == "within_cohort_z") {
    mu_te <- colMeans(Xte)
    sd_te <- apply(Xte, 2, sd) * sqrt((nrow(Xte) - 1) / nrow(Xte))
    Zte <- sweep(sweep(Xte, 2, mu_te, "-"), 2, sd_te, "/")
  } else {
    Zte <- sweep(sweep(Xte, 2, mu_tr, "-"), 2, sd_tr, "/")
  }
  s_tr <- score_mat(Ztr, parts[[row$model]])
  s_te <- score_mat(Zte, parts[[row$model]])
  fit <- glm(tr$y ~ s_tr, family = binomial())
  b <- coef(fit)
  lp <- as.numeric(b[1] + b[2] * s_te)
  est <- calc_cal_metrics(te$y, lp)
  for (nm in names(est)) {
    cf_checks[[length(cf_checks) + 1]] <- data.frame(
      transfer_id = row$transfer_id,
      model = row$model,
      normalization = row$normalization,
      metric = nm,
      R_value = unname(est[nm]),
      Python_value = row[[nm]],
      stringsAsFactors = FALSE
    )
  }
  # Independently verify Firth penalized calibration slope on the primary counterfactual rows
  if (row$transfer_id %in% c("same_assay_baylor_prim_disjoint_to_rec", "cross_unit_baylor_to_ucsf") && row$model == "Morshed11_P") {
    f_r <- fit_firth_slope_r(te$y, lp)
    ci_row <- cf_ci_py[cf_ci_py$transfer_id == row$transfer_id & cf_ci_py$model == row$model &
                       cf_ci_py$normalization == row$normalization & cf_ci_py$ci_method == "specimen_bootstrap", ]
    add_aux("firth_slope", "recomputed", paste0(row$transfer_id, "_", row$normalization), f_r, ci_row$firth_slope[1], tol = 1e-4)
  }
}
cf_checks <- do.call(rbind, cf_checks)
cf_checks$absolute_difference <- abs(cf_checks$R_value - cf_checks$Python_value)
write.csv(cf_checks, file.path(out, "R_fixed_ref_verification.csv"), row.names = FALSE)
stopifnot(nrow(cf_checks) == 100, all(cf_checks$absolute_difference < 1e-6))

# Verify clean 0-overlap PROLIF30 standalone AUCs, residualised AUCs, prolif-adj ORs, nested LRT, and residualised delta-AUC
pc_py <- read.csv(file.path(out, "proliferation_controls.csv"), stringsAsFactors = FALSE)
prd_py <- read.csv(file.path(out, "proliferation_residualized_delta.csv"), stringsAsFactors = FALSE)
for (sp in list(c("GSE136661", "all"), c("GSE136661", "primary"), c("GSE183653", "all"))) {
  co <- sp[1]; sb <- sp[2]
  sub_sc <- scores[scores$cohort == co, ]
  if (sb == "primary") sub_sc <- sub_sc[sub_sc$set != "Recurrence", ]
  xp <- expr_cache[[co]][sub_sc$gsm, prolif30_genes, drop = FALSE]
  zp <- scale(xp) * sqrt(nrow(xp) / (nrow(xp) - 1))
  sp30 <- rowMeans(zp)
  y_v <- sub_sc$y
  ap30 <- calc_auc(y_v, sp30)
  ref_p30_m <- pc_py[pc_py$cohort == co & pc_py$subset == sb & pc_py$prolif_control == "PROLIF30" & pc_py$model == "Morshed11_P", ]
  ref_p30_o <- pc_py[pc_py$cohort == co & pc_py$subset == sb & pc_py$prolif_control == "PROLIF30" & pc_py$model == "Olar18", ]
  add_aux("proliferation_ctrl", "recomputed", paste0("prolif30_auc_", co, "_", sb), ap30, ref_p30_m$prolif_auc[1])

  r_mor <- residuals(lm(sub_sc$Morshed11_P ~ sp30))
  r_ola <- residuals(lm(sub_sc$Olar18 ~ sp30))
  auc_rmor <- calc_auc(y_v, r_mor)
  auc_rola <- calc_auc(y_v, r_ola)
  add_aux("proliferation_ctrl", "recomputed", paste0("morshed_resid_auc_", co, "_", sb), auc_rmor, ref_p30_m$residualized_auc[1])
  add_aux("proliferation_ctrl", "recomputed", paste0("olar18_resid_auc_", co, "_", sb), auc_rola, ref_p30_o$residualized_auc[1])

  fit_null <- glm(y_v ~ z_pop(sp30), family = binomial())
  fit_adj  <- glm(y_v ~ z_pop(sub_sc$Morshed11_P) + z_pop(sp30), family = binomial())
  or_adj <- unname(exp(coef(fit_adj)[2]))
  lrt_chi2 <- as.numeric(2 * (logLik(fit_adj) - logLik(fit_null)))
  add_aux("proliferation_ctrl", "recomputed", paste0("morshed_prolif_adj_or_", co, "_", sb), or_adj, ref_p30_m$prolif_adjusted_or_per_sd[1])
  add_aux("proliferation_ctrl", "recomputed", paste0("morshed_nested_lrt_", co, "_", sb), lrt_chi2, ref_p30_m$nested_lrt_chi2[1])

  ref_d <- prd_py[prd_py$cohort == co & prd_py$subset == sb & prd_py$comparison == "Morshed11_P - Olar18", ]
  add_aux("proliferation_resid_delta", "recomputed", paste0("delta_morshed_minus_olar_", co, "_", sb), auc_rmor - auc_rola, ref_d$resid_delta_auc[1])
}

# Independently verify meningioma_biology_controls.csv (MKI67-PGR, 5-gene CNV control, full-bio residualised AUC)
mb_py <- read.csv(file.path(out, "meningioma_biology_controls.csv"), stringsAsFactors = FALSE)
for (sp_bio in list(c("GSE136661", "all"), c("GSE136661", "primary"), c("GSE183653", "all"), c("GSE183653", "G2_vs_G1_excl_G3"))) {
  co <- sp_bio[1]; sb <- sp_bio[2]
  sub_sc <- scores[scores$cohort == co, ]
  if (sb == "primary") sub_sc <- sub_sc[sub_sc$set != "Recurrence", ]
  if (sb == "G2_vs_G1_excl_G3") {
    g_raw <- clinical$WHO_grade[match(sub_sc$gsm, clinical$sample_id)]
    sub_sc <- sub_sc[g_raw %in% c(1, 2), ]
  }
  x_full <- expr_cache[[co]][sub_sc$gsm, , drop = FALSE]
  z_full <- scale(x_full) * sqrt(nrow(x_full) / (nrow(x_full) - 1))
  sp30 <- rowMeans(z_full[, prolif30_genes, drop = FALSE])
  z1p_e <- rowMeans(z_full[, arm1p_ext, drop = FALSE])
  z6q_e <- rowMeans(z_full[, arm6q_ext, drop = FALSE])
  z14q_e <- rowMeans(z_full[, arm14q_ext, drop = FALSE])
  s_ext0 <- z_pop(sp30) - z_pop((z1p_e + z6q_e + z14q_e) / 3)
  fit_ext0 <- lm(sub_sc$Morshed11_P ~ sp30 + z1p_e + z6q_e + z14q_e)
  s_mp <- z_full[, "MKI67"] - z_full[, "PGR"]
  s_5g <- z_full[, "MKI67"] - rowMeans(z_full[, c("PGR", "LINC02593", "ARID1B", "TMEM30B"), drop = FALSE])
  fit_bio <- lm(sub_sc$Morshed11_P ~ sp30 + z_full[, "PGR"] + z_full[, "LINC02593"] + z_full[, "ARID1B"] + z_full[, "TMEM30B"] + z_full[, "ESR1"])
  r2_bio <- summary(fit_bio)$r.squared
  auc_res_bio <- calc_auc(sub_sc$y, residuals(fit_bio))
  brow <- mb_py[mb_py$cohort == co & mb_py$subset == sb, ]
  add_aux("meningioma_biology", "recomputed", paste0("ext0ov_prolif30_arm_", co, "_", sb), calc_auc(sub_sc$y, s_ext0), brow$ext0ov_prolif30_arm_auc[1])
  add_aux("meningioma_biology", "recomputed", paste0("resid_ext0ov_auc_", co, "_", sb), calc_auc(sub_sc$y, residuals(fit_ext0)), brow$morshed_resid_ext0ov_auc[1])
  add_aux("meningioma_biology", "recomputed", paste0("mki67_minus_pgr_", co, "_", sb), calc_auc(sub_sc$y, s_mp), brow$mki67_minus_pgr_auc[1])
  add_aux("meningioma_biology", "recomputed", paste0("classic_5g_", co, "_", sb), calc_auc(sub_sc$y, s_5g), brow$classic_5g_mki67_pgr_1p6q14q_auc[1])
  add_aux("meningioma_biology", "recomputed", paste0("r2_full_bio_", co, "_", sb), r2_bio, brow$r2_morshed_by_prolif30_plus_pgr_1p6q14q[1])
  add_aux("meningioma_biology", "recomputed", paste0("resid_full_bio_auc_", co, "_", sb), auc_res_bio, brow$morshed_resid_full_bio_auc[1])
}

# Independently recompute n=145 Baylor primary two-endpoint reconciliation (incl. WHO grade + EOR joint model!)
b2e_py <- read.csv(file.path(out, "baylor_two_endpoint_reconciliation.csv"), stringsAsFactors = FALSE)
b2d_py <- read.csv(file.path(out, "baylor_two_endpoint_paired_delta.csv"), stringsAsFactors = FALSE)
b_prim <- scores[scores$cohort == "GSE136661" & scores$set != "Recurrence", ]
y_gr145 <- b_prim$y
y_rc145 <- as.integer(patel$recurrence_or_primary_tumour_id[match(b_prim$gsm, patel$gsm)] == "Y")
eor_raw <- toupper(trimws(patel$extent_of_resection[match(b_prim$gsm, patel$gsm)]))
eor_ok <- eor_raw %in% c("GTR", "STR")
stopifnot(sum(eor_ok) == 144)
eor_str <- as.integer(eor_raw[eor_ok] == "STR")

b2e_models <- if (has_natmed) c("Olar18", "Morshed11_P", "NatMed34") else c("Olar18", "Morshed11_P")
ga_r <- numeric(0); ra_r <- numeric(0)
for (mk in b2e_models) {
  sv <- b_prim[[mk]]
  ga_r[mk] <- calc_auc(y_gr145, sv)
  ra_r[mk] <- calc_auc(y_rc145, sv)
  fit_g <- glm(y_rc145 ~ z_pop(sv) + y_gr145, family = binomial())
  or_g <- unname(exp(coef(fit_g)[2]))
  fit_ge <- glm(y_rc145[eor_ok] ~ z_pop(sv[eor_ok]) + y_gr145[eor_ok] + eor_str, family = binomial())
  or_ge <- unname(exp(coef(fit_ge)[2]))
  rrow <- b2e_py[b2e_py$model == mk, ]
  add_aux("baylor_two_endpoint", "recomputed", paste0("grade_auc_", mk), ga_r[mk], rrow$grade_auc[1])
  add_aux("baylor_two_endpoint", "recomputed", paste0("rec_auc_", mk), ra_r[mk], rrow$recurrence_auc[1])
  add_aux("baylor_two_endpoint", "recomputed", paste0("rec_grade_adj_or_", mk), or_g, rrow$rec_grade_adj_or_per_sd[1])
  add_aux("baylor_two_endpoint", "recomputed", paste0("rec_grade_eor_adj_or_", mk), or_ge, rrow$rec_grade_eor_adj_or_per_sd[1])
}
int_mo_ol <- (ra_r[["Morshed11_P"]] - ra_r[["Olar18"]]) - (ga_r[["Morshed11_P"]] - ga_r[["Olar18"]])
add_aux("baylor_interaction", "recomputed", "dd_morshed_minus_olar_rec_vs_grade", int_mo_ol,
        b2d_py$delta_auc[b2d_py$endpoint == "interaction_rec_minus_grade" & b2d_py$comparison == "Morshed11_P - Olar18"][1])
if (has_natmed) {
  int_nm_mo <- (ra_r[["NatMed34"]] - ra_r[["Morshed11_P"]]) - (ga_r[["NatMed34"]] - ga_r[["Morshed11_P"]])
  add_aux("baylor_interaction", "recomputed", "dd_natmed_minus_morshed_rec_vs_grade", int_nm_mo,
          b2d_py$delta_auc[b2d_py$endpoint == "interaction_rec_minus_grade" & b2d_py$comparison == "NatMed34 - Morshed11_P"][1])
}

# Zone-B-dependent checks: ED4f overlap forensics + overlap-stratified DD + unmatched n=61 biology
if (has_natmed) {
  genes33 <- sort(setdiff(colnames(ref), "Cohort"))
  ref_clean <- ref[complete.cases(ref[, genes33]), ]
  Zr_mat <- scale(as.matrix(ref_clean[, genes33])) * sqrt(nrow(ref_clean) / (nrow(ref_clean) - 1))
  Zr_u <- Zr_mat / sqrt(rowSums(Zr_mat^2))
  rss_py <- read.csv(file.path(out, "reference_similarity_summary.csv"), stringsAsFactors = FALSE)
  baylor_zcos_match_gsms <- character(0)
  for (co in c("GSE136661", "GSE183653")) {
    own <- ifelse(co == "GSE136661", "Baylor", "UCSF")
    Xco <- expr_cache[[co]][, genes33, drop = FALSE]
    Zco <- scale(Xco) * sqrt(nrow(Xco) / (nrow(Xco) - 1))
    Zco_u <- Zco / sqrt(rowSums(Zco^2))
    sim_z <- Zco_u %*% t(Zr_u)
    b_idx <- max.col(sim_z, ties.method = "first")
    b_r <- sim_z[cbind(seq_len(nrow(sim_z)), b_idx)]
    b_site <- ref_clean$Cohort[b_idx]
    hi <- b_r > 0.85
    n_same <- sum(hi & (b_site == own))
    n_cross <- sum(hi & (b_site != own))
    if (co == "GSE136661") baylor_zcos_match_gsms <- rownames(Xco)[hi & (b_site == own)]
    row_py <- rss_py[rss_py$cohort == co, ]
    add_aux("zcos_overlap", "recomputed", paste0(co, "_zcos_gt85_same_site"), n_same, row_py$n_zcos_gt85_same_site[1])
    add_aux("zcos_overlap", "recomputed", paste0(co, "_zcos_gt85_cross_site"), n_cross, row_py$n_zcos_gt85_cross_site[1])
    stopifnot(sum(hi) == row_py$n_zcos_gt85_all, abs(median(b_r) - row_py$median_zcos_all) < 1e-6)
  }

  ovdd_py <- read.csv(file.path(out, "overlap_stratified_delta.csv"), stringsAsFactors = FALSE)
  bm_df <- b_prim[b_prim$gsm %in% baylor_zcos_match_gsms, ]
  bu_df <- b_prim[!(b_prim$gsm %in% baylor_zcos_match_gsms), ]
  stopifnot(nrow(bm_df) == 84, nrow(bu_df) == 61)
  for (pair_c in list(c("Morshed11_P - Olar18", "Morshed11_P", "Olar18"), c("NatMed34 - Olar18", "NatMed34", "Olar18"))) {
    dm_r <- calc_auc(bm_df$y, bm_df[[pair_c[2]]]) - calc_auc(bm_df$y, bm_df[[pair_c[3]]])
    du_r <- calc_auc(bu_df$y, bu_df[[pair_c[2]]]) - calc_auc(bu_df$y, bu_df[[pair_c[3]]])
    orow <- ovdd_py[ovdd_py$stratum_split == "Baylor_primary_zcos85" &
                    ovdd_py$analysis_type == "paired_difference_in_differences" &
                    ovdd_py$comparison == pair_c[1], ]
    add_aux("overlap_stratified_dd", "recomputed", paste0("baylor_dd_", pair_c[2], "_vs_", pair_c[3]),
            dm_r - du_r, orow$dd_matched_minus_unmatched[1])
  }
  # Also verify n=61 unmatched biology residualisation
  x_u61 <- expr_cache[["GSE136661"]][bu_df$gsm, , drop = FALSE]
  z_u61 <- scale(x_u61) * sqrt(nrow(x_u61) / (nrow(x_u61) - 1))
  sp30_u61 <- rowMeans(z_u61[, prolif30_genes, drop = FALSE])
  res_p30_u61 <- calc_auc(bu_df$y, residuals(lm(bu_df$Morshed11_P ~ sp30_u61)))
  brow61 <- mb_py[mb_py$cohort == "GSE136661" & mb_py$subset == "primary_ED4f_unmatched_n61", ]
  add_aux("meningioma_biology", "recomputed", "baylor_unmatched61_resid_prolif30_auc",
          res_p30_u61, brow61$morshed_resid_prolif30_auc[1])
}

# Zone-B-dependent cross-modal MPscore & Niche verification (dynamically joined from Zone-B labels!)
if (has_ucsf_lbl) {
  ulbl <- read.delim(lbl_path, stringsAsFactors = FALSE)
  lbl_map <- setNames(ulbl$choudhury_class, ulbl$gsm)
  mp <- read.csv(file.path(base, "input", "F5_scores.csv"), stringsAsFactors = FALSE)
  stopifnot(!("choudhury_group" %in% names(mp)))
  mp$choudhury_group <- unname(lbl_map[mp$gsm])
  stopifnot(all(!is.na(mp$choudhury_group)))
  mp$hyper <- as.integer(mp$choudhury_group == "Hypermitotic")
  mp$z <- as.numeric(scale(mp$MPscore_A))
  mp$grade_f <- factor(mp$grade, levels = c(1, 2, 3))
  cm_py <- read.csv(file.path(out, "cross_modal_summary.csv"), stringsAsFactors = FALSE)
  kw_mp_r <- kruskal.test(MPscore_A ~ factor(choudhury_group), data = mp)

  f6_r <- read.csv(file.path(base, "input", "F6_scores.csv"), stringsAsFactors = FALSE)
  stopifnot(!("choudhury_group" %in% names(f6_r)))
  f6_u <- f6_r[f6_r$dataset == "GSE183653", ]
  f6_u$choudhury_group <- unname(lbl_map[f6_u$sample_id])
  stopifnot(all(!is.na(f6_u$choudhury_group)))
  f6_h <- as.integer(f6_u$choudhury_group == "Hypermitotic")
  niche_raw_auc_r <- calc_auc(f6_h, f6_u$proxy_ssgsea)
  niche_inv_auc_r <- calc_auc(f6_h, -f6_u$proxy_ssgsea)
  add_aux("cross_modal", "recomputed", "mp_kw_stat", unname(kw_mp_r$statistic), cm_py$mp_kw_stat[1])
  add_aux("cross_modal", "recomputed", "mp_hyper_auc", calc_auc(mp$hyper, mp$MPscore_A), cm_py$mp_hyper_auc_py[1])
  add_aux("cross_modal", "recomputed", "niche_raw_auc", niche_raw_auc_r, cm_py$niche_hyper_auc_raw_py[1])
  add_aux("cross_modal", "recomputed", "niche_inverted_auc", niche_inv_auc_r, cm_py$niche_hyper_auc_py[1])

  # Also verify Morshed11_P Hypermitotic AUC benchmark
  u_sc <- scores[scores$cohort == "GSE183653", ]
  u_h  <- as.integer(unname(lbl_map[u_sc$gsm]) == "Hypermitotic")
  add_aux("cross_modal", "recomputed", "morshed11_hyper_auc", calc_auc(u_h, u_sc$Morshed11_P), cm_py$morshed11_hyper_auc[1])

  extract_or <- function(fit, term, label, n_val) {
    b  <- unname(coef(fit)[term])
    se <- sqrt(vcov(fit)[term, term])
    p  <- summary(fit)$coefficients[term, 4]
    data.frame(
      model = label, n = n_val,
      OR = exp(b), lower = exp(b - qnorm(0.975) * se),
      upper = exp(b + qnorm(0.975) * se), p_value = p,
      stringsAsFactors = FALSE
    )
  }
  mp_g1 <- subset(mp, grade == 1)
  mp_g1$z_sub <- as.numeric(scale(mp_g1$MPscore_A))
  mp_tab <- rbind(
    extract_or(glm(hyper ~ z, data = mp, family = binomial()), "z", "unadjusted_full", nrow(mp)),
    extract_or(glm(hyper ~ z + grade_binary, data = mp, family = binomial()), "z", "binary_grade_adjusted", nrow(mp)),
    extract_or(glm(hyper ~ z + grade_f, data = mp, family = binomial()), "z", "three_level_grade_adjusted", nrow(mp)),
    extract_or(glm(hyper ~ z_sub, data = mp_g1, family = binomial()), "z_sub", "WHO_G1_subgroup", nrow(mp_g1))
  )
  write.csv(mp_tab, file.path(out, "R_MPscore_models.csv"), row.names = FALSE)
}

# Metadata tallies & PROBAST worst-domain invariant verification
inv <- read.csv(file.path(base, "input", "inventory.csv"), stringsAsFactors = FALSE)
g189 <- read.csv(file.path(base, "input", "gse189672_overlap_reconciliation.csv"), stringsAsFactors = FALSE)
n_g189_title <- sum(tolower(as.character(g189$in_GSE136661_by_title)) == "true")
n_g189_exact <- sum(tolower(as.character(g189$in_patel_linkage_exact)) == "true")
n_g189_rad   <- sum(tolower(as.character(g189$patel_asterisk_radiation_history)) == "true")
stopifnot(nrow(g189) == 110, n_g189_title == 101, n_g189_exact == 97, n_g189_rad == 4)
stopifnot(sum(inv$n_upper) == 12294, sum(inv$geo_n_samples) == 12294)

# Verify PROBAST 15/15 worst-domain rules in Base R
prob <- read.csv(file.path(base, "input", "probast_appraisal.csv"), stringsAsFactors = FALSE)
worst_dom <- function(vals) {
  if (any(vals == "High")) return("High")
  if (any(vals == "Unclear")) return("Unclear")
  "Low"
}
stopifnot(nrow(prob) == 15)
for (ri in seq_len(nrow(prob))) {
  r_vals <- c(prob$rob_participants[ri], prob$rob_predictors[ri], prob$rob_outcome[ri], prob$rob_analysis[ri])
  a_vals <- c(prob$app_participants[ri], prob$app_predictors[ri], prob$app_outcome[ri])
  stopifnot(prob$overall_rob[ri] == worst_dom(r_vals), prob$overall_applicability[ri] == worst_dom(a_vals))
}

# Verify frozen single-snapshot literature search & screening arithmetic
slog <- read.csv(file.path(base, "input", "SEARCH_LOG.csv"), stringsAsFactors = FALSE)
scr  <- read.csv(file.path(base, "input", "SCREENING_LOG.csv"), stringsAsFactors = FALSE)
srec <- read.csv(file.path(base, "input", "SEARCH_RECORDS.csv"), stringsAsFactors = FALSE)
scr_map <- setNames(as.integer(scr$count), scr$stage)
stopifnot(
  sum(slog$raw_hits) == 664L,
  sum(srec$n_query_hits) == 664L,
  nrow(srec) == 526L,
  sum(srec$has_pmid == "Y") == 448L,
  sum(srec$has_pmid == "N") == 78L,
  scr_map[["identified_query_hits"]] == 664L,
  scr_map[["duplicates_removed"]] == 138L,
  scr_map[["records_screened"]] == 526L,
  scr_map[["records_excluded_tiab"]] == 505L,
  scr_map[["citation_tracked_added"]] == 1L,
  scr_map[["reports_sought"]] == 22L,
  scr_map[["records_screened"]] - scr_map[["records_excluded_tiab"]] + scr_map[["citation_tracked_added"]] == scr_map[["reports_sought"]]
)

add_aux("inventory", "tally", "n_entries_nonzero", sum(inv$n_upper > 0), 48)
add_aux("inventory", "tally", "n_accessions", sum(inv$n_accessions), 59)
add_aux("inventory", "tally", "n_upper", sum(inv$n_upper), 12294)
add_aux("inventory", "tally", "n_dedup_within_family", sum(inv$n_dedup), 9393)
add_aux("inventory", "tally", "n_dedup_cross_study", sum(inv$n_dedup) - n_g189_title, 9292)
add_aux("inventory", "tally", "geo_verified_grade_raw", sum(inv$geo_verified_grade_n), 1703)
add_aux("inventory", "tally", "geo_verified_grade_dedup", sum(inv$geo_verified_grade_n) - n_g189_title, 1602)
add_aux("inventory", "tally", "geo_verified_grade_cohorts", sum(inv$geo_verified_grade_n > 0), 12)
add_aux("inventory", "tally", "in_gigadb_deposit_n", sum(inv$in_gigadb_deposit == "yes"), 5)

mc <- read.csv(file.path(base, "input", "model_counts.csv"), stringsAsFactors = FALSE)
prim_mc <- mc[grepl("primary", mc$entry_category, ignore.case = TRUE), ]
stopifnot(mc$direction_or_coefficients_public[mc$model_id == "MPscore"] == "N")
add_aux("model_counts", "tally", "n_entries", nrow(mc), 15)
add_aux("model_counts", "tally", "n_primary", nrow(prim_mc), 13)
add_aux("model_counts", "tally", "n_expr_primary", sum(prim_mc$is_expression_primary == "Y"), 6)
add_aux("model_counts", "tally", "feature_list_public", sum(prim_mc$feature_list_public == "Y"), 4)
add_aux("model_counts", "tally", "source_code_public", sum(prim_mc$source_code_public == "Y"), 4)
add_aux("model_counts", "tally", "executable_artifact_public", sum(prim_mc$executable_artifact_public == "Y"), 1)
add_aux("model_counts", "tally", "expr_exact_reproduction", sum(prim_mc$exact_reproduction[prim_mc$is_expression_primary == "Y"] == "Y"), 0)

r_aux <- do.call(rbind, aux_rows)
write.csv(r_aux, file.path(out, "R_auxiliary_verification.csv"), row.names = FALSE)

n_recomp <- sum(r_aux$check_type == "recomputed")
n_tally  <- sum(r_aux$check_type == "tally")
max_core <- max(max(checks$absolute_difference), max(cf_checks$absolute_difference))
max_all  <- max(max_core, max(r_aux$absolute_difference))
cat(sprintf(
  "SUCCESS (MeningiomaRiskBench v1.0.0 — %s): %d core Python-vs-R checks (%d primary + %d fixed-ref counterfactual; max core diff = %.2e) + %d independently recomputed auxiliary Base-R statistical checks + %d metadata tallies verified (max overall diff = %.2e).\n",
  mode_str, nrow(checks) + nrow(cf_checks), nrow(checks), nrow(cf_checks), max_core, n_recomp, n_tally, max_all
))
