# MeningiomaRiskBench (`v1.0.0`) — Molecular Risk Model Reproducibility & Calibration Audit Resource

This repository accompanies the *GigaScience* Research Article:

> **Auditing the reproducibility of meningioma molecular risk models from public data: a multi-cohort verifiability benchmark and reusable computational framework**

`MeningiomaRiskBench` delivers two integrated open-science outputs:
1. **A standalone cancer-agnostic binary-outcome transcriptomic signature-audit CLI (`audit_signature.py`, v1.0.0)** installable via `pip install .` (`audit-signature`), executing four standardized checks on binary-outcome direction-based or weighted linear expression signatures:
   - **Module 1:** Strict 1-to-1 HGNC/GENCODE alias resolution (without mutating archived matrices), zero-weight pruning, explicit `coverage_complete` / missing-gene reporting with `stderr` warnings, and `--strict-coverage`.
   - **Module 2:** Exact size- and direction-matched random gene-set controls versus outcome label permutations (`Phipson–Smyth` p values).
   - **Module 3:** Van Calster four-metric calibration (`O:E`, fixed-slope `CITL`, `calibration slope`, `Brier`) contrasting matched-feature `within_cohort_z` against locked `fixed_training_ref_z`, with explicit `NON_POSITIVE_TRAINING_SLOPE` warnings.
   - **Module 4 (optional via `--reference-expr`):** Dual-mode institutional overlap forensics (uncentred Spearman `best_r > 0.95` vs. gene-centred cosine `z-cos > 0.85`), with `--reference-orient {samples_by_genes,genes_by_samples}` (default `samples_by_genes`), reference `alias_map` resolution, collision tracking, and minimum-margin reporting.
   *(Domain-specific Layer-2 L2 refitting, clean `50-NN`/`50-bin` `PROLIF30` & neuropathology controls, EOR+grade joint models, and two-endpoint interaction analyses live in the companion benchmark script `benchmark.py`.)*
2. **A dual-language meningioma verifiability benchmark** separating **two explicit data layers**:
   - **Layer 1 — Harmonised benchmark deposit (`resource/input/`):** Five public bulk transcriptome cohorts (`GSE16581`, `GSE43290`, `GSE9438`, `GSE136661`, `GSE183653`; `495` specimens, `491` tumours + `4` excluded normal meninges, `460` GEO-exposed WHO-grade annotated tumours), GigaDB-compliant `clinical_master.tsv` (zero mirrored restricted third-party labels; includes `linked_primary_cluster_id`), `clinical_data_dictionary.tsv`, deterministic linkage (`160/160` Baylor; `101/110` `GSE189672` overlap; `157/185` `ED3`), PRISMA-informed search logs (`SEARCH_LOG.csv`, `SEARCH_RECORDS.csv`, `SCREENING_LOG.csv`), unified 0-overlap `q3_gene_sets.json`, **160/160** pure Base-R core verification checks, **135 independently recomputed auxiliary Base-R statistical checks**, and **16 metadata/PROBAST tallies** (`max diff = 2.57e-08`).
   - **Layer 2 — Meta-research inventory (metadata only):** `48` representative non-zero public meningioma entries (`59` GEO accessions; `12,294` accession-level / `9,393` within-family / `9,292` cross-study deduplicated records; `1,703` raw / `1,602` deduplicated GEO-verified grade tumours across `12` cohorts) and `15` appraised model entries (`13` primary, `6` bulk-expression; single-reviewer descriptive audit; `15/15` PROBAST RoB & applicability worst-domain invariants verified).

---

## Two-Zone Licensing & GigaDB Link-Only Architecture

- **Zone A — GigaDB-mirrorable deposit (`SHA256SUMS.txt`):**
  - Source code, CLI, and scripts: **MIT License** (`LICENSE`).
  - Author-curated tables, metadata, logs, and derived results: **CC BY 4.0** (`DATA_LICENSE_CC_BY_4.0.txt`).
  - Harmonised public GEO expression matrices (`input/expr/*.tsv.gz`) and `input/GSE136661_series_matrix.txt.gz`: public NCBI GEO / NIH domain (`scripts/00_preprocess_from_geo.py` archives the exact preprocessing logic from GEO downloads).
- **Zone B — Third-party publisher supplements (`UPSTREAM_SHA256SUMS.txt`; `link_only_upstream`, NOT mirrored in GigaDB):**
  - Exactly **six** files derived from non-CC-BY publisher supplements (`input/Patel_Dataset_S1.xlsx`, `input/ed3_identifiers.csv`, `input/ed4f_reference.csv`, `input/fig1_score_reference.csv`, `input/labels/GSE183653_choudhury_labels.tsv`, and `input/pairing/GSE183653xGSE183647_pairing_185.tsv`; documented 1-to-1 in `DATA_LICENSES.md` and `MANIFEST.tsv`).
  - Users downloading upstream supplements directly from the original publisher DOIs can extract and verify all six files via `python -B scripts/extract_upstream_tables.py`.
  - **Full link-only executability:** When any or all six Zone-B files are omitted (as in a GigaDB mirror), **all six pipeline stages** (SHA-256 verification, `check_linkage.py`, `benchmark.py`, `verify_r.R`, `audit_signature.py --self-test`, and `plot_figures.py`) detect Zone-B absence automatically, run every Zone-A benchmark/verification/plotting step cleanly, and **exit with code `0`**.

---

## Quick Start 1: Standalone CLI (`audit_signature.py` v1.0.0)

```bash
pip install --no-deps .          # installs `audit-signature` console entry point
audit-signature --version
audit-signature --self-test      # 18 self-contained unit/boundary tests (+ repo <1e-8 parity if co-located)
python -O -B audit_signature.py --self-test
```

Run on custom cohorts:
```bash
audit-signature \
  --train-expr path/to/train_log2.tsv.gz \
  --train-clinical path/to/train_meta.tsv \
  --test-expr path/to/test_log2.tsv.gz \
  --test-clinical path/to/test_meta.tsv \
  --signature examples/morshed11_signature.json \
  --id-col sample_id --outcome-col high_grade \
  --positive-values 2,3 --negative-values 1 \
  --reference-expr path/to/reference_panel.csv \
  --reference-orient samples_by_genes --site-col Cohort --target-site YourSite \
  --out-dir my_audit_results
```

---

## Quick Start 2: Full Six-Step Benchmark Reproduction

### Option A — Native Python + Pure Base R (Linux / macOS / Windows)
Install dependencies (`pip install -r requirements-lock.txt` or `conda env create -f environment.yml`), ensure Base R (`Rscript >= 4.2`) is installed, and run from `resource/`:

```bash
# Linux / macOS
bash run_all.sh

# Windows PowerShell
.\run_all.ps1
```

### Option B — Self-Contained Docker Container
```bash
docker build -t meningioma-risk-bench:1.0.0 .
docker run --rm -v "$(pwd)/results:/app/results" -v "$(pwd)/figures:/app/figures" meningioma-risk-bench:1.0.0
```

- **Tested environment:** Python 3.12.10 (`numpy==2.5.3`, `pandas==2.3.3`, `scipy==1.18.1`, `matplotlib==3.11.2`, `openpyxl==3.1.5`, `Pillow==12.3.0`) and Base R 4.6.2 (zero external CRAN/Bioconductor packages). Note that Debian Bookworm's `r-base-core` in `Dockerfile` installs Base R 4.2.x; `verify_r.R` uses pure Base-R functions compatible with R ≥ 4.2.
- **Checksums:** `SHA256SUMS.txt` covers immutable Zone-A files; `UPSTREAM_SHA256SUMS.txt` covers the 6 optional Zone-B publisher files; `RESULTS_SHA256SUMS.txt` records reference full-mode `results/*.csv` digests.

---

## Directory Layout

- `VERSION` (`1.0.0`), `CHANGELOG.md`, `CITATION.cff`, `pyproject.toml`, `requirements.txt`, `requirements-lock.txt`, `environment.yml`, `Dockerfile`
- `LICENSE` (MIT), `DATA_LICENSE_CC_BY_4.0.txt` (CC BY 4.0), `DATA_LICENSES.md`, `MANIFEST.tsv`, `DATA_DICTIONARY.tsv`
- `SHA256SUMS.txt` (Zone A), `UPSTREAM_SHA256SUMS.txt` (Zone B 6 files), `RESULTS_SHA256SUMS.txt` (full-mode outputs)
- `audit_signature.py` & `examples/morshed11_signature.json`
- `check_linkage.py`, `benchmark.py`, `verify_r.R`, `plot_figures.py`, `run_all.sh`, `run_all.ps1`
- `scripts/00_preprocess_from_geo.py` & `scripts/extract_upstream_tables.py`
- `protocol_history.md`: Honest chronological evolution & methodological amendment log (`2026-11-16` to `2026-11-28`, not externally pre-registered)
- `input/` & `results/`
