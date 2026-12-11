#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found in PATH" >&2; exit 1; }
command -v Rscript >/dev/null 2>&1 || { echo "ERROR: Rscript not found in PATH" >&2; exit 1; }

echo "=== [0/6] Verifying Zone-A SHA-256 checksums (SHA256SUMS.txt) + optional Zone-B upstream checksums ==="
python3 -B -c "
import hashlib, pathlib, sys
res = pathlib.Path('.')
def verify_manifest(mf_name, optional=False):
    mf = res / mf_name
    if not mf.exists():
        if optional:
            return
        print(f'ERROR: missing {mf_name}', file=sys.stderr); sys.exit(1)
    lines = [l.strip() for l in mf.read_text(encoding='utf-8').splitlines() if l.strip()]
    present = [l for l in lines if (res / l.split(None, 1)[1].strip()).exists()]
    if optional and len(present) == 0:
        print(f'{mf_name}: 0/6 Zone-B upstream files present (running in GigaDB link-only mode)')
        return
    if optional and len(present) < len(lines):
        print(f'{mf_name}: partial Zone-B upstream files ({len(present)}/{len(lines)}); verifying present files')
    fails = []
    for l in (present if optional else lines):
        expected, rel = l.split(None, 1)
        p = res / rel.strip()
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            fails.append(rel.strip())
    if fails:
        print(f'ERROR: SHA-256 mismatch in {mf_name}: {fails}', file=sys.stderr); sys.exit(1)
    print(f'{mf_name} verification: PASS ({len(present if optional else lines)} files)')
verify_manifest('SHA256SUMS.txt', optional=False)
verify_manifest('UPSTREAM_SHA256SUMS.txt', optional=True)
"

echo "=== [1/6] Verifying clinical, Bayley overlap, PROBAST & inventory linkage ==="
python3 -B check_linkage.py

echo "=== [2/6] Running end-to-end Python benchmark (supports full & link-only modes) ==="
python3 -B benchmark.py

echo "=== [3/6] Running independent pure Base-R verification (supports full & link-only modes) ==="
Rscript --vanilla verify_r.R

echo "=== [4/6] Verifying standalone cancer-agnostic CLI (audit_signature.py v1.0.0) ==="
python3 -B audit_signature.py --version
python3 -B audit_signature.py --help >/dev/null
python3 -B audit_signature.py --self-test

echo "=== [5/6] Generating 170 mm 600 DPI RGB PNG + vector PDF figures ==="
python3 -B plot_figures.py --out figures

echo "=== COMPLETE: All verified outputs written to resource/results/ and resource/figures/ ==="
