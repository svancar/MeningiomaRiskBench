$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Checked {
    param(
        [string]$Label,
        [scriptblock]$Command
    )
    Write-Host "=== $Label ==="
    & $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Error "FAILED ($Label) with exit code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
}

$Py = if ($env:PYTHON_EXE -and (Test-Path $env:PYTHON_EXE)) { $env:PYTHON_EXE } else { (Get-Command python -ErrorAction SilentlyContinue).Source }
if (-not $Py) {
    $Py = Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python*\python.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $Py) { throw "python executable not found in PATH or LOCALAPPDATA\Programs\Python." }

$Rscript = if ($env:RSCRIPT_EXE -and (Test-Path $env:RSCRIPT_EXE)) { $env:RSCRIPT_EXE } else { (Get-Command Rscript -ErrorAction SilentlyContinue).Source }
if (-not $Rscript) {
    $Rscript = Get-ChildItem "C:\Program Files\R\*\bin\x64\Rscript.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $Rscript) { throw "Rscript.exe not found in PATH or C:\Program Files\R" }

Invoke-Checked "[0/6] Verifying Zone-A SHA-256 checksums (SHA256SUMS.txt) + optional Zone-B upstream checksums" {
    & $Py -B -c "import hashlib, pathlib, sys; res=pathlib.Path('.'); check=lambda mf, opt: (print(f'{mf}: 0/6 Zone-B upstream files present (GigaDB link-only mode)') if (opt and not [l for l in (res/mf).read_text(encoding='utf-8').splitlines() if l.strip() and (res/l.split(None,1)[1].strip()).exists()]) else (sys.exit(1) if [l.split(None,1)[1].strip() for l in (res/mf).read_text(encoding='utf-8').splitlines() if l.strip() and ((not opt) or (res/l.split(None,1)[1].strip()).exists()) and (not (res/l.split(None,1)[1].strip()).exists() or hashlib.sha256((res/l.split(None,1)[1].strip()).read_bytes()).hexdigest()!=l.split(None,1)[0])] else print(f'{mf} verification: PASS'))); check('SHA256SUMS.txt', False); check('UPSTREAM_SHA256SUMS.txt', True)"
}

Invoke-Checked "[1/6] Verifying clinical, Bayley overlap, PROBAST & inventory linkage" {
    & $Py -B check_linkage.py
}

Invoke-Checked "[2/6] Running end-to-end Python benchmark (supports full & link-only modes)" {
    & $Py -B benchmark.py
}

Invoke-Checked "[3/6] Running independent pure Base-R verification (supports full & link-only modes)" {
    & $Rscript --vanilla verify_r.R
}

Invoke-Checked "[4/6] Verifying standalone cancer-agnostic CLI (audit_signature.py v1.0.0)" {
    & $Py -B audit_signature.py --version
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Py -B audit_signature.py --help | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Py -B audit_signature.py --self-test
}

Invoke-Checked "[5/6] Generating 170 mm 600 DPI RGB PNG + vector PDF figures" {
    & $Py -B plot_figures.py --out figures
}

Write-Host "=== COMPLETE: All verified outputs written to resource/results/ and resource/figures/ ==="
exit 0
