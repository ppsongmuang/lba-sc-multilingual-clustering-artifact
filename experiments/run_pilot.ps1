param(
    [string]$Packages = $env:LBA_PACKAGES,
    [string]$Python = 'C:\Users\ppson\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
)

$experimentRoot = $PSScriptRoot
if (-not $Packages) {
    throw 'Set LBA_PACKAGES to an ASCII-only directory containing requirements.txt dependencies.'
}
if (-not (Test-Path -LiteralPath $Packages)) {
    throw "LBA_PACKAGES does not exist: $Packages"
}
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python executable does not exist: $Python"
}

$env:LBA_PACKAGES = $Packages
$env:PYTHONPATH = $Packages
$env:HF_HOME = Join-Path $experimentRoot 'cache\huggingface'
$env:MPLCONFIGDIR = Join-Path $experimentRoot 'cache\matplotlib'
$env:PYTHONUTF8 = '1'

& $Python (Join-Path $experimentRoot 'src\run_experiment.py') `
    --seeds 0 1 2 3 4 `
    --per-topic-language 12 `
    --budget 400 `
    --anchor-threshold 0.25 `
    --anchor-max-degree 10 `
    --repulsion-r 20 `
    --output (Join-Path $experimentRoot 'results\pilot-v1')

exit $LASTEXITCODE
