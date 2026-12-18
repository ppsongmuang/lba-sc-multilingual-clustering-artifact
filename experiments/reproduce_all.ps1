param(
    [Parameter(Mandatory = $true)]
    [string]$Packages,
    [string]$Python = 'C:\Users\ppson\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe',
    [switch]$Quick
)

$ErrorActionPreference = 'Stop'
$experimentRoot = $PSScriptRoot
if (-not (Test-Path -LiteralPath $Packages)) {
    throw "Dependency directory does not exist: $Packages"
}
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python executable does not exist: $Python"
}

$env:LBA_PACKAGES = (Resolve-Path -LiteralPath $Packages).Path
$env:PYTHONPATH = $env:LBA_PACKAGES
$env:HF_HOME = Join-Path $experimentRoot 'cache\huggingface'
$env:MPLCONFIGDIR = Join-Path $experimentRoot 'cache\matplotlib'
$env:PYTHONUTF8 = '1'

$seedArgs = if ($Quick) { @('0') } else { @('0', '1', '2', '3', '4') }
$budget = if ($Quick) { '80' } else { '400' }
$jobCount = if ($Quick) { '1' } else { '2' }
$sibOutput = if ($Quick) { 'results\sib-confirmatory-smoke' } else { 'results\sib-confirmatory-journal-v1' }
$masakhaOutput = if ($Quick) { 'results\masakha-suite-smoke' } else { 'results\masakha-journal-suite-v1' }
$sensitivityOutput = if ($Quick) { 'results\sensitivity-panel-smoke' } else { 'results\sensitivity-panel-v2' }
$thirdEncoderOutput = if ($Quick) { 'results\third-encoder-panel-smoke' } else { 'results\third-encoder-panel-v1' }
$supportOutput = if ($Quick) { 'results\masakha-support-audit-smoke' } else { 'results\masakha-support-audit-v1' }

& $Python (Join-Path $experimentRoot 'src\run_sib_suite.py') `
    --phase confirmatory --seeds $seedArgs --budget $budget --population 20 `
    --jobs $jobCount --output (Join-Path $experimentRoot $sibOutput)
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python (Join-Path $experimentRoot 'src\run_masakha_suite.py') `
    --seeds $seedArgs --budget $budget --population 20 --jobs $jobCount `
    --output (Join-Path $experimentRoot $masakhaOutput)
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$sensitivitySeeds = $seedArgs
$sensitivityBudget = if ($Quick) { '60' } else { '400' }
& $Python (Join-Path $experimentRoot 'src\run_sensitivity_panel.py') `
    --seeds $sensitivitySeeds --budget $sensitivityBudget --population 20 `
    --output (Join-Path $experimentRoot $sensitivityOutput)
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python (Join-Path $experimentRoot 'src\run_third_encoder_panel.py') `
    --seeds $sensitivitySeeds --budget $sensitivityBudget --population 20 `
    --output (Join-Path $experimentRoot $thirdEncoderOutput)
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python (Join-Path $experimentRoot 'src\run_support_audit.py') `
    --seeds $seedArgs --budget $budget --population 20 --jobs $jobCount `
    --base-results (Join-Path $experimentRoot $masakhaOutput) `
    --output (Join-Path $experimentRoot $supportOutput)
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python (Join-Path $experimentRoot 'src\analyze_suite.py') `
    (Join-Path $experimentRoot $sibOutput)
exit $LASTEXITCODE

