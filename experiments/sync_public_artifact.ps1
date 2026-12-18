# Copies the public, text-free parts of this project into the separate public
# artifact repository (github.com/ppsongmuang/lba-sc-multilingual-clustering-artifact).
# Never copies the manuscript, third-party document text, or experiments/cache.
param(
    [Parameter(Mandatory = $true)][string]$Target,
    [string]$Source = (Split-Path -Parent $PSScriptRoot)
)
$ErrorActionPreference = 'Stop'
# Pass -Source <git archive export of HEAD> so only committed files are published.
$root = $Source
$items = @(
    'DATASETS.md',
    'experiments\README.md',
    'experiments\requirements.txt',
    'experiments\reproduce_all.ps1',
    'experiments\run_pilot.ps1',
    'experiments\sync_public_artifact.ps1',
    'experiments\src',
    'experiments\protocol',
    'experiments\protocols',
    'experiments\results',
    'images\journal-task-results.png',
    'images\support-coverage-risk.png',
    'images\sasba_pipeline.png'
)
foreach ($item in $items) {
    $source = Join-Path $root $item
    $dest = Join-Path $Target $item
    if (Test-Path $source -PathType Container) {
        robocopy $source $dest /MIR /XD __pycache__ cache /XF *.pyc /NFL /NDL /NJH /NJS /NP | Out-Null
        if ($LASTEXITCODE -ge 8) { throw "robocopy failed for $item" }
    } elseif (Test-Path $source) {
        New-Item -ItemType Directory -Force (Split-Path -Parent $dest) | Out-Null
        Copy-Item $source $dest -Force
    }
}
$global:LASTEXITCODE = 0

