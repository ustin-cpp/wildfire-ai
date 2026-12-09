param(
    [int]$Threads = 8,
    [switch]$Overwrite
)

$ErrorActionPreference = 'Stop'
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$packagePath = Join-Path $PSScriptRoot 'wildfire-07546'
$predictArgs = @(
    (Join-Path $packagePath 'predict.py'),
    '--data', (Join-Path $PSScriptRoot 'data\test'),
    '--output', (Join-Path $PSScriptRoot 'results\submission.csv'),
    '--reference', (Join-Path $packagePath 'reference\submission.csv'),
    '--threads', $Threads
)
if ($Overwrite) { $predictArgs += '--overwrite' }
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Python environment not found. See README.md for setup.'
}
& $pythonPath @predictArgs
exit $LASTEXITCODE
