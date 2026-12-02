param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Candidates = @(
    "D:\R-4.4.1\anaconda3\python.exe",
    (Get-Command python -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique

foreach ($Candidate in $Candidates) {
    try {
        & $Candidate -c "import numpy, pandas, sklearn, xgboost" 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) {
            & $Candidate (Join-Path $Root "scripts\run_all.py") @CliArgs
            exit $LASTEXITCODE
        }
    }
    catch {
        continue
    }
}

throw "No working Python environment found."
