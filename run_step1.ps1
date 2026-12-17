# Step 1 of the comparison: holdout classification + holdout replay + pilot (about $3).
# Run from the route_pilot folder, in a PowerShell window where GEMINI_API_KEY is set:
#   powershell -ExecutionPolicy Bypass -File run_step1.ps1
# Every step can be rerun safely: classification and the comparison resume where they stopped.

if (-not $env:GEMINI_API_KEY) { Write-Host "Set GEMINI_API_KEY in this window first."; exit 1 }
New-Item -ItemType Directory -Force -Path results | Out-Null

function Step($title, [scriptblock]$cmd) {
    Write-Host ""; Write-Host "=== $title ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "STOPPED: '$title' failed (exit code $LASTEXITCODE). Send the output above to Claude." -ForegroundColor Red; exit 1 }
}

Step "Holdout: cheap classification (65536, 131072)" { python scripts/classify.py --data data --model gemini-3.5-flash-lite --tag cheap --lens 65536 131072 }
Step "Holdout: strong classification (65536, 131072)" { python scripts/classify.py --data data --model gemini-4-argon --tag strong --lens 65536 131072 }
Step "Holdout replay (confirmatory, run once)" { python scripts/run_replay.py --data data --labels labels --lens 65536 131072 --out replay_holdout.json | Tee-Object -FilePath results\holdout_replay_log.txt }
Step "Primary replay (all five contexts)" { python scripts/run_replay.py --data data --labels labels --lens 8192 16384 32768 65536 131072 --out replay_primary.json | Tee-Object -FilePath results\primary_replay_log.txt }

if (-not (Test-Path .venv-compare)) {
    Step "Create a separate environment for the comparison" { python -m venv .venv-compare }
}
$py = ".venv-compare\Scripts\python.exe"
Step "Install the official RLM package" { & $py -m pip install -q -r requirements-compare.txt }
Step "Pilot: all six systems, context 8192, query 1" { & $py scripts/compare.py --pilot --max-usd 2 --rlm-max-tokens 300000 | Tee-Object -FilePath results\pilot_log.txt }

Write-Host ""; Write-Host "Step 1 done. Tell Claude; it will read results\ and the replay files from this folder." -ForegroundColor Green
