# RESQ-X demo launcher (Windows PowerShell). Run from the resqx folder:
#     powershell -ExecutionPolicy Bypass -File .\start_demo.ps1
# Opens two windows: the FastAPI backend (port 8000) and the Next.js frontend (port 3000),
# then opens the browser. Close the two windows to stop.
#
# First time only:
#     python -m venv .venv ; .\.venv\Scripts\pip install -r requirements.txt
#     python run_stage1.py --prepare ; python run_stage2.py --train   (data, map, model)
#     cd web ; npm install ; npm run build
#
# Works offline after setup: the map is drawn from the cached Bengaluru road graph,
# not from internet map tiles.

$root = $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Error "Virtual environment missing. See setup steps at the top of this file."; exit 1 }
if (-not (Test-Path (Join-Path $root "models\travel_model_meta.json"))) { Write-Error "Model missing. Run: python run_stage2.py --train"; exit 1 }
if (-not (Test-Path (Join-Path $root "web\.next"))) { Write-Error "Frontend not built. Run: cd web ; npm install ; npm run build"; exit 1 }

Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root'; & '$py' -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\web'; npm run start -- -p 3000"

Write-Host "Waiting for the API (first start loads the road graph, about 10-20 s)..."
for ($i = 0; $i -lt 60; $i++) {
    try { if ((Invoke-RestMethod http://127.0.0.1:8000/api/health -TimeoutSec 2).status -eq "ok") { break } } catch { }
    Start-Sleep -Seconds 1
}
# Demo seed 10 (S3 overload): RESQ-X 63.6 vs Nearest 75.4 min mean handover; hospital wait 6.7 vs 22.6 min.
# It is one of the clearest seeds, chosen for the demo. The Results page shows all 20 seeds.
Start-Process "http://localhost:3000/?scenario=S3_overload&seed=10&policy=P4_resqx&autorun=1"
