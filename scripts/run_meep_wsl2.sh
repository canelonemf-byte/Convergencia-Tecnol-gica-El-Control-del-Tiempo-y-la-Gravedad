#!/usr/bin/env bash
# Ejecucion aislada de FDTD 3D con pymeep (GPL-2.0) bajo Linux / WSL2.
set -euo pipefail

echo "[1/3] Verificando entorno Python/MEEP..."
python3 -c "import meep; print('MEEP version:', meep.__version__)"

echo "[2/3] Validando contrato matematico y controles..."
python3 runners/meep_aislado_runner.py --validate-only

echo "[3/3] Ejecutando simulacion FDTD en cavidad 1.5 THz..."
python3 runners/meep_aislado_runner.py --freq-thz 1.5 --temp-k 0.015
