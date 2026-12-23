# Cierre Final: Dataset 40 Escenarios, Google Colab T4 y WSL2 MEEP

Este paquete completa los últimos archivos necesarios para ejecutar el entrenamiento QLoRA en **Google Colab (GPU T4)** y la simulación FDTD en **WSL2/Linux** sin editar código manualmente.

## Contenido incluido
- `data/dataset_lora_40_escenarios.jsonl` — 40 escenarios verificados (5 por cada uno de los 8 agentes), formato ChatML JSONL, cero `null`/`NaN` y etiquetas `[HECHO]`, `[MODELO]`, `[HIPOTESIS]`.
- `scripts/train_qlora_t4.py` — Script oficial de entrenamiento QLoRA 4-bit leyendo `configs/config_lora_agsgpt_t4.yaml` (con `--dry-run` para validar en CPU).
- `notebooks/entrenar_agsgpt_qlora_t4.ipynb` — Cuaderno listo para abrir en Google Colab con GPU T4.
- `scripts/run_meep_wsl2.sh` — Lanzador aislado para ejecutar `pymeep` en Linux/WSL2.
- `tests/test_colab_y_dataset.py` — Suite de verificación automática (`unittest`).

## 1. Instalar y verificar en Windows PowerShell
```powershell
cd C:\Users\<USUARIO>\Convergencia-Tecnol-gica-El-Control-del-Tiempo-y-la-Gravedad
Expand-Archive "$HOME\Downloads\entrega_final_colab_y_dataset.zip" -DestinationPath . -Force
python .\tests\test_colab_y_dataset.py
python .\scripts\train_qlora_t4.py --config .\configs\config_lora_agsgpt_t4.yaml --dry-run
```

## 2. Subir a GitHub (obligatorio antes de abrir Colab, porque Colab clona tu repo)
```powershell
git add data/ scripts/ notebooks/ tests/ README_CIERRE_COLAB_WSL2.md
git commit -m "feat(colab-dataset): dataset 40 escenarios, script QLoRA T4 y notebook Colab"
git push origin main
```

## 3. Entrenar en Google Colab
1. Abre [Google Colab](https://colab.research.google.com/) → **Archivo → Subir cuaderno** → selecciona `notebooks/entrenar_agsgpt_qlora_t4.ipynb`.
2. Activa **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4**.
3. Ejecuta las celdas en orden (clona tu GitHub, instala librerías, valida el dataset, entrena en ~5.4 GB VRAM y descarga `agsgpt_qlora_t4_adapter.zip`).
