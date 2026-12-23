# Paquete Fase 2 y Fase 4 — Convergencia Tecnológica (`AGsGPT · Opción D`)

**Autoría:** Lázaro López Paz (El Prat de Llobregat, Barcelona, España)  
**Licencia del núcleo propio:** MIT (código) / CC BY 4.0 (documentación).  
**Aislamiento Copyleft:** `runners/meep_aislado_runner.py` es el único archivo autorizado a importar `meep` (`GNU GPL-2.0`) en tiempo de ejecución Linux/WSL2.

## Contenido incluido
- `runners/meep_aislado_runner.py` — Subproceso aislado FDTD para MEEP con validación SI, controles negativo/positivo (`1.5 THz`) y contrato JSON sin `NaN` ni `null`.
- `configs/config_lora_agsgpt_t4.yaml` — Receta QLoRA 4-bit para `Qwen/Qwen2.5-7B-Instruct` en GPU T4 (`bf16: false`, `fp16: true`, `r: 16`).
- `app/ags_servicio_multiagente_v3.py` — Servicio FastAPI (`8` agentes, fallback `local_lora → openai → anthropic → respaldo_cientifico_local`, *circuit breaker* SQLite `BEGIN IMMEDIATE`, `/health` y `/metrics`).
- `deploy/` — `docker-compose.agsgpt-integrado.yml`, `Dockerfile`, `prometheus.yml`, `alert_rules.yml` y `alertmanager.yml`.
- `tests/test_entrega_fase2_fase4.py` — Suite de verificación automática (`unittest`).

## Despliegue rápido en Windows PowerShell (PC Local)
```powershell
cd C:\Users\<USUARIO>\Convergencia-Tecnol-gica-El-Control-del-Tiempo-y-la-Gravedad
Expand-Archive "$HOME\Downloads\entrega_fase2_fase4_convergencia.zip" -DestinationPath . -Force
python .\tests\test_entrega_fase2_fase4.py
python .\tests\test_suite_convergencia.py
```

## Subir a GitHub (si todas las pruebas dan OK)
```powershell
git status -s
git add runners/ configs/ app/ deploy/ tests/ README_FASE2_FASE4.md
git commit -m "feat(fase2-fase4): runner MEEP aislado, receta QLoRA T4 y servicio FastAPI Opcion D"
git tag -a v1.1.0-fase2-fase4 -m "Paquete completo Fase 2 + Fase 4 verificado"
git push -u origin main --tags
```

## Arranque de servicios en producción local (Docker Compose)
```powershell
cd deploy
docker compose -f docker-compose.agsgpt-integrado.yml up -d --build
```
- API FastAPI: `http://localhost:8000/health` y `http://localhost:8000/metrics`
- Prometheus: `http://localhost:9090`
- Alertmanager: `http://localhost:9093`
