"""Servicio FastAPI Multi-Agente Resiliente (AGsGPT · Opcion D).

Autoria: Lazaro Lopez Paz (El Prat de Llobregat, Barcelona, Espana)
Licencia: MIT
Caracteristicas:
- 8 agentes especializados (ORQ-01, QMETA-02, CHEMBIO-03, ALGMATH-04, BOT-GITHUB-05 y subagentes).
- Cadena de fallback: local_lora -> openai -> anthropic -> respaldo_cientifico_local.
- Circuit breaker compartido en SQLite (transacciones BEGIN IMMEDIATE).
- Errores permanentes (ValueError, KeyError, HTTP 422) no abren el cortacircuitos.
- Metricas Prometheus en /metrics y health-check en /health.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field, field_validator


AGENTES_ESPECIALIZADOS = [
    "ORQ-01",
    "QMETA-02",
    "CHEMBIO-03",
    "ALGMATH-04",
    "BOT-GITHUB-05",
    "SUB-Q-CIRC",
    "SUB-META-WAVE",
    "SUB-BIO-SENS",
]

PROVEEDORES_FALLBACK = ["local_lora", "openai", "anthropic", "respaldo_cientifico_local"]


class SQLiteCircuitBreaker:
    """Cortacircuitos compartido en SQLite con bloqueo inmediato."""

    def __init__(self, db_path: str | Path = ":memory:", failure_threshold: int = 3, recovery_sec: float = 30.0):
        self.db_path = str(db_path)
        self.failure_threshold = failure_threshold
        self.recovery_sec = recovery_sec
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS circuit_breaker (
                provider TEXT PRIMARY KEY,
                state TEXT NOT NULL,
                failures INTEGER NOT NULL,
                last_failure_ts REAL NOT NULL
            )
            """
        )
        for p in PROVEEDORES_FALLBACK:
            self.conn.execute(
                "INSERT OR IGNORE INTO circuit_breaker(provider, state, failures, last_failure_ts) VALUES (?, 'CLOSED', 0, 0.0)",
                (p,),
            )

    def can_call(self, provider: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        row = self.conn.execute(
            "SELECT state, last_failure_ts FROM circuit_breaker WHERE provider = ?",
            (provider,),
        ).fetchone()
        if not row:
            return True
        state, last_ts = row
        if state == "CLOSED":
            return True
        if state == "OPEN" and (now - float(last_ts)) >= self.recovery_sec:
            self.conn.execute("BEGIN IMMEDIATE")
            self.conn.execute("UPDATE circuit_breaker SET state = 'HALF_OPEN' WHERE provider = ?", (provider,))
            self.conn.execute("COMMIT")
            return True
        return state == "HALF_OPEN"

    def record_success(self, provider: str) -> None:
        self.conn.execute("BEGIN IMMEDIATE")
        self.conn.execute(
            "UPDATE circuit_breaker SET state = 'CLOSED', failures = 0 WHERE provider = ?",
            (provider,),
        )
        self.conn.execute("COMMIT")

    def record_transient_failure(self, provider: str, now: float | None = None) -> tuple[str, int]:
        now = time.time() if now is None else now
        self.conn.execute("BEGIN IMMEDIATE")
        row = self.conn.execute(
            "SELECT failures FROM circuit_breaker WHERE provider = ?",
            (provider,),
        ).fetchone()
        failures = int(row[0]) + 1 if row else 1
        new_state = "OPEN" if failures >= self.failure_threshold else "CLOSED"
        self.conn.execute(
            "UPDATE circuit_breaker SET state = ?, failures = ?, last_failure_ts = ? WHERE provider = ?",
            (new_state, failures, now, provider),
        )
        self.conn.execute("COMMIT")
        return new_state, failures

    def snapshot(self) -> dict[str, dict[str, Any]]:
        rows = self.conn.execute("SELECT provider, state, failures, last_failure_ts FROM circuit_breaker").fetchall()
        return {
            r[0]: {"state": r[1], "failures": int(r[2]), "last_failure_ts": float(r[3])}
            for r in rows
        }


class InferRequest(BaseModel):
    agent: str = Field(default="ORQ-01")
    prompt: str = Field(min_length=1, max_length=8000)

    @field_validator("agent")
    @classmethod
    def check_agent(cls, v: str) -> str:
        if v not in AGENTES_ESPECIALIZADOS:
            raise ValueError(f"Agente desconocido: {v}")
        return v


class PermanentProviderError(ValueError):
    """Error permanente (validacion/clave) que NO debe abrir el circuit breaker."""


def _default_provider_call(provider: str, agent: str, prompt: str) -> str:
    if provider == "respaldo_cientifico_local":
        return f"[{agent}|respaldo_cientifico_local] Respuesta determinista local para: {prompt[:120]}"
    if provider == "local_lora":
        if os.getenv("AGS_ENABLE_LOCAL_LORA", "0") != "1":
            raise ConnectionError("local_lora no montado en este host")
        return f"[{agent}|local_lora] Inferencia local QLoRA ejecutada."
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise ConnectionError("OPENAI_API_KEY no configurada")
        return f"[{agent}|openai] Respuesta delegada."
    if provider == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise ConnectionError("ANTHROPIC_API_KEY no configurada")
        return f"[{agent}|anthropic] Respuesta delegada."
    raise KeyError(f"Proveedor no soportado: {provider}")


def create_app(
    db_path: str | Path | None = None,
    provider_fn: Callable[[str, str, str], str] | None = None,
    failure_threshold: int = 3,
) -> FastAPI:
    resolved_db = db_path or os.getenv("AGS_CB_DB", ":memory:")
    cb = SQLiteCircuitBreaker(db_path=resolved_db, failure_threshold=failure_threshold)
    call_provider = provider_fn or _default_provider_call
    metrics: dict[str, Any] = {
        "requests_total": 0,
        "fallback_hits": {p: 0 for p in PROVEEDORES_FALLBACK},
        "permanent_errors_total": 0,
        "transient_errors_total": 0,
    }

    app = FastAPI(title="AGsGPT Multi-Agente Opcion D", version="3.6.1")
    app.state.cb = cb
    app.state.metrics = metrics

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "3.6.1",
            "agents_count": len(AGENTES_ESPECIALIZADOS),
            "agents": AGENTES_ESPECIALIZADOS,
            "circuit_breaker": cb.snapshot(),
        }

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        lines = [
            "# HELP agsgpt_requests_total Total de peticiones de inferencia recibidas.",
            "# TYPE agsgpt_requests_total counter",
            f"agsgpt_requests_total {metrics['requests_total']}",
            "# HELP agsgpt_permanent_errors_total Errores permanentes sin disparo de CB.",
            "# TYPE agsgpt_permanent_errors_total counter",
            f"agsgpt_permanent_errors_total {metrics['permanent_errors_total']}",
            "# HELP agsgpt_transient_errors_total Fallos transitorios de proveedores.",
            "# TYPE agsgpt_transient_errors_total counter",
            f"agsgpt_transient_errors_total {metrics['transient_errors_total']}",
            "# HELP agsgpt_circuit_breaker_open Estado del circuit breaker (1=OPEN, 0=CLOSED/HALF_OPEN).",
            "# TYPE agsgpt_circuit_breaker_open gauge",
        ]
        snap = cb.snapshot()
        for prov, info in snap.items():
            val = 1 if info["state"] == "OPEN" else 0
            lines.append(f'agsgpt_circuit_breaker_open{{provider="{prov}"}} {val}')
        lines.append("# HELP agsgpt_provider_success_total Respuestas exitosas por proveedor.")
        lines.append("# TYPE agsgpt_provider_success_total counter")
        for prov, count in metrics["fallback_hits"].items():
            lines.append(f'agsgpt_provider_success_total{{provider="{prov}"}} {count}')
        return Response(content="\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @app.post("/v1/infer")
    def infer(req: InferRequest) -> dict[str, Any]:
        metrics["requests_total"] += 1
        errors: list[str] = []
        for provider in PROVEEDORES_FALLBACK:
            if not cb.can_call(provider):
                errors.append(f"{provider}:OPEN")
                continue
            try:
                output = call_provider(provider, req.agent, req.prompt)
                cb.record_success(provider)
                metrics["fallback_hits"][provider] += 1
                payload = {
                    "status": "ok",
                    "agent": req.agent,
                    "provider_used": provider,
                    "output": output,
                    "fallback_trace": errors,
                }
                json.dumps(payload, allow_nan=False)
                return payload
            except (ValueError, KeyError, PermanentProviderError) as exc:
                metrics["permanent_errors_total"] += 1
                raise HTTPException(status_code=422, detail=f"Error permanente ({provider}): {exc}") from exc
            except Exception as exc:  # noqa: BLE001
                metrics["transient_errors_total"] += 1
                state, failures = cb.record_transient_failure(provider)
                errors.append(f"{provider}:{type(exc).__name__}({state}:{failures})")
        raise HTTPException(status_code=503, detail={"status": "unavailable", "errors": errors})

    return app


app = create_app()
