"""Pruebas unitarias e integracion para Fase 2 (MEEP aislado + QLoRA T4) y Fase 4 (FastAPI + CB + Prometheus)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

import yaml
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ags_servicio_multiagente_v3 import AGENTES_ESPECIALIZADOS, create_app  # noqa: E402


class TestEntregaFase2Fase4(unittest.TestCase):
    def test_01_aislamiento_gpl_meep(self):
        for folder in ("app", "tests"):
            for py_file in (ROOT / folder).glob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertFalse(alias.name.startswith("meep"), f"Contaminacion GPL en {py_file}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        self.assertFalse(node.module.startswith("meep"), f"Contaminacion GPL en {py_file}")

    def test_02_meep_runner_validate_only_contract(self):
        runner = ROOT / "runners" / "meep_aislado_runner.py"
        proc = subprocess.run(
            [sys.executable, str(runner), "--validate-only"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "validated")
        self.assertLess(data["eta_term_control_positivo"], 0.01)
        self.assertAlmostEqual(data["eta_term_control_positivo"], 2.083662e-4, places=8)
        self.assertIn("negativo", data["controles"])
        self.assertIn("positivo", data["controles"])

    def test_03_yaml_configs_qlora_t4_y_deploy(self):
        lora_cfg = yaml.safe_load((ROOT / "configs" / "config_lora_agsgpt_t4.yaml").read_text(encoding="utf-8"))
        self.assertEqual(lora_cfg["model"]["base_model"], "Qwen/Qwen2.5-7B-Instruct")
        self.assertFalse(lora_cfg["training"]["bf16"])
        self.assertTrue(lora_cfg["training"]["fp16"])
        self.assertEqual(lora_cfg["lora"]["r"], 16)
        self.assertEqual(lora_cfg["lora"]["lora_alpha"], 32)
        self.assertEqual(lora_cfg["dataset"]["expected_scenarios"], 40)

        for name in ("docker-compose.agsgpt-integrado.yml", "prometheus.yml", "alert_rules.yml", "alertmanager.yml"):
            parsed = yaml.safe_load((ROOT / "deploy" / name).read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict, f"YAML invalido: {name}")

    def test_04_fastapi_health_fallback_cb_y_prometheus(self):
        app = create_app(db_path=":memory:", failure_threshold=2)
        client = TestClient(app)

        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        h_data = r_health.json()
        self.assertEqual(h_data["status"], "ok")
        self.assertEqual(h_data["agents_count"], len(AGENTES_ESPECIALIZADOS))

        # 1a llamada: caen local_lora, openai, anthropic (1 fallo c/u) y responde respaldo_cientifico_local
        r1 = client.post("/v1/infer", json={"agent": "QMETA-02", "prompt": "Auditar cavidad 1.5 THz"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["provider_used"], "respaldo_cientifico_local")

        # 2a llamada: segundo fallo transitorio abre el CB de local_lora, openai y anthropic
        r2 = client.post("/v1/infer", json={"agent": "ORQ-01", "prompt": "Verificar estado"})
        self.assertEqual(r2.status_code, 200)
        snap = client.get("/health").json()["circuit_breaker"]
        self.assertEqual(snap["local_lora"]["state"], "OPEN")
        self.assertEqual(snap["openai"]["state"], "OPEN")
        self.assertEqual(snap["anthropic"]["state"], "OPEN")
        self.assertEqual(snap["respaldo_cientifico_local"]["state"], "CLOSED")

        # Error permanente (agente invalido -> HTTP 422) no abre el CB del respaldo local
        r_bad = client.post("/v1/infer", json={"agent": "AGENTE_INEXISTENTE", "prompt": "test"})
        self.assertEqual(r_bad.status_code, 422)
        self.assertEqual(client.get("/health").json()["circuit_breaker"]["respaldo_cientifico_local"]["state"], "CLOSED")

        # Verificar metricas Prometheus
        r_met = client.get("/metrics")
        self.assertEqual(r_met.status_code, 200)
        self.assertIn("agsgpt_requests_total 2", r_met.text)
        self.assertIn('agsgpt_circuit_breaker_open{provider="openai"} 1', r_met.text)
        self.assertIn('agsgpt_provider_success_total{provider="respaldo_cientifico_local"} 2', r_met.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
