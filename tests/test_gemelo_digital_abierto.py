"""Pruebas unitarias e integracion para el Gemelo Digital Abierto (MuJoCo/LQR + Godot + FastAPI)."""

from __future__ import annotations

import ast
import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ags_servicio_multiagente_v3 import create_app  # noqa: E402
from app.gemelo_digital_abierto import (  # noqa: E402
    GemeloDigitalAbierto,
    LQRController,
    actualizar_inferencia_bayesiana,
    calcular_tiempo_escena_godot,
)


class TestGemeloDigitalAbierto(unittest.TestCase):
    def test_01_aislamiento_gpl_y_sin_nan(self):
        for folder in ("app", "tests"):
            for py_file in (ROOT / folder).glob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertFalse(alias.name.startswith("meep"))
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        self.assertFalse(node.module.startswith("meep"))

        twin = GemeloDigitalAbierto()
        with self.assertRaises(ValueError):
            twin.actualizar_gemelo_digital_MuJoCo_LQR(float("nan"), 10.0, True)

    def test_02_lqr_riccati_y_estabilidad_asintotica(self):
        lqr = LQRController()
        self.assertLess(lqr.closed_loop_eigs_real_max, 0.0)

        twin = GemeloDigitalAbierto(dt_sim=1.0 / 60.0)
        # Simular 5 segundos (300 pasos a 60 Hz) desde x0 = [0.5, 0.0] hacia target_pos = 0.0
        last = {}
        for _ in range(300):
            last = twin.actualizar_gemelo_digital_MuJoCo_LQR(S21=0.88, E_loc=12.5, estable_circ=True, target_pos=0.0)

        err_final = last["estado_dinamico"]["error_posicion_m"]
        # Error relativo respecto al desplazamiento inicial 0.5 m debe ser < 1 % (0.005 m)
        self.assertLess(err_final / 0.5, 0.01)
        self.assertLess(last["estado_dinamico"]["max_re_eig_lqr"], 0.0)

    def test_03_inferencia_bayesiana_y_curva_godot(self):
        priors = {"nominal_estable": 0.5, "deriva_termica": 0.3, "perturbacion_externa": 0.2}
        post = actualizar_inferencia_bayesiana(priors, observacion_error=0.01, estable_circ=True)
        self.assertAlmostEqual(sum(post.values()), 1.0, places=4)
        self.assertGreater(post["nominal_estable"], post["perturbacion_externa"])

        dt_0 = calcular_tiempo_escena_godot(1.0 / 60.0, nu_meta=0.0)
        dt_1 = calcular_tiempo_escena_godot(1.0 / 60.0, nu_meta=1.5)
        dt_2 = calcular_tiempo_escena_godot(1.0 / 60.0, nu_meta=3.0)
        self.assertEqual(dt_0, 0.0)
        self.assertLess(dt_1, dt_2)

    def test_04_endpoints_fastapi_digital_twin_y_assets_godot_mujoco(self):
        app = create_app(db_path=":memory:", failure_threshold=2)
        client = TestClient(app)

        r_state_0 = client.get("/v1/digital-twin/state")
        self.assertEqual(r_state_0.status_code, 200)
        self.assertEqual(r_state_0.json()["step"], 0)
        self.assertEqual(len(r_state_0.json()["equivalencia_ue_a_abierto"]), 4)

        r_step = client.post(
            "/v1/digital-twin/step",
            json={"s21": 0.91, "e_loc": 18.0, "estable_circ": True, "target_pos": 0.0},
        )
        self.assertEqual(r_step.status_code, 200)
        body = r_step.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["step"], 1)
        json.dumps(body, allow_nan=False)

        r_met = client.get("/metrics")
        self.assertEqual(r_met.status_code, 200)
        self.assertIn("agsgpt_digital_twin_steps_total 1", r_met.text)

        # Validar existencia de assets abiertos de Godot y MuJoCo
        gd_script = ROOT / "godot" / "gemelo_digital_receptor.gd"
        tscn_file = ROOT / "godot" / "escena_gemelo_digital.tscn"
        mjcf_file = ROOT / "godot" / "modelo_mujoco_pendulo_meta.xml"
        self.assertTrue(gd_script.exists())
        self.assertTrue(tscn_file.exists())
        self.assertTrue(mjcf_file.exists())
        tree = ET.parse(mjcf_file)
        self.assertEqual(tree.getroot().tag, "mujoco")


if __name__ == "__main__":
    unittest.main(verbosity=2)
