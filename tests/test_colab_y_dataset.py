"""Pruebas de verificacion para dataset de 40 escenarios, script QLoRA T4 y cuaderno Colab."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestColabYDataset(unittest.TestCase):
    def test_01_dataset_40_escenarios_sin_null(self):
        ds_path = ROOT / "data" / "dataset_lora_40_escenarios.jsonl"
        self.assertTrue(ds_path.exists(), "Falta data/dataset_lora_40_escenarios.jsonl")
        lines = [ln for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 40)

        ids = set()
        for ln in lines:
            self.assertNotIn(": null", ln)
            self.assertNotIn(":null", ln)
            obj = json.loads(ln)
            ids.add(obj["id"])
            self.assertEqual(len(obj["messages"]), 3)
            assistant_json = json.loads(obj["messages"][2]["content"])
            self.assertIn("nivel_evidencia", assistant_json)
        self.assertEqual(len(ids), 40)

    def test_02_script_train_qlora_ast_y_dry_run(self):
        script = ROOT / "scripts" / "train_qlora_t4.py"
        self.assertTrue(script.exists())
        ast.parse(script.read_text(encoding="utf-8"), filename=str(script))

        cfg = ROOT / "configs" / "config_lora_agsgpt_t4.yaml"
        if cfg.exists():
            proc = subprocess.run(
                [sys.executable, str(script), "--config", str(cfg), "--dry-run"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("[DRY-RUN]", proc.stdout)

    def test_03_notebook_colab_valido(self):
        nb_path = ROOT / "notebooks" / "entrenar_agsgpt_qlora_t4.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)
        full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("train_qlora_t4.py", full_src)
        self.assertIn("nvidia-smi", full_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
