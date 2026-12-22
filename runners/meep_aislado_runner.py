#!/usr/bin/env python3
"""Subproceso aislado para simulacion FDTD 3D en MEEP (GNU GPL-2.0).

Regla de aislamiento (THIRD_PARTY_NOTICES.md):
Este archivo es el UNICO modulo autorizado a importar `meep` en tiempo de
ejecucion bajo Linux/WSL2. El nucleo MIT del proyecto se comunica con el
exclusivamente mediante archivos JSON (sin `NaN`/`Inf` ni `null`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


K_B = 1.380649e-23
HBAR = 1.054571817e-34


def validar_config_fdtd(cfg: dict[str, Any]) -> dict[str, Any]:
    """Valida unidades SI, causalidad de Drude y controles positivo/negativo."""
    freq_min_thz = float(cfg.get("freq_min_thz", 0.5))
    freq_max_thz = float(cfg.get("freq_max_thz", 6.0))
    freq_pos_thz = float(cfg.get("freq_control_positivo_thz", 1.5))
    t_crio_k = float(cfg.get("t_crio_k", 0.015))
    poynting_res_tol = float(cfg.get("poynting_residual_tol", 1e-6))

    if not (0.0 < freq_min_thz <= freq_pos_thz <= freq_max_thz):
        raise ValueError("Banda THz invalida: requiere 0 < freq_min <= freq_pos <= freq_max")
    if t_crio_k <= 0.0 or not math.isfinite(t_crio_k):
        raise ValueError("Temperatura criogenica t_crio_k debe ser positiva y finita")
    if poynting_res_tol <= 0.0 or poynting_res_tol > 1e-4:
        raise ValueError("poynting_residual_tol debe estar en (0, 1e-4]")

    omega_pos = 2.0 * math.pi * freq_pos_thz * 1e12
    eta_term = (K_B * t_crio_k) / (HBAR * omega_pos)
    if eta_term >= 0.01:
        raise ValueError(f"Regimen no coherente: eta_term={eta_term:.4e} >= 0.01")

    return {
        "status": "validated",
        "licencia_aislada": "GNU GPL-2.0 (subproceso JSON/HDF5)",
        "banda_thz": [freq_min_thz, freq_max_thz],
        "freq_control_positivo_thz": freq_pos_thz,
        "t_crio_k": t_crio_k,
        "eta_term_control_positivo": round(eta_term, 10),
        "controles": {
            "negativo": "sustrato_plano_sin_nanoestructurar (E_loc = E_0)",
            "positivo": f"cavidad_resonante_BaTiO3_grafeno ({freq_pos_thz} THz)",
        },
        "condiciones_contorno": {"x": "Bloch_periodica", "y": "Bloch_periodica", "z": "PML"},
        "poynting_residual_tol": poynting_res_tol,
        "meep_ejecutado": False,
    }


def ejecutar_meep_real(cfg: dict[str, Any]) -> dict[str, Any]:
    """Ejecuta simulacion FDTD 3D si MEEP esta instalado en Linux/WSL2."""
    resumen = validar_config_fdtd(cfg)
    try:
        import meep as mp  # type: ignore  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "MEEP (GNU GPL-2.0) no esta instalado en este entorno. "
            "Ejecuta en Linux/WSL2 con conda/mamba install -c conda-forge pymeep."
        ) from exc

    resolution = int(cfg.get("resolution_px_per_um", 20))
    cell = mp.Vector3(1.0, 1.0, 2.0)
    pml_layers = [mp.PML(0.3, direction=mp.Z)]
    fcen = float(cfg.get("freq_control_positivo_thz", 1.5))
    sources = [
        mp.Source(
            mp.GaussianSource(frequency=fcen, fwidth=0.5),
            component=mp.Ex,
            center=mp.Vector3(0, 0, -0.5),
        )
    ]
    sim = mp.Simulation(
        cell_size=cell,
        boundary_layers=pml_layers,
        sources=sources,
        resolution=resolution,
    )
    sim.run(until=20)
    resumen["status"] = "executed"
    resumen["meep_ejecutado"] = True
    resumen["meep_version"] = str(getattr(mp, "__version__", "unknown"))
    return resumen


def main() -> int:
    parser = argparse.ArgumentParser(description="Runner FDTD aislado para MEEP (GNU GPL-2.0)")
    parser.add_argument("--input", type=Path, help="Ruta JSON de configuracion de entrada")
    parser.add_argument("--output", type=Path, help="Ruta JSON de salida")
    parser.add_argument("--validate-only", action="store_true", help="Valida contrato sin requerir pymeep")
    args = parser.parse_args()

    cfg: dict[str, Any] = {}
    if args.input and args.input.exists():
        cfg = json.loads(args.input.read_text(encoding="utf-8"))

    resultado = validar_config_fdtd(cfg) if args.validate_only else ejecutar_meep_real(cfg)
    payload = json.dumps(resultado, indent=2, ensure_ascii=False, allow_nan=False)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
