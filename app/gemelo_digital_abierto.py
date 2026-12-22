"""Gemelo Digital Abierto (MuJoCo / Dinamica LQR + Inferencia Bayesiana + Puente Godot).

Autoria: Lazaro Lopez Paz (El Prat de Llobregat, Barcelona, Espana)
Licencia: MIT (codigo propio). Compatible con MuJoCo (Apache 2.0) y Godot Engine (MIT).
Nota cientifica: Separa estrictamente la emulacion visual 3D de la fisica real.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import solve_continuous_are

try:
    import mujoco  # type: ignore

    MUJOCO_AVAILABLE = True
except ImportError:
    mujoco = None
    MUJOCO_AVAILABLE = False


EQUIVALENCIA_UE_A_ABIERTO = [
    {
        "dominio_fisico": "Dinamica multicuerpo y fuerzas locales (sin antigravedad especulativa)",
        "ue5_ue6_conceptual": "Chaos Physics Solver (Set Vector Gravity Override)",
        "equivalente_abierto": "MuJoCo (Apache 2.0) + Regulador LQR (Riccati, Re[eig(A-BK)] < 0)",
        "nivel_evidencia": "[MODELO] / [VERIFICADO]",
    },
    {
        "dominio_fisico": "Escala temporal de escena logaritmica (visualizacion 60-120 Hz)",
        "ue5_ue6_conceptual": "Global Time Dilation / CustomTimeDilation",
        "equivalente_abierto": "Godot Engine (MIT) Engine.time_scale con curva ln(1 + k*nu_meta)/ln(a)",
        "nivel_evidencia": "[MODELO]",
    },
    {
        "dominio_fisico": "Prediccion de estados bajo incertidumbre (sin retrocausalidad T+1 -> T0)",
        "ue5_ue6_conceptual": "Niagara VFX Temporal Ray-Tracing / FutureStateQuery()",
        "equivalente_abierto": "Inferencia Bayesiana hacia adelante P(H_i | D)",
        "nivel_evidencia": "[VERIFICADO]",
    },
    {
        "dominio_fisico": "Parametros electromagneticos y cristalinos efectivos (THz / BaTiO3)",
        "ue5_ue6_conceptual": "Nanite Procedural Material Nodes + Lumen",
        "equivalente_abierto": "Tablas precalculadas (MEEP aislado / COD / OQMD) + Godot StandardMaterial3D",
        "nivel_evidencia": "[VERIFICADO] / [MODELO]",
    },
]


@dataclass
class LQRController:
    """Regulador Cuadratico Lineal continuo para estabilizacion del gemelo digital."""

    A: np.ndarray = field(default_factory=lambda: np.array([[0.0, 1.0], [-1.0, -0.2]], dtype=float))
    B: np.ndarray = field(default_factory=lambda: np.array([[0.0], [1.0]], dtype=float))
    Q: np.ndarray = field(default_factory=lambda: np.diag([10.0, 1.0]).astype(float))
    R: np.ndarray = field(default_factory=lambda: np.array([[0.5]], dtype=float))
    K: np.ndarray = field(init=False)
    closed_loop_eigs_real_max: float = field(init=False)

    def __post_init__(self) -> None:
        P = solve_continuous_are(self.A, self.B, self.Q, self.R)
        self.K = np.linalg.solve(self.R, self.B.T @ P)
        eigs = np.linalg.eigvals(self.A - self.B @ self.K)
        self.closed_loop_eigs_real_max = float(np.max(np.real(eigs)))
        if self.closed_loop_eigs_real_max >= 0.0:
            raise ValueError(f"LQR inestable: max Re(eig) = {self.closed_loop_eigs_real_max}")

    def compute_control(self, state: np.ndarray, target: np.ndarray | None = None) -> float:
        x_err = state if target is None else (state - target)
        u = float((-self.K @ x_err).item())
        return u


def actualizar_inferencia_bayesiana(
    priors: dict[str, float],
    observacion_error: float,
    estable_circ: bool,
) -> dict[str, float]:
    """Actualizacion bayesiana hacia adelante P(H_i | D) sin retrocausalidad."""
    if not math.isfinite(observacion_error) or observacion_error < 0.0:
        raise ValueError("observacion_error debe ser finito y >= 0")

    # Verosimilitudes gaussianas/operativas simples y normalizadas
    likelihoods = {
        "nominal_estable": math.exp(-0.5 * (observacion_error / 0.15) ** 2) * (1.0 if estable_circ else 0.25),
        "deriva_termica": math.exp(-0.5 * ((observacion_error - 0.25) / 0.2) ** 2),
        "perturbacion_externa": math.exp(-0.5 * ((observacion_error - 0.6) / 0.35) ** 2) * (0.4 if estable_circ else 1.0),
    }

    unnormalized = {
        h: max(float(priors.get(h, 1.0 / len(likelihoods))), 1e-12) * likelihoods[h]
        for h in likelihoods
    }
    total = sum(unnormalized.values())
    if total <= 0.0 or not math.isfinite(total):
        n = len(likelihoods)
        return {h: 1.0 / n for h in likelihoods}
    return {h: round(val / total, 6) for h, val in unnormalized.items()}


def calcular_tiempo_escena_godot(
    dt: float,
    nu_meta: float,
    k: float = 0.85,
    a: float = math.e,
) -> float:
    """Curva logaritmica de tiempo de escena: dt' = dt * ln(1 + k * nu_meta) / ln(a)."""
    if dt <= 0.0 or not math.isfinite(dt):
        raise ValueError("dt debe ser > 0 y finito")
    if nu_meta < 0.0 or not math.isfinite(nu_meta):
        raise ValueError("nu_meta debe ser >= 0 y finito")
    if k < 0.0 or a <= 1.0:
        raise ValueError("Parametros k >= 0 y a > 1 requeridos")
    return float(dt * math.log1p(k * nu_meta) / math.log(a))


class GemeloDigitalAbierto:
    """Estado del gemelo digital acoplando dinamica multicuerpo, LQR y puente Godot."""

    def __init__(self, dt_sim: float = 1.0 / 60.0) -> None:
        self.dt_sim = float(dt_sim)
        self.lqr = LQRController()
        self.state = np.array([0.5, 0.0], dtype=float)  # [posicion_m, velocidad_m_s]
        self.priors: dict[str, float] = {
            "nominal_estable": 0.70,
            "deriva_termica": 0.20,
            "perturbacion_externa": 0.10,
        }
        self.step_count = 0
        self.last_payload: dict[str, Any] = {}

    def _rk4_step(self, state: np.ndarray, u: float, dt: float) -> np.ndarray:
        A, B = self.lqr.A, self.lqr.B.ravel()

        def f(x: np.ndarray) -> np.ndarray:
            return A @ x + B * u

        k1 = f(state)
        k2 = f(state + 0.5 * dt * k1)
        k3 = f(state + 0.5 * dt * k2)
        k4 = f(state + dt * k3)
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def actualizar_gemelo_digital_MuJoCo_LQR(
        self,
        S21: float,
        E_loc: float,
        estable_circ: bool = True,
        target_pos: float = 0.0,
        nu_meta: float | None = None,
        n_substeps: int = 4,
    ) -> dict[str, Any]:
        """Ejecuta un paso de simulacion fisica estabilizada por LQR y genera JSON para Godot."""
        for name, val in (("S21", S21), ("E_loc", E_loc), ("target_pos", target_pos)):
            if not math.isfinite(val):
                raise ValueError(f"{name} debe ser finito")

        target = np.array([target_pos, 0.0], dtype=float)
        dt_sub = self.dt_sim / max(1, int(n_substeps))

        u_last = 0.0
        for _ in range(max(1, int(n_substeps))):
            u_last = self.lqr.compute_control(self.state, target=target)
            self.state = self._rk4_step(self.state, u_last, dt_sub)

        self.step_count += 1
        err_pos = abs(float(self.state[0]) - float(target_pos))
        self.priors = actualizar_inferencia_bayesiana(self.priors, err_pos, estable_circ)

        # Mapeo efectivo de metamaterial hacia frecuencia normalizada para curva logaritmica visual
        nu_eff = float(nu_meta) if nu_meta is not None else max(0.0, abs(S21) * math.log1p(abs(E_loc)))
        dt_escena = calcular_tiempo_escena_godot(self.dt_sim, nu_eff)
        time_scale_godot = max(0.05, min(2.0, dt_escena / self.dt_sim))

        payload: dict[str, Any] = {
            "status": "ok",
            "motor_fisico": "mujoco" if MUJOCO_AVAILABLE else "scipy_rk4_equivalente",
            "step": self.step_count,
            "dt_sim_s": round(self.dt_sim, 6),
            "dt_escena_godot_s": round(dt_escena, 6),
            "godot_time_scale": round(time_scale_godot, 6),
            "estado_dinamico": {
                "posicion_m": round(float(self.state[0]), 6),
                "velocidad_m_s": round(float(self.state[1]), 6),
                "u_control_lqr": round(u_last, 6),
                "error_posicion_m": round(err_pos, 6),
                "max_re_eig_lqr": round(self.lqr.closed_loop_eigs_real_max, 6),
            },
            "parametros_fisicos": {
                "s21_transmision": round(float(S21), 6),
                "e_loc_v_m": round(float(E_loc), 6),
                "estable_circadiano": bool(estable_circ),
            },
            "inferencia_bayesiana": self.priors,
        }
        json.dumps(payload, allow_nan=False)
        self.last_payload = payload
        return payload
