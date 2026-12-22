import hashlib
import json
import math
import sqlite3
import unittest
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import expm, solve_continuous_are


I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def kron_n(ops):
    res = ops[0]
    for op in ops[1:]:
        res = np.kron(res, op)
    return res


def build_ising_terms(n_qubits: int, J: float = 1.0, h: float = 0.5):
    dim = 2 ** n_qubits
    H_zz = np.zeros((dim, dim), dtype=np.complex128)
    H_x = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(n_qubits - 1):
        ops = [I2] * n_qubits
        ops[i] = Z2
        ops[i + 1] = Z2
        H_zz += J * kron_n(ops)
    for i in range(n_qubits):
        ops = [I2] * n_qubits
        ops[i] = X2
        H_x += h * kron_n(ops)
    return H_zz, H_x


def trotter_step_o1(H_zz, H_x, dt: float):
    return expm(-1j * H_zz * dt) @ expm(-1j * H_x * dt)


def trotter_step_o2(H_zz, H_x, dt: float):
    half_x = expm(-1j * H_x * (dt / 2.0))
    return half_x @ expm(-1j * H_zz * dt) @ half_x


def trotter_step_o4(H_zz, H_x, dt: float):
    p2 = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
    u_p2 = trotter_step_o2(H_zz, H_x, p2 * dt)
    u_mid = trotter_step_o2(H_zz, H_x, (1.0 - 4.0 * p2) * dt)
    return u_p2 @ u_p2 @ u_mid @ u_p2 @ u_p2


def evolve_trotter(H_zz, H_x, t: float, n_steps: int, order: int):
    if t == 0.0:
        return np.eye(H_zz.shape[0], dtype=np.complex128)
    dt = t / n_steps
    step_fn = {1: trotter_step_o1, 2: trotter_step_o2, 4: trotter_step_o4}[order]
    U_step = step_fn(H_zz, H_x, dt)
    return np.linalg.matrix_power(U_step, n_steps)


class TestConvergenciaMultiescala(unittest.TestCase):
    def test_01_integridad_archivos_y_licencias(self):
        knowledge_dir = Path("/workspace/knowledge") if Path("/workspace/knowledge").exists() else Path(__file__).resolve().parents[1]
        notices = knowledge_dir / "THIRD_PARTY_NOTICES.md"
        self.assertTrue(notices.exists())
        text = notices.read_text(encoding="utf-8")
        self.assertIn("MIT", text)
        self.assertIn("CC BY 4.0", text)
        self.assertIn("GNU GPL-2.0", text)
        self.assertIn("meep_aislado_runner.py", text)
        for forbidden in ("API_KEY=", "sk-", "ghp_", "BEGIN PRIVATE KEY"):
            self.assertNotIn(forbidden, text)

        hashes = {}
        for p in sorted(knowledge_dir.iterdir()):
            if p.is_file():
                hashes[p.name] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
        self.assertGreaterEqual(len(hashes), 1)
        print(f"\n[T01] Archivos verificados={len(hashes)}, THIRD_PARTY_NOTICES sha256={hashes['THIRD_PARTY_NOTICES.md'][1]}")

    def test_02_metamaterial_thz_y_cristalografia_batio3(self):
        k_B = 1.380649e-23
        hbar = 1.054571817e-34
        T = 0.015
        freqs_thz = np.linspace(0.5, 6.0, 12)
        eta_T = (k_B * T) / (hbar * 2.0 * np.pi * freqs_thz * 1e12)
        self.assertTrue(np.all(eta_T < 0.002))
        eta_15 = (k_B * T) / (hbar * 2.0 * np.pi * 1.5e12)
        self.assertAlmostEqual(eta_15, 2.08366e-4, places=7)

        eps_inf = 1.0
        omega = 2.0 * np.pi * freqs_thz * 1e12
        omega_p = 2.0 * np.pi * 3.0e12
        gamma = 1e11
        eps_complex = eps_inf - (omega_p ** 2) / (omega * (omega + 1j * gamma))
        self.assertLess(np.real(eps_complex[0]), 0.0)
        self.assertTrue(np.all(np.imag(eps_complex) > 0.0))

        a, c = 3.992e-8, 4.036e-8
        vol_cm3 = a * a * c
        vol_A3 = 3.992 * 3.992 * 4.036
        N_A = 6.02214076e23
        M_batio3 = 137.327 + 47.867 + 3 * 15.999
        rho_teor = M_batio3 / (N_A * vol_cm3)
        self.assertAlmostEqual(vol_A3, 64.32, delta=0.02)
        self.assertAlmostEqual(rho_teor, 6.0204, delta=0.005)
        print(f"\n[T02] eta_T(1.5THz)={eta_15:.6e}, V_BaTiO3={vol_A3:.2f} A^3, rho={rho_teor:.4f} g/cm^3")

    def test_03_cronobiologia_vdp_y_weber_fechner(self):
        mu = 0.2
        omega_c = 7.21e-5
        disc = (mu * omega_c) ** 2 - 4.0 * (omega_c ** 2)
        eig1 = (mu * omega_c + np.sqrt(disc + 0j)) / 2.0
        self.assertGreater(np.real(eig1), 0.0)

        def vdp(t, y):
            return [y[1], mu * omega_c * (1.0 - y[0] ** 2) * y[1] - (omega_c ** 2) * y[0]]

        sol = solve_ivp(vdp, (0.0, 48.0 * 3600.0), [0.1, 0.0], rtol=1e-7, atol=1e-9)
        self.assertTrue(sol.success)
        self.assertTrue(np.all(np.isfinite(sol.y)))

        def weber_fechner(t_real: float, kappa_a: float = 1.0, t0: float = 1.0) -> float:
            if not math.isfinite(t_real) or t_real < 0.0:
                raise ValueError("t_real invalido")
            return kappa_a * math.log(1.0 + t_real / t0)

        tau_60 = weber_fechner(60.0)
        self.assertAlmostEqual(tau_60, 4.11087386, places=6)
        with self.assertRaises(ValueError):
            weber_fechner(-1.0)
        with self.assertRaises(ValueError):
            weber_fechner(float("nan"))
        print(f"\n[T03] VdP steps={len(sol.t)}, Re(eig)={np.real(eig1):.3e}, tau_WF(60s)={tau_60:.6f} s")

    def test_04_suzuki_trotter_escalado_y_ruido(self):
        summary = {}
        for nq in (2, 4, 6):
            H_zz, H_x = build_ising_terms(nq, J=1.0, h=0.5)
            H = H_zz + H_x
            psi0 = np.zeros(2 ** nq, dtype=np.complex128)
            psi0[0] = 1.0

            U0 = evolve_trotter(H_zz, H_x, 0.0, 12, 4)
            self.assertAlmostEqual(float(np.abs(np.vdot(psi0, U0 @ psi0)) ** 2), 1.0, places=12)

            psi_exact = expm(-1j * H * np.pi) @ psi0
            U1 = evolve_trotter(H_zz, H_x, np.pi, 12, 1)
            U2 = evolve_trotter(H_zz, H_x, np.pi, 12, 2)
            U4 = evolve_trotter(H_zz, H_x, np.pi, 12, 4)

            err_u4 = float(np.linalg.norm(U4.conj().T @ U4 - np.eye(2 ** nq)))
            self.assertLess(err_u4, 1e-12)

            f1 = float(np.abs(np.vdot(psi_exact, U1 @ psi0)) ** 2)
            f2 = float(np.abs(np.vdot(psi_exact, U2 @ psi0)) ** 2)
            f4 = float(np.abs(np.vdot(psi_exact, U4 @ psi0)) ** 2)
            self.assertGreater((1.0 - f1) / max(1.0 - f4, 1e-16), 1e5)
            summary[nq] = (1.0 - f1, 1.0 - f2, 1.0 - f4, err_u4)

        H_zz, H_x = build_ising_terms(4, J=1.0, h=0.5)
        psi0 = np.zeros(16, dtype=np.complex128)
        psi0[0] = 1.0
        psi_ex = expm(-1j * (H_zz + H_x) * np.pi) @ psi0
        inf_8 = 1.0 - float(np.abs(np.vdot(psi_ex, evolve_trotter(H_zz, H_x, np.pi, 8, 2) @ psi0)) ** 2)
        inf_16 = 1.0 - float(np.abs(np.vdot(psi_ex, evolve_trotter(H_zz, H_x, np.pi, 16, 2) @ psi0)) ** 2)
        self.assertLess(inf_16, inf_8)
        print(f"\n[T04] 6q O4 infid={summary[6][2]:.3e}, unit_err={summary[6][3]:.3e}, O2(n=8->16)={inf_8:.3e}->{inf_16:.3e}")

    def test_05_auditoria_relativista_alcubierre_wec_nec(self):
        x, y, z, vs, R, sigma = sp.symbols("x y z vs R sigma", real=True, positive=True)
        rs = sp.sqrt(x ** 2 + y ** 2 + z ** 2 + sp.Rational(1, 10 ** 24))
        f = (sp.tanh(sigma * (rs + R)) - sp.tanh(sigma * (rs - R))) / (2 * sp.tanh(sigma * R))
        rho_sym = -(vs ** 2) / (32 * sp.pi) * (sp.diff(f, y) ** 2 + sp.diff(f, z) ** 2)

        rho_fn = sp.lambdify((x, y, z), rho_sym.subs({vs: 0.5, R: 1.0, sigma: 8.0}), "numpy")
        grid = np.linspace(-2.0, 2.0, 33)
        X, Y, Z = np.meshgrid(grid, grid, grid, indexing="ij")
        rho_vals = rho_fn(X, Y, Z)
        self.assertTrue(np.all(np.isfinite(rho_vals)))
        rho_min = float(np.min(rho_vals))
        wec_viol_pct = float(np.mean(rho_vals < -1e-6) * 100.0)

        self.assertAlmostEqual(rho_min, -0.039789, delta=1e-4)
        self.assertGreater(wec_viol_pct, 10.0)
        self.assertLess(wec_viol_pct, 25.0)
        print(f"\n[T05] Alcubierre 33^3: rho_min={rho_min:.6f}, violacion_WEC={wec_viol_pct:.2f}%")

    def test_06_control_lqr_lora_y_sqlite_cb(self):
        A = np.array([[0.0, 1.0], [-1.0, -0.2]])
        B = np.array([[0.0], [1.0]])
        Q = np.diag([10.0, 1.0])
        R = np.array([[0.5]])
        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.solve(R, B.T @ P)
        eigs = np.linalg.eigvals(A - B @ K)
        self.assertTrue(np.all(np.real(eigs) < 0.0))

        P_lora = 2 * 16 * 4096 * 32 * 4
        self.assertEqual(P_lora, 16_777_216)

        db = sqlite3.connect(":memory:", isolation_level=None)
        db.execute("CREATE TABLE cb (provider TEXT PRIMARY KEY, state TEXT, failures INTEGER)")
        db.execute("INSERT INTO cb VALUES ('openai', 'CLOSED', 0)")
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE cb SET failures = failures + 1, state = 'OPEN' WHERE provider = 'openai'")
        db.execute("COMMIT")
        state = db.execute("SELECT state, failures FROM cb WHERE provider = 'openai'").fetchone()
        self.assertEqual(state, ("OPEN", 1))

        with self.assertRaises(ValueError):
            json.dumps({"val": float("nan")}, allow_nan=False)
        payload = {"status": "ok", "rho_min": -0.039789}
        self.assertEqual(json.loads(json.dumps(payload, allow_nan=False)), payload)
        print(f"\n[T06] LQR K={K.ravel().round(4).tolist()}, P_LoRA={P_lora}, SQLite_CB={state}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
