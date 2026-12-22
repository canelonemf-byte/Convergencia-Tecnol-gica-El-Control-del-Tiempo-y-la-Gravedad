# Gemelo Digital Abierto: MuJoCo + Godot Engine + AGsGPT (Opción D)

Este módulo implementa la transición práctica desde los diagramas conceptuales en **Unreal Engine (UE5/UE6)** hacia una arquitectura abierta, reproducible y ejecutable hoy con **MuJoCo (Apache 2.0)**, **Godot Engine 4.x (MIT)**, control óptimo **LQR**, **inferencia bayesiana hacia adelante** y el servicio **FastAPI** (`agsgpt · Opción D`).

## Equivalencia Práctica (UE5/UE6 -> Arquitectura Abierta)

| Dominio físico / visual | Diseño conceptual UE5/UE6 | Implementación abierta verificada | Nivel de evidencia |
| :--- | :--- | :--- | :--- |
| Dinámica multicuerpo y estabilización | `Chaos Physics Solver` (`Set Vector Gravity Override`) | `godot/modelo_mujoco_pendulo_meta.xml` + `LQRController` en `app/gemelo_digital_abierto.py` (`Re[eig(A-BK)] < 0`) | `[MODELO]` / `[VERIFICADO]` |
| Escala temporal de escena | `Global Time Dilation` (`CustomTimeDilation`) | `Engine.time_scale` en `godot/gemelo_digital_receptor.gd` con curva `dt * ln(1 + k * nu_meta) / ln(a)` | `[MODELO]` |
| Predicción bajo incertidumbre | `Niagara VFX Temporal Ray-Tracing` / `FutureStateQuery()` | `actualizar_inferencia_bayesiana()` (`P(H_i \| D)`) sin retrocausalidad | `[VERIFICADO]` |
| Propiedades de metamateriales | `Nanite` + `Lumen` | Tablas precalculadas (`S21`, `E_loc` desde MEEP aislado / COD / OQMD) + `godot/escena_gemelo_digital.tscn` | `[VERIFICADO]` / `[MODELO]` |

## Ejecución y pruebas

1. **Pruebas unitarias e integración (Fase 2 + Fase 4 + Gemelo Digital):**
   ```bash
   python tests/test_entrega_fase2_fase4.py
   python tests/test_gemelo_digital_abierto.py
   ```
2. **Arranque del servicio FastAPI:**
   ```bash
   uvicorn app.ags_servicio_multiagente_v3:app --host 127.0.0.1 --port 8000
   ```
3. **Conexión en Godot Engine 4.x:**
   Importa la carpeta `godot/`, abre `escena_gemelo_digital.tscn` y ejecuta la escena (`F5`) mientras el servicio FastAPI está activo en el puerto `8000`.
