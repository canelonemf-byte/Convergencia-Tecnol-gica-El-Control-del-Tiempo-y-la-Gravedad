# Avisos de Terceros y Atribución de Fuentes Abiertas (`THIRD_PARTY_NOTICES.md`)

**Proyecto:** Plataforma Multiescala de Convergencia Computacional y Orquestación `AGsGPT` (Opción D)  
**Autoría principal:** Lázaro López Paz (El Prat de Llobregat, Barcelona, España) · ORCID: `0000-0001-8601-1963` · GitHub: [`canelonemf-byte`](https://github.com/canelonemf-byte/agsgpt), con asistencia de inteligencia artificial.  
**Licencia del código propio:** MIT (ver `LICENSE`).  
**Licencia de la documentación propia:** CC BY 4.0.

Este documento recopila las atribuciones, licencias, autores, DOIs y condiciones de uso de las fuentes abiertas verificadas en el cuaderno del proyecto, garantizando trazabilidad completa, ausencia de plagio y cumplimiento legal.

---

## 1. Datos y Modelos en Dominio Público (`CC0 1.0`)
*(Sin restricciones de copyright; se incluye referencia científica para trazabilidad).*

| Recurso | Institución / Mantenedor | Licencia | Enlace / Referencia |
| :--- | :--- | :--- | :--- |
| **Crystallography Open Database (COD)** | COD / North American Mirror | **CC0 1.0 (Dominio Público)** | https://www.crystallography.net/ · https://nanocrystallography.research.pdx.edu/databases/ |
| **BioModels** | Earlham Institute & Laboratory for Systems Medicine (Univ. of Florida) / EMBL-EBI | **CC0 1.0 (Dominio Público)** | https://www.ebi.ac.uk/biomodels/ · Malik-Sheriff et al., *Nucl. Acids Res.* 48(D1), D407 (2020) |

---

## 2. Datos, APIs y Artículos bajo Atribución (`CC BY 4.0`) y Acceso Abierto
*(Uso libre y comercial permitido manteniendo la atribución explícita).*

| Recurso | Autores / Organización | Licencia | Enlace / Cita obligatoria |
| :--- | :--- | :--- | :--- |
| **The Open Quantum Materials Database (OQMD) vía OPTIMADE** | PSDI / OQMD | **CC BY 4.0** | https://resources.psdi.ac.uk/data/optimade-oqmd-oqmd · https://oqmd.org/optimade/ |
| **Materials Project** | Lawrence Berkeley National Laboratory (LBNL) | **CC BY 4.0** | https://next-gen.materialsproject.org/ |
| **UniProtKB REST API** | UniProt Consortium (EMBL-EBI, SIB, PIR) | **CC BY 4.0** | https://www.uniprot.org/api-documentation/uniprotkb |
| **Optimal-order Trotter-Suzuki decomposition for quantum simulation on noisy quantum computers** | A. A. Avtandilyan & W. V. Pogosov (MIPT / VNIIA / RAS) | **CC BY 4.0** | https://arxiv.org/abs/2405.01131 (arXiv:2405.01131v3, 2024) |
| **AFLOW — Automatic FLOW for Materials Discovery** | Center for Extreme Materials, Duke University | **Acceso Abierto** | https://www.aflowlib.org/ |
| **The Einstein Toolkit** | Comunidad Einstein Toolkit (NSF) | **Código Abierto Comunitario** | https://einsteintoolkit.org/ |

---

## 3. Software bajo Licencias Permisivas (`MIT`, `Apache 2.0`, `BSD`)
*(Compatibles con el núcleo MIT del proyecto; se conservan los avisos de copyright originales).*

### 3.1 Computación Cuántica y Química Computacional
* **Qiskit (`suzuki_trotter.py`)** — *Apache License 2.0* — `(C) Copyright IBM 2021` — https://github.com/Qiskit/qiskit
* **PennyLane** — *Apache License 2.0* — Ville Bergholm et al., *arXiv:1811.04968* (2018) — https://github.com/PennyLaneAI/pennylane
* **Suzuki-Trotter-Evolver** — *Apache License 2.0* — Christopher K. Long — https://github.com/Christopher-K-Long/Suzuki-Trotter-Evolver
* **PySCF** — *Apache License 2.0* — Qiming Sun et al., *J. Chem. Phys.* 165, 102502 (2026), DOI: `10.1063/5.0337441` — https://github.com/pyscf/pyscf
* **QuTiP** — *BSD 3-Clause License* — A. Pitchford, C. Granade, P. D. Nation, J. R. Johansson et al. — https://github.com/qutip/qutip
* **RDKit** — *BSD 3-Clause License* — Greg Landrum & RDKit Contributors — https://github.com/rdkit/rdkit

### 3.2 Relatividad Numérica y Auditoría de Métricas
* **EinsteinPy** — *MIT License* — Shreyas Bapat et al. (2021), DOI: `10.5281/zenodo.2582387` — https://github.com/einsteinpy/einsteinpy
* **warpax** — *MIT License* — An Thai Le (2026), *Observer-robust energy condition verification for warp drive spacetimes*, arXiv:2602.18023 / arXiv:2605.25417 — https://github.com/anindex/warpax
* **NRPy+** — *BSD 2-Clause License* — Zachariah B. Etienne et al. — https://github.com/nrpy/nrpy

### 3.3 Gemelo Digital, Física y Metamateriales (Wrappers)
* **Godot Engine** — *MIT License* — Godot Engine Contributors — https://github.com/godotengine/godot
* **MuJoCo** — *Apache License 2.0* (código, DeepMind Technologies Limited 2021) / *CC BY 4.0* (documentación) — Todorov, Erez & Tassa (2012), DOI: `10.1109/IROS.2012.6386109` — https://github.com/google-deepmind/mujoco
* **meep-metamaterials** — *MIT License* — Marc de Miguel (`marcdmc`) — https://github.com/marcdmc/meep-metamaterials *(Nota: el envoltorio es MIT, pero requiere MEEP en tiempo de ejecución; ver Sección 4).*

### 3.4 Multi-Agentes, Orquestación y Fine-Tuning LoRA / QLoRA
* **AGsGPT · Opción D** — *MIT License* (código) / *CC BY 4.0* (docs) — Lázaro López Paz — https://github.com/canelonemf-byte/agsgpt
* **LangGraph** — *MIT License* — LangChain AI — https://github.com/langchain-ai/langgraph
* **CrewAI** — *MIT License* — CrewAI Inc. — https://github.com/crewAIInc/crewAI
* **Microsoft Agent Framework** — *MIT License* — Microsoft (sucesor recomendado de `AutoGen`, archivado) — https://github.com/microsoft/agent-framework
* **Hugging Face PEFT** — *Apache License 2.0* — Hugging Face — https://github.com/huggingface/peft
* **LLaMA-Factory** — *Apache License 2.0* — `hiyouga` — https://github.com/hiyouga/LlamaFactory
* **Unsloth (core)** — *Apache License 2.0* — Unsloth AI — https://github.com/unslothai/unsloth *(Nota: únicamente el núcleo es Apache 2.0; la interfaz Studio UI usa AGPL-3.0 y queda excluida).*
* **Axolotl / TRL / DeepSpeed** — *Apache License 2.0* — https://github.com/axolotl-ai-cloud/axolotl · https://github.com/huggingface/trl · https://github.com/deepspeedai/DeepSpeed
* **bitsandbytes / qlora** — *MIT License* — https://github.com/bitsandbytes-foundation/bitsandbytes · https://github.com/artidoro/qlora

---

## 4. Aislamiento Obligatorio de Software Copyleft (`GNU GPL-2.0`) y Exclusiones

1. **MEEP (`NanoComp/meep`) — `GNU GPL-2.0`:**
   * Cita académica solicitada por los autores: A. Oskooi, D. Roundy, M. Ibanescu, P. Bermel, J. D. Joannopoulos, and S. G. Johnson, *Computer Physics Communications* **181**, 687–702 (2010), DOI: `10.1016/j.cpc.2009.11.008` — https://github.com/NanoComp/meep.
   * **Regla de aislamiento:** Para evitar la contaminación copyleft sobre los módulos **MIT / Apache 2.0** del proyecto, ningún archivo Python del núcleo importa `meep` directamente. Toda ejecución FDTD se realiza mediante un subproceso o contenedor externo independiente (`meep_aislado_runner.py`) que intercambia únicamente especificaciones y resultados en formato JSON/HDF5.
2. **Componentes excluidos del núcleo MIT:**
   * **AGPL-3.0 / GPL-3.0:** Unsloth Studio UI (`AGPL-3.0`), WeClone (`AGPL-3.0`), Stable-Diffusion WebUI de terceros (`GPL-3.0`).
   * **Fair-Code / Propietarios / Obsoletos:** `n8n` (*Sustainable Use License*, no OSI), módulos comerciales `ee` de Sim/Mastra, Unreal Engine 5/6 (propietario), `AutoGen` (archivado) y `torchtune` (sin mantenimiento).
