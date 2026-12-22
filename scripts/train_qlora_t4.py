"""Script de entrenamiento QLoRA 4-bit para AGsGPT en GPU NVIDIA T4 (Google Colab / Linux).

Autoria: Lazaro Lopez Paz (El Prat de Llobregat, Barcelona, Espana)
Licencia: MIT
Uso:
  - Validacion local en CPU (sin GPU): python scripts/train_qlora_t4.py --dry-run
  - Entrenamiento real en Colab T4:    python scripts/train_qlora_t4.py --config configs/config_lora_agsgpt_t4.yaml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import yaml


def assert_no_null_or_nan(obj: Any, path: str = "root") -> None:
    """Valida recursivamente que no existan valores None/null ni NaN/Inf."""
    if obj is None:
        raise ValueError(f"Valor null prohibido encontrado en {path}")
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Valor float no finito (NaN/Inf) en {path}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_null_or_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_null_or_nan(v, f"{path}[{i}]")


def load_and_validate_dataset(dataset_path: Path, expected_scenarios: int, strict_no_null: bool) -> list[dict]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"No se encuentra el dataset: {dataset_path}")

    records: list[dict] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        if strict_no_null:
            assert_no_null_or_nan(item, f"linea_{line_no}")
        rec_id = item.get("id", f"line_{line_no}")
        if rec_id in seen_ids:
            raise ValueError(f"ID duplicado en dataset: {rec_id}")
        seen_ids.add(rec_id)
        if "messages" not in item or not isinstance(item["messages"], list) or len(item["messages"]) < 2:
            raise ValueError(f"Formato 'messages' invalido en linea {line_no}")
        records.append(item)

    if len(records) != expected_scenarios:
        raise ValueError(f"Se esperaban {expected_scenarios} escenarios, pero se leyeron {len(records)}")
    return records


def run_training(config_path: Path, dry_run: bool = False) -> None:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if cfg["training"].get("bf16", False):
        raise ValueError("NVIDIA T4 no soporta bf16 nativo; config debe tener bf16: false")
    if not cfg["training"].get("fp16", False):
        raise ValueError("NVIDIA T4 requiere fp16: true")

    ds_cfg = cfg["dataset"]
    records = load_and_validate_dataset(
        Path(ds_cfg["path"]),
        int(ds_cfg["expected_scenarios"]),
        bool(ds_cfg.get("strict_no_null", True)),
    )
    print(f"[OK] Config y dataset validados: {len(records)} escenarios sin null/NaN.")
    print(f"[OK] Modelo base: {cfg['model']['base_model']} | r={cfg['lora']['r']} | fp16={cfg['training']['fp16']} | bf16={cfg['training']['bf16']}")

    if dry_run:
        print("[DRY-RUN] Validacion completada en CPU sin cargar pesos en GPU.")
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("Se requiere una GPU CUDA (ej. NVIDIA T4 en Google Colab) para ejecutar el entrenamiento.")

    m_cfg = cfg["model"]
    l_cfg = cfg["lora"]
    t_cfg = cfg["training"]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(m_cfg["load_in_4bit"]),
        bnb_4bit_quant_type=m_cfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=bool(m_cfg["bnb_4bit_use_double_quant"]),
    )

    tokenizer = AutoTokenizer.from_pretrained(m_cfg["base_model"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        m_cfg["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    def format_chat(example: dict) -> dict:
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
        return {"text": text}

    hf_dataset = Dataset.from_list(records).map(format_chat)

    peft_config = LoraConfig(
        r=int(l_cfg["r"]),
        lora_alpha=int(l_cfg["lora_alpha"]),
        lora_dropout=float(l_cfg["lora_dropout"]),
        bias=l_cfg["bias"],
        task_type=l_cfg["task_type"],
        target_modules=list(l_cfg["target_modules"]),
    )

    sft_args = SFTConfig(
        output_dir=t_cfg["output_dir"],
        num_train_epochs=int(t_cfg["num_train_epochs"]),
        per_device_train_batch_size=int(t_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(t_cfg["gradient_accumulation_steps"]),
        learning_rate=float(t_cfg["learning_rate"]),
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        warmup_ratio=float(t_cfg["warmup_ratio"]),
        logging_steps=int(t_cfg["logging_steps"]),
        save_strategy=t_cfg["save_strategy"],
        bf16=False,
        fp16=True,
        optim=t_cfg["optim"],
        max_seq_length=int(t_cfg["max_seq_length"]),
        dataset_text_field="text",
        seed=int(t_cfg["seed"]),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=hf_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=sft_args,
    )
    trainer.train()
    trainer.model.save_pretrained(t_cfg["output_dir"])
    tokenizer.save_pretrained(t_cfg["output_dir"])
    print(f"[OK] Adaptador QLoRA guardado en: {t_cfg['output_dir']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenamiento QLoRA T4 para AGsGPT")
    parser.add_argument("--config", type=Path, default=Path("configs/config_lora_agsgpt_t4.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="Valida config y dataset en CPU sin GPU")
    args = parser.parse_args()
    run_training(args.config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
