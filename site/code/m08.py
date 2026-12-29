"""Модул 8: SFT, DPO и GRPO со TRL и LoRA на Qwen3-0.6B (6 до 8 GB VRAM).
Пуштање: uv add torch transformers trl peft datasets
         uv run python m08.py sft | dpo | grpo
Пред тоа подготви data/sft.jsonl, data/dpo.jsonl и data/grpo.jsonl (формати подолу).
"""
import json
import re
import sys

from datasets import load_dataset
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

BASE = "Qwen/Qwen3-0.6B"
LORA = LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
mode = sys.argv[1] if len(sys.argv) > 1 else "sft"

if mode == "sft":
    # {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
    ds = load_dataset("json", data_files="data/sft.jsonl", split="train")
    cfg = SFTConfig(output_dir="runs/sft", learning_rate=2e-4, num_train_epochs=2, per_device_train_batch_size=4,
                    gradient_accumulation_steps=4, assistant_only_loss=True, max_length=1024, bf16=True,
                    gradient_checkpointing=True, logging_steps=10, report_to="tensorboard")
    SFTTrainer(BASE, args=cfg, train_dataset=ds, peft_config=LORA).train()

elif mode == "dpo":
    # {"prompt": [...messages], "chosen": [{"role":"assistant",...}], "rejected": [{"role":"assistant",...}]}
    ds = load_dataset("json", data_files="data/dpo.jsonl", split="train")
    cfg = DPOConfig(output_dir="runs/dpo", learning_rate=5e-5,  # LoRA: околу 10x поголем од full fine-tuning DPO (5e-6)
                    beta=0.1, num_train_epochs=1,
                    per_device_train_batch_size=2, gradient_accumulation_steps=8, bf16=True,
                    gradient_checkpointing=True, logging_steps=10, report_to="tensorboard")
    # Со peft_config, референтниот модел е базата без адаптер, без втора копија
    DPOTrainer(BASE, args=cfg, train_dataset=ds, peft_config=LORA).train()

elif mode == "grpo":
    # {"prompt": [{"role":"user","content":"Декодирај METAR ... во JSON"}], "answer": "{...точен JSON...}"}
    ds = load_dataset("json", data_files="data/grpo.jsonl", split="train")

    def json_reward(completions, answer, **kw):
        out = []
        for comp, ans in zip(completions, answer):
            text = comp[0]["content"] if isinstance(comp, list) else comp
            m = re.search(r"\{.*\}", text, re.S)
            try:
                pred, gold = json.loads(m.group(0)), json.loads(ans)
            except Exception:
                out.append(0.0); continue
            fields = [k for k in gold]
            acc = sum(pred.get(k) == gold[k] for k in fields) / len(fields)
            out.append(1.0 if acc == 1.0 else 0.2 * (acc > 0) + 0.6 * acc)  # строга награда, без hacking
        return out

    cfg = GRPOConfig(output_dir="runs/grpo", learning_rate=2e-5,  # RL со LoRA: почни ниско, следи ја наградата
                     num_generations=4,
                     per_device_train_batch_size=4, gradient_accumulation_steps=4, max_completion_length=256,
                     bf16=True, gradient_checkpointing=True, logging_steps=5, report_to="tensorboard")
    GRPOTrainer(BASE, reward_funcs=json_reward, args=cfg, train_dataset=ds, peft_config=LORA).train()
