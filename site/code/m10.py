"""Модул 10: квантизација рачно (int8 по тензор, канал и група, NF4), и QLoRA тренинг со TRL.
Пуштање: uv add torch transformers peft trl bitsandbytes datasets scipy
         uv run python m10.py           (само квантизација, работи и на CPU)
         uv run python m10.py train     (QLoRA, бара CUDA)
"""
import sys

import torch
from scipy.stats import norm

torch.manual_seed(0)
W = torch.randn(4096, 4096) * 0.02
W[:, :8] *= 20  # неколку outlier колони, како во LLM


def q_int8(x, dim=None, group=None):
    if group:
        xs = x.reshape(-1, group)
        s = xs.abs().amax(1, keepdim=True) / 127
        return (torch.round(xs / s).clamp(-127, 127) * s).reshape(x.shape)
    s = (x.abs().amax() if dim is None else x.abs().amax(dim, keepdim=True)) / 127
    return torch.round(x / s).clamp(-127, 127) * s


def nf4_levels():
    # 16 нивоа според квантилите на нормална распределба, нормализирани на [-1, 1], со точна нула
    pos = norm.ppf(torch.linspace(0.5, 0.9677, 9)[1:].numpy())
    neg = norm.ppf(torch.linspace(0.0323, 0.5, 8)[:-1].numpy())
    lv = torch.tensor(sorted(list(neg) + [0.0] + list(pos)), dtype=torch.float32)
    return lv / lv.abs().max()


def q_4bit(x, levels, group=64):
    xs = x.reshape(-1, group)
    s = xs.abs().amax(1, keepdim=True)
    idx = ((xs / s).unsqueeze(-1) - levels).abs().argmin(-1)  # најблиско ниво
    return (levels[idx] * s).reshape(x.shape)


mse = lambda a, b: float((a - b).pow(2).mean())
print("int8 по тензор:", mse(W, q_int8(W)))
print("int8 по канал: ", mse(W, q_int8(W, dim=1)))
print("int8 група 128:", mse(W, q_int8(W, group=128)))
print("int4 униформна, група 64:", mse(W, q_4bit(W, torch.linspace(-1, 1, 16))))
print("NF4, група 64:            ", mse(W, q_4bit(W, nf4_levels())))

if len(sys.argv) > 1 and sys.argv[1] == "train":
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", quantization_config=bnb, device_map="auto")
    ds = load_dataset("json", data_files="data/occurrences.jsonl", split="train")  # {"messages": [...]}
    cfg = SFTConfig(output_dir="runs/qlora_r32", learning_rate=2e-4, num_train_epochs=2,
                    per_device_train_batch_size=2, gradient_accumulation_steps=8, max_length=1024,
                    assistant_only_loss=True, gradient_checkpointing=True, bf16=True,
                    optim="paged_adamw_8bit", logging_steps=10, report_to="tensorboard")
    lora = LoraConfig(r=32, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=lora).train()
    print("VRAM максимум:", torch.cuda.max_memory_allocated() / 2**30, "GB")
