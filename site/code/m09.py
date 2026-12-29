"""Модул 9: LoRALinear од нула (со rsLoRA и DoRA), замена на слоеви, проверка на чекор 0,
спојување и споредба со PEFT.
Пуштање: uv add torch transformers peft  и  uv run python m09.py
"""
import math

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=16, rslora=False, dora=False):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.r, self.dora = r, dora
        self.scale = alpha / math.sqrt(r) if rslora else alpha / r
        dev, dt = base.weight.device, base.weight.dtype
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dt))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dt))  # B = 0: no-op на почеток
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        if dora:  # магнитуда по излезен канал, иницијализирана од W0
            self.m = nn.Parameter(base.weight.norm(dim=1).detach().clone())

    def delta(self):
        return self.scale * (self.B @ self.A)

    def forward(self, x):
        if not self.dora:
            return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)
        W = self.base.weight + self.delta()
        W = self.m.unsqueeze(1) * W / W.norm(dim=1, keepdim=True).detach()  # насока нормализирана, норма без градиент како во трудот
        return nn.functional.linear(x, W, self.base.bias)

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        W = self.base.weight + self.delta()
        if self.dora:
            W = self.m.unsqueeze(1) * W / W.norm(dim=1, keepdim=True)
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None,
                        device=W.device, dtype=W.dtype)
        out.weight.copy_(W)
        if self.base.bias is not None:
            out.bias.copy_(self.base.bias)
        return out


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def add_lora(model, **kw):
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in TARGETS:
                setattr(mod, child_name, LoRALinear(child, **kw))
    for n, p in model.named_parameters():
        p.requires_grad = (".A" in n or ".B" in n or n.endswith(".m"))
    return model


def count(model):
    t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    a = sum(p.numel() for p in model.parameters())
    return t, a


if __name__ == "__main__":
    torch.manual_seed(0)
    name = "Qwen/Qwen3-0.6B"
    base = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    ids = torch.randint(0, 1000, (1, 32))
    with torch.no_grad():
        ref = base(ids).logits

    model = add_lora(base, r=16, alpha=16)
    t, a = count(model)
    print(f"тренирачки {t:,} од {a:,} ({100 * t / a:.2f}%)")
    with torch.no_grad():
        print("чекор 0 ист излез:", torch.allclose(model(ids).logits, ref, atol=1e-5))

    # мал тренинг на еден batch, за да се види дека loss паѓа
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    for step in range(20):
        loss = model(ids, labels=ids).loss
        loss.backward(); opt.step(); opt.zero_grad()
    print("loss по 20 чекори:", float(loss))

    # спојување: излезот мора да остане ист
    lin = model.model.layers[0].self_attn.q_proj
    x = torch.randn(4, lin.base.in_features)
    print("merge ист излез:", torch.allclose(lin(x), lin.merge()(x), atol=1e-4))

    # PEFT за споредба: ист број параметри
    from peft import LoraConfig, get_peft_model
    peft_model = get_peft_model(AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32),
                                LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, target_modules=list(TARGETS)))
    peft_model.print_trainable_parameters()
