"""Модул 14: TTFT и токени во секунда, assisted generation (speculative decoding), клиент за vLLM со повеќе адаптери.
Пуштање: uv add torch transformers openai
         uv run python m14.py bench
         uv run python m14.py client   (бара vLLM сервер, види подолу)
Сервер:  vllm serve Qwen/Qwen3-4B --enable-lora --max-lora-rank 64 \
           --lora-modules occurrence=runs/qlora_r32 metar=runs/metar_round3
"""
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def bench(name, prompt_tokens=100, new=128, assistant=None):
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="auto")
    ids = torch.randint(100, 20000, (1, prompt_tokens), device=m.device)
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    sync(); t0 = time.perf_counter()
    m.generate(ids, max_new_tokens=1, do_sample=False)
    sync(); ttft = time.perf_counter() - t0
    kw = dict(assistant_model=assistant) if assistant is not None else {}
    t0 = time.perf_counter()
    out = m.generate(ids, max_new_tokens=new, min_new_tokens=new, do_sample=False, **kw)
    sync(); dt = time.perf_counter() - t0
    print(f"{name:20s} prompt {prompt_tokens:5d}  TTFT {ttft * 1000:7.1f} ms  {new / dt:6.1f} токени/с"
          + ("  (assisted)" if assistant is not None else ""))
    return m


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "bench"
    if mode == "bench":
        for n in (100, 2000):
            bench("Qwen/Qwen3-0.6B", n)
        draft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype=torch.bfloat16, device_map="auto")
        bench("Qwen/Qwen3-4B", 100)
        bench("Qwen/Qwen3-4B", 100, assistant=draft)  # ист излез како greedy, побрзо ако draft погодува
    else:
        from openai import OpenAI
        client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
        for adapter, text in [("occurrence", "During climb the crew received a TCAS RA..."),
                              ("metar", "LWSK 291200Z 27010KT 9999 FEW030 05/M02 Q1021")]:
            t0 = time.perf_counter()
            r = client.chat.completions.create(model=adapter, messages=[{"role": "user", "content": text}],
                                               max_tokens=200, temperature=0)
            print(adapter, f"{time.perf_counter() - t0:.2f}s", r.choices[0].message.content[:120])
