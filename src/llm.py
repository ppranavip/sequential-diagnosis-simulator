"""Thin wrapper around a local Ollama server.

All MIMIC-free, all local: every call goes to http://localhost:11434.
Resource safety: one request at a time, fixed context window, capped output length.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import ollama

ENV_MODEL = "gemma4:12b-it-q4_K_M"        # gatekeeper, patient simulator, judge
DOCTOR_MODELS = {
    "qwen2.5-7b": "qwen2.5:7b-instruct",
    "qwen3.5-9b": "qwen3.5:9b-q4_K_M",
}
NUM_CTX = 4096
_client = ollama.Client(host="http://localhost:11434", timeout=600)


@dataclass
class CallStats:
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    by_model: dict = field(default_factory=dict)

    def add(self, model, resp, dt):
        p, o = resp.get("prompt_eval_count") or 0, resp.get("eval_count") or 0
        self.calls += 1
        self.prompt_tokens += p
        self.output_tokens += o
        self.seconds += dt
        m = self.by_model.setdefault(model, [0, 0, 0, 0.0])
        m[0] += 1; m[1] += p; m[2] += o; m[3] += dt

    def as_dict(self):
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens, "seconds": round(self.seconds, 1)}


STATS = CallStats()


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def chat(model: str, messages: list[dict], *, schema: dict | None = None, temperature: float = 0.0,
         max_tokens: int = 400, seed: int = 0, think: bool = False, retries: int = 3, stats: CallStats | None = None):
    """Returns parsed JSON (if schema given) or plain text."""
    opts = {"temperature": temperature, "num_predict": max_tokens, "num_ctx": NUM_CTX, "seed": seed}
    last_err = None
    for attempt in range(retries):
        t0 = time.time()
        try:
            resp = _client.chat(model=model, messages=messages, format=schema, options=opts,
                                think=think, keep_alive="15m")
        except Exception as e:  # server hiccup: back off and retry
            last_err = e
            time.sleep(3 * (attempt + 1))
            continue
        dt = time.time() - t0
        for s in {id(STATS): STATS, id(stats): stats}.values():
            if s is not None:
                s.add(model, resp, dt)
        text = _strip_think(resp["message"]["content"])
        if schema is None:
            return text
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            last_err = e
            # usually truncation from a repetition loop: give more room and break greedy determinism
            opts["num_predict"] = int(max_tokens * 1.5)
            opts["seed"] = seed + attempt + 1
            opts["temperature"] = max(temperature, 0.5)
            opts["repeat_penalty"] = 1.15
    raise RuntimeError(f"LLM call to {model} failed after {retries} attempts: {last_err}")
