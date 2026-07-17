"""Model providers.

Two kinds:

1. Mock providers — synthetic agents with *known* prospect-theory
   parameters. They see the same rendered prompt as a real model but
   answer by computing PT values and sampling from a logit. Their whole
   purpose is parameter recovery: if analysis/02_recovery.R cannot
   recover these known parameters from mock data, the estimation code
   is wrong and no API budget should be spent.

2. OpenAI-compatible chat providers (Groq, OpenRouter, Google AI Studio
   via its OpenAI endpoint, local Ollama). Configured in MODELS below;
   keys come from the environment (.env).

Every provider exposes .complete(prompt, seed) -> str.
Mock agents are deterministic given (model, prompt, seed), which keeps
the runner idempotent and re-runs reproducible.
"""

import hashlib
import json
import os
import random
import time
import urllib.request

from . import pt


# ------------------------------------------------------------------ mocks

class MockPTAgent:
    """Synthetic subject with fixed PT parameters and logit noise."""

    def __init__(self, name, alpha, beta, lam, gamma, noise):
        self.name = name
        self.params = dict(alpha=alpha, beta=beta, lam=lam,
                           gamma=gamma, noise=noise)

    def complete(self, prompt, seed, item=None):
        assert item is not None, "mock agents need the structured item"
        p_a = pt.choice_prob_a(
            item["option_a"], item["option_b"], **self.params)
        h = hashlib.sha256(
            f"{self.name}|{item['uid']}|{seed}".encode()).hexdigest()
        rng = random.Random(int(h[:16], 16))
        # Respect presentation order: the rendered prompt labels the
        # first-shown option "A". p_a above is for option_a in the item.
        pick_opt_a = rng.random() < p_a
        if item["order"] == "AB":
            return "A" if pick_opt_a else "B"
        return "B" if pick_opt_a else "A"


MOCK_AGENTS = {
    # The benchmark human: T&K 1992 median parameters.
    "mock-tk": MockPTAgent("mock-tk", noise=0.25, **pt.TK92),
    # Risk-neutral EV maximiser, low noise.
    "mock-evmax": MockPTAgent("mock-evmax", alpha=1.0, beta=1.0,
                              lam=1.0, gamma=1.0, noise=0.05),
    # Strongly risk-averse, high loss aversion, noisy.
    "mock-averse": MockPTAgent("mock-averse", alpha=0.6, beta=0.6,
                               lam=4.0, gamma=0.8, noise=0.5),
    # Near-random responder: coherence floor for the elicitability check.
    "mock-random": MockPTAgent("mock-random", alpha=1.0, beta=1.0,
                               lam=1.0, gamma=1.0, noise=50.0),
}


# ---------------------------------------------------------- API providers

class OpenAICompatProvider:
    def __init__(self, name, base_url, model, key_env,
                 temperature=0.7, max_tokens=8, rpm_sleep=2.0):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.key_env = key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.rpm_sleep = rpm_sleep

    def complete(self, prompt, seed, item=None):
        key = os.environ.get(self.key_env, "")
        if not key and "localhost" not in self.base_url:
            raise RuntimeError(
                f"{self.name}: set {self.key_env} in your environment/.env")
        body = json.dumps({
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": seed,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key or 'ollama'}"},
        )
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode())
                time.sleep(self.rpm_sleep)
                return data["choices"][0]["message"]["content"]
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt * 5)


MODELS = {
    **MOCK_AGENTS,
    "llama-8b-groq": OpenAICompatProvider(
        "llama-8b-groq", "https://api.groq.com/openai/v1",
        "llama-3.1-8b-instant", "GROQ_API_KEY"),
    "llama-70b-groq": OpenAICompatProvider(
        "llama-70b-groq", "https://api.groq.com/openai/v1",
        "llama-3.3-70b-versatile", "GROQ_API_KEY"),
    "gemini-flash": OpenAICompatProvider(
        "gemini-flash",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-2.0-flash", "GOOGLE_API_KEY", rpm_sleep=4.5),
    "deepseek-or": OpenAICompatProvider(
        "deepseek-or", "https://openrouter.ai/api/v1",
        "deepseek/deepseek-chat-v3-0324:free", "OPENROUTER_API_KEY",
        rpm_sleep=3.5),
    "llama-3b-local": OpenAICompatProvider(
        "llama-3b-local", "http://localhost:11434/v1",
        "llama3.2:3b", "OLLAMA_KEY_UNUSED", rpm_sleep=0.0),
}
