"""Step 3: the language model that writes the answer.

Backends:
- OllamaLLM:  free, runs on your own computer (https://ollama.com)
- OpenAILLM:  any OpenAI-compatible API (OpenAI, Groq, Together, a local vLLM server, ...)
- HuggingFaceLLM: a small open model that runs on your CPU through transformers (downloads ~3 GB once)
- OfflineLLM: no model at all; quotes the most relevant sentences. Used for tests and as a fallback.
"""
import re

import httpx

from rag import config
from rag.prompts import NOT_FOUND, SYSTEM_PROMPT, build_user_prompt
from rag.retriever import tokenize


class OllamaLLM:
    name = "ollama"

    def __init__(self, model: str = config.OLLAMA_MODEL, url: str = config.OLLAMA_URL):
        self.model, self.url = model, url.rstrip("/")

    def generate(self, question: str, hits) -> str:
        response = httpx.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(question, hits)},
                ],
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()


class OpenAILLM:
    name = "openai"

    def __init__(self, model=config.OPENAI_MODEL, base_url=config.OPENAI_BASE_URL, api_key=config.OPENAI_API_KEY):
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY to use the openai backend")
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key

    def generate(self, question: str, hits) -> str:
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(question, hits)},
                ],
                "temperature": 0,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


class HuggingFaceLLM:
    name = "huggingface"

    def __init__(self, model: str = config.HF_MODEL):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto")

    def generate(self, question: str, hits) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, hits)},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        output = self.model.generate(**inputs, max_new_tokens=300, do_sample=False)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class OfflineLLM:
    """Extractive answer: picks the 2 sentences from the sources that share the most words with the question."""

    name = "offline"

    def generate(self, question: str, hits) -> str:
        q = set(tokenize(question))
        if not q or not hits:
            return NOT_FOUND
        scored = []
        for n, hit in enumerate(hits[:3], start=1):
            for sentence in re.split(r"(?<=[.!?])\s+", hit.chunk.text):
                overlap = len(q & set(tokenize(sentence)))
                if overlap and 6 <= len(sentence.split()) <= 80:
                    scored.append((overlap, -n, sentence.strip(), n))
        if not scored:
            return NOT_FOUND
        best = sorted(scored, reverse=True)[:2]
        if best[0][0] < max(2, len(q) // 3):  # too little overlap to trust
            return NOT_FOUND
        return " ".join(f"{s} [S{n}]" for _, _, s, n in best)


def get_llm(backend: str = config.LLM_BACKEND):
    backends = {"ollama": OllamaLLM, "openai": OpenAILLM, "huggingface": HuggingFaceLLM, "offline": OfflineLLM}
    if backend not in backends:
        raise ValueError(f"unknown LLM backend: {backend}")
    return backends[backend]()
