from __future__ import annotations

from functools import cached_property

from langchain_core.messages import BaseMessage

from app.core.config import Settings


class LocalQwenGenerator:
    def __init__(self, settings: Settings):
        self.settings = settings

    @cached_property
    def runtime(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = self._device(torch)
        tokenizer = AutoTokenizer.from_pretrained(self.settings.llm_model_name)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.settings.llm_model_name,
                torch_dtype="auto",
            )
        except TypeError:  # pragma: no cover - transformer version fallback
            model = AutoModelForCausalLM.from_pretrained(
                self.settings.llm_model_name,
                dtype="auto",
            )
        model.to(device)
        model.eval()
        return torch, tokenizer, model, device

    def generate(self, messages) -> str:
        normalized_messages = normalize_messages(messages)
        torch, tokenizer, model, device = self.runtime
        input_text = tokenizer.apply_chat_template(
            normalized_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer([input_text], return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=self.settings.generation_max_new_tokens,
                do_sample=False,
            )
        generated_ids = outputs[0][inputs.input_ids.shape[-1] :]
        return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def _device(self, torch_module) -> str:
        if self.settings.device != "auto":
            return self.settings.device
        if hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
            return "mps"
        if torch_module.cuda.is_available():
            return "cuda"
        return "cpu"


class EvidenceOnlyGenerator:
    """Deterministic generator for tests and offline smoke checks."""

    def generate(self, messages) -> str:
        normalized_messages = normalize_messages(messages)
        prompt = normalized_messages[-1]["content"]
        if "(no evidence retrieved)" in prompt:
            return "根据当前知识库无法确认。"
        return "已根据检索证据生成回答，请查看引用来源 [1]。"


def normalize_messages(messages) -> list[dict[str, str]]:
    if hasattr(messages, "to_messages"):
        messages = messages.to_messages()

    normalized: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, dict):
            normalized.append(
                {
                    "role": str(message.get("role", "user")),
                    "content": str(message.get("content", "")),
                }
            )
            continue

        if isinstance(message, BaseMessage):
            role_map = {
                "system": "system",
                "human": "user",
                "ai": "assistant",
            }
            normalized.append(
                {
                    "role": role_map.get(message.type, "user"),
                    "content": str(message.content),
                }
            )
            continue

        raise TypeError(f"Unsupported message type: {type(message)!r}")
    return normalized
