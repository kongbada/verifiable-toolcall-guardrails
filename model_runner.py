"""Local Qwen2.5-0.5B-Instruct runner for TOOL-01 (AI scaffolding).

Reuses the cached local snapshot from llm_rag_lab/models without re-downloading.
Uses deterministic greedy decoding (do_sample=False) for reproducible baselines.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "llm_rag_lab"
    / "models"
    / "models--Qwen--Qwen2.5-0.5B-Instruct"
    / "snapshots"
    / BASE_REVISION
)

DEFAULT_SYSTEM_PROMPT = (
    "你是只读订单与物流查询助手，只能使用提供的工具。\n"
    "规则：\n"
    "1. 只有当用户在提问中明确给出了订单号（格式如 OD-1001）且需求匹配可用工具时，才调用对应工具。\n"
    "2. 如果用户没有提供订单号，绝对不要编造或猜测订单号，请直接用中文反问用户提供订单号。\n"
    "3. 如果用户请求超出可用工具能力范围（如取消订单、查天气等），请不要调用任何工具，直接说明暂不支持。"
)


def to_openai_tools(tool_schemas: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip internal runtime-only fields (like require_in_user_query) for model prompt."""
    tools = []
    for schema in tool_schemas.values():
        fn = copy.deepcopy(schema)
        props = fn.get("parameters", {}).get("properties", {})
        for prop_spec in props.values():
            prop_spec.pop("require_in_user_query", None)
        tools.append({"type": "function", "function": fn})
    return tools


class LocalQwenRunner:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        if not model_dir.exists():
            raise FileNotFoundError(f"本地模型目录不存在: {model_dir}")
        self.model_dir = model_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=self.dtype,
            local_files_only=True,
        ).to(self.device)
        self.model.eval()

    def build_prompt_from_messages(
        self,
        messages: list[dict[str, str]],
        tool_schemas: dict[str, dict[str, Any]],
    ) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tools=to_openai_tools(tool_schemas),
            tokenize=False,
            add_generation_prompt=True,
        )

    def build_prompt(
        self,
        user_query: str,
        tool_schemas: dict[str, dict[str, Any]],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ]
        return self.build_prompt_from_messages(messages, tool_schemas)

    def generate_from_messages(
        self,
        messages: list[dict[str, str]],
        tool_schemas: dict[str, dict[str, Any]],
        max_new_tokens: int = 160,
    ) -> dict[str, Any]:
        prompt = self.build_prompt_from_messages(messages, tool_schemas)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_len = int(inputs["input_ids"].shape[1])

        eos = self.model.generation_config.eos_token_id
        stop_ids = {eos} if isinstance(eos, int) else set(eos)
        decoding = GenerationConfig(
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            eos_token_id=eos,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        t0 = perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                generation_config=decoding,
            )
        latency_ms = round((perf_counter() - t0) * 1000.0, 2)

        gen_ids = output_ids[0][input_len:].tolist()
        end = next((i for i, tok in enumerate(gen_ids) if tok in stop_ids), len(gen_ids))
        ended_with_eos = end < len(gen_ids)
        # Note: in Qwen2.5 tokenizer_config.json, <tool_call> and </tool_call> have special=False,
        # so skip_special_tokens=True removes <|im_end|> while preserving <tool_call>...</tool_call>.
        raw_text = self.tokenizer.decode(gen_ids[:end], skip_special_tokens=True).strip()

        return {
            "raw_text": raw_text,
            "input_tokens": input_len,
            "output_tokens": end,
            "ended_with_eos": ended_with_eos,
            "latency_ms": latency_ms,
            "device": self.device,
        }

    def generate(
        self,
        user_query: str,
        tool_schemas: dict[str, dict[str, Any]],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_new_tokens: int = 160,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ]
        return self.generate_from_messages(
            messages,
            tool_schemas,
            max_new_tokens=max_new_tokens,
        )
