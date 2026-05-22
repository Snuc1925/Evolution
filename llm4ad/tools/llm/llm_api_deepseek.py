"""
DeepSeek API adapter cho MPaGE.
DeepSeek dùng giao thức tương thích OpenAI → chỉ cần đổi base_url.

Dùng cho cả LLM chính (generate heuristic) và LLM cluster (semantic clustering).
Với clustering, DeepSeek không có structured output như OpenAI, nên ta parse JSON thủ công.
"""
from __future__ import annotations

import json
import re
import time
import traceback
from typing import Any

import openai

from ...base import LLM


# ──────────────────────────────────────────────────────────────────────────────
# LLM chính – dùng để generate / mutate / crossover heuristic
# ──────────────────────────────────────────────────────────────────────────────

class DeepSeekLLM(LLM):
    """
    Wrapper DeepSeek cho MPaGE (generate heuristic).
    Dùng model: deepseek-chat  (DeepSeek-V3, giá rẻ, tốc độ nhanh)
    API endpoint: https://api.deepseek.com
    """

    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-chat",
        timeout: int = 60,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
            timeout=timeout,
        )
        self._cumulative_error = 0

    def draw_sample(self, prompt: str | Any, *args, **kwargs) -> str | None:
        if isinstance(prompt, str):
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are an expert in optimization heuristics "
                        "helping to design heuristics that can effectively "
                        "solve optimization problems."
                    ),
                },
                {"role": "user", "content": prompt.strip()},
            ]
        elif isinstance(prompt, list):
            messages = prompt
        else:
            raise ValueError("Unsupported prompt format")
        
        print(f"--- LLM PROMPT ---\n{messages}\n--------------------") # Thêm dòng này
        while True:
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    stream=False,
                )
                self._cumulative_error = 0

                raw = response.choices[0].message.content

                print(f"--- LLM RESPONDED ---\n{raw}\n--------------------") # Thêm dòng này
                return raw
            except openai.RateLimitError:
                print("[DeepSeekLLM] Rate limit hit – sleeping 30s …")
                time.sleep(30)
            except openai.APITimeoutError:
                print("[DeepSeekLLM] Timeout – retrying …")
                time.sleep(5)
            except Exception:
                self._cumulative_error += 1
                print(f"[DeepSeekLLM] Error:\n{traceback.format_exc()}")
                if self._cumulative_error >= 10:
                    raise
                time.sleep(3)


# ──────────────────────────────────────────────────────────────────────────────
# LLM cluster – dùng để semantic clustering (cần trả về JSON)
# DeepSeek không có structured output như OpenAI, parse thủ công.
# ──────────────────────────────────────────────────────────────────────────────

class DeepSeekClusterLLM(LLM):
    """
    Wrapper DeepSeek cho bước Semantic Clustering trong MPaGE.

    Vì DeepSeek chưa hỗ trợ response_format=Pydantic như OpenAI,
    ta dùng JSON mode (response_format={"type": "json_object"}) và
    parse kết quả thủ công thành List[List[int]].

    Trả về: List[List[int]]  — ví dụ [[0, 2], [1, 3], [4]]
    Nếu parse thất bại → trả None (MPaGE sẽ fallback về random selection).
    """

    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-chat",
        timeout: int = 60,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._model = model
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
            timeout=timeout,
        )

    def draw_sample(self, prompt: str | Any, *args, **kwargs) -> list | None:
        """Trả về List[List[int]] hoặc None."""
        if isinstance(prompt, str):
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are an expert in program analysis and logic abstraction. "
                        "Always respond with valid JSON only, no explanation."
                    ),
                },
                {"role": "user", "content": prompt.strip()},
            ]
        elif isinstance(prompt, list):
            messages = prompt
        else:
            raise ValueError("Unsupported prompt format")

        print(f"--- LLM PROMPT ---\n{messages}\n--------------------") # Thêm dòng này

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=0.0,   # deterministic for clustering
                max_tokens=512,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content

            print(f"--- LLM RESPONDED ---\n{raw}\n--------------------") # Thêm dòng này
            
            return self._parse_group(raw)
        except Exception:
            print(f"[DeepSeekClusterLLM] Error:\n{traceback.format_exc()}")
            return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_group(raw: str) -> list | None:
        """
        Nhận chuỗi JSON từ LLM, trả về List[List[int]].

        MPaGE gốc dùng OpenAI Pydantic schema:  {"Group": [[0,2],[1,3]]}
        Ta hỗ trợ thêm các biến thể phổ biến:
          - {"Group": [[0,2],[1,3]]}   ← chuẩn
          - {"clusters": [[0,2],[1,3]]}
          - [[0,2],[1,3]]              ← bare list
          - {"1": [0,2], "2": [1,3]}  ← dict with string keys
        """
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Thử extract JSON từ chuỗi có thêm markdown ```json ... ```
            match = re.search(r"```json\s*(.*?)\s*```", raw, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(1))
                except Exception:
                    return None
            else:
                return None

        # Case 1: {"Group": [[...]]}
        if isinstance(data, dict) and "Group" in data:
            groups = data["Group"]
        # Case 2: {"clusters": [[...]]}
        elif isinstance(data, dict) and "clusters" in data:
            groups = data["clusters"]
        # Case 3: bare list [[...]]
        elif isinstance(data, list):
            groups = data
        # Case 4: {"1": [0,2], "2": [1,3]}
        elif isinstance(data, dict):
            groups = list(data.values())
        else:
            return None

        # Validate: mỗi phần tử phải là list of int
        try:
            result = [[int(x) for x in g] for g in groups]
            return result
        except Exception:
            return None