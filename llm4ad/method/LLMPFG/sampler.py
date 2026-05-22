from __future__ import annotations

import re
import logging
from typing import Tuple, List, Dict

from .prompt import EoHPrompt
from ...base import LLM, SampleTrimmer, Function, Program


class EoHSampler:
    def __init__(self, sampler: LLM, template_program: str | Program):
        self._sampler = sampler
        self._template_program = template_program

    def get_thought(self, prompt: str, logger: logging.Logger = None):
        """Query LLM for a clustering / thought response (no code extraction)."""
        llm_log = logging.getLogger("MPaGE.LLM")
        if logger is None:
            logger = llm_log

        logger.debug(
            f"[LLM] Cluster/Thought request | prompt_len={len(prompt)} chars | "
            f"preview={prompt[:80].replace(chr(10), ' ')!r}..."
        )
        response = self._sampler.draw_sample(prompt)
        logger.debug(
            f"[LLM] Cluster/Thought response | response_len={len(response) if response else 0} | "
            f"preview={str(response)[:80].replace(chr(10), ' ')!r}..."
        )
        return response

    def get_thought_and_function(
        self, prompt: str, logger: logging.Logger = None
    ) -> Tuple[str, Function]:
        """Query LLM for a heuristic code response, extract thought + function."""
        llm_log = logging.getLogger("MPaGE.LLM")
        if logger is None:
            logger = llm_log

        logger.debug(
            f"[LLM] Heuristic request | prompt_len={len(prompt)} chars | "
            f"preview={prompt[:100].replace(chr(10), ' ')!r}..."
        )
        response = self._sampler.draw_sample(prompt)
        resp_preview = str(response)[:100].replace("\n", " ") if response else ""
        logger.debug(
            f"[LLM] Heuristic response | response_len={len(response) if response else 0} | "
            f"preview={resp_preview!r}..."
        )

        thought = self.__class__.trim_thought_from_response(response)
        code    = SampleTrimmer.trim_preface_of_function(response)

        # Fall back: if no bracketed thought, use text preceding the code block
        if not thought:
            pre_code = response.split("```")[0].strip() if response else ""
            thought  = pre_code if pre_code else "No description provided."

        function = SampleTrimmer.sample_to_function(code, self._template_program)

        if thought:
            logger.debug(f"[LLM] Extracted thought (first 200 chars): {thought[:200]!r}")
        if function:
            logger.info(f"[LLM] Extracted function: {function.name}")
        else:
            logger.error("[LLM] Failed to extract function from LLM response.")
        if code:
            logger.debug(f"[LLM] Extracted code snippet (first 300 chars):\n{code[:300]}")

        return thought, function

    @classmethod
    def trim_thought_from_response(cls, response: str) -> str | None:
        try:
            pattern = r'\{.*?\}'
            bracketed_texts = re.findall(pattern, response)
            return bracketed_texts[0]
        except Exception:
            return None
