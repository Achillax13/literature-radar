"""Factory for the configured LLMClient implementation.

Only one provider is implemented so far (Anthropic). The rest of the
application depends only on `LLMClient` (llm/base.py), so adding a
second provider later means adding a branch here, not touching any
calling code.
"""

from __future__ import annotations

from literature_radar.llm.base import LLMClient


def get_llm_client() -> LLMClient:
    from literature_radar.llm.anthropic_client import AnthropicLLMClient

    return AnthropicLLMClient()
