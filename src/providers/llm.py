"""LLM provider abstraction layer."""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResponse:
    """Unified LLM response."""
    content: str
    model: str
    provider: str
    latency_ms: float
    token_usage: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMRequest:
    """Unified LLM request."""
    prompt: str
    model: str
    temperature: float = 0.7
    max_tokens: int = 1024
    system_prompt: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseProvider(ABC):
    """Abstract base provider."""
    name: str = "base"

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse:
        ...


class MockProvider(BaseProvider):
    """Deterministic mock provider for testing."""
    name = "mock"

    def complete(self, request: LLMRequest) -> LLMResponse:
        # Synthetic but realistic latency for testing (avoids Windows perf_counter resolution issues)
        content = f"[mock:{request.model}] {request.prompt[:80]}"
        latency_ms = round(len(request.prompt) * 0.05 + 0.5, 2)
        return LLMResponse(
            content=content,
            model=request.model,
            provider=self.name,
            latency_ms=latency_ms,
            token_usage={
                "prompt_tokens": len(request.prompt.split()),
                "completion_tokens": len(content.split()),
                "total_tokens": len(request.prompt.split()) + len(content.split()),
            },
        )


class OpenAIProvider(BaseProvider):
    """OpenAI provider wrapper."""
    name = "openai"

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self._api_key, base_url=self._base_url)
            except ImportError:
                raise ImportError("pip install openai")
        return self._client

    def complete(self, request: LLMRequest) -> LLMResponse:
        client = self._get_client()
        start = time.perf_counter()
        kwargs: dict[str, Any] = {"model": request.model, "input": request.prompt}
        if request.system_prompt:
            kwargs["instructions"] = request.system_prompt

        resp = client.responses.create(**kwargs)
        latency = (time.perf_counter() - start) * 1000

        usage = {}
        if hasattr(resp, "usage") and resp.usage:
            usage = {
                "prompt_tokens": resp.usage.input_tokens or 0,
                "completion_tokens": resp.usage.output_tokens or 0,
                "total_tokens": (resp.usage.input_tokens or 0) + (resp.usage.output_tokens or 0),
            }

        return LLMResponse(
            content=resp.output_text or "",
            model=request.model, provider=self.name,
            latency_ms=round(latency, 2), token_usage=usage,
        )


class AnthropicProvider(BaseProvider):
    """Anthropic provider wrapper."""
    name = "anthropic"

    def __init__(self, api_key: str, base_url: str = "https://api.anthropic.com"):
        self._api_key = api_key
        self._base_url = base_url
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from anthropic import Anthropic
                self._client = Anthropic(api_key=self._api_key, base_url=self._base_url)
            except ImportError:
                raise ImportError("pip install anthropic")
        return self._client

    def complete(self, request: LLMRequest) -> LLMResponse:
        client = self._get_client()
        start = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system_prompt:
            kwargs["system"] = request.system_prompt

        resp = client.messages.create(**kwargs)
        latency = (time.perf_counter() - start) * 1000

        content_text = ""
        for block in resp.content:
            if hasattr(block, "text"):
                content_text += block.text

        usage = {}
        if resp.usage:
            usage = {
                "prompt_tokens": resp.usage.input_tokens or 0,
                "completion_tokens": resp.usage.output_tokens or 0,
                "total_tokens": (resp.usage.input_tokens or 0) + (resp.usage.output_tokens or 0),
            }

        return LLMResponse(
            content=content_text, model=request.model, provider=self.name,
            latency_ms=round(latency, 2), token_usage=usage,
        )


def get_provider(name: str, api_key: str, **kwargs) -> BaseProvider:
    """Factory function for providers."""
    providers = {"openai": OpenAIProvider, "anthropic": AnthropicProvider, "mock": MockProvider}
    cls = providers.get(name.lower())
    if cls is None:
        raise ValueError(f"Unknown provider: {name}. Available: {list(providers)}")
    if name.lower() == "mock":
        return cls()
    return cls(api_key=api_key, **kwargs)
