from __future__ import annotations

import json
from typing import Any, Dict, Optional, Type

from langchain_agentapigate.client import (
     DEFAULT_BASE_URL,
    LANGCHAIN_CLIENT_SOURCE,
    AgentAPIGateClient,
    TransportCallable,
)

try:
    from langchain_core.tools import BaseTool  # type: ignore[import-not-found]
    from pydantic import BaseModel, Field  # type: ignore[import-not-found]
except ImportError:

    def Field(default: Any = None, **kwargs: Any) -> Any:  # type: ignore[misc]
        return default

    class BaseModel:  # type: ignore[no-redef]
        def __init__(self, **data: Any) -> None:
            for key, val in data.items():
                setattr(self, key, val)

    class BaseTool(BaseModel):  # type: ignore[no-redef]
        name: str = ""
        description: str = ""
        args_schema: Optional[Type[BaseModel]] = None

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)

        def invoke(self, tool_input: Any, config: Optional[Dict[str, Any]] = None) -> Any:
            if isinstance(tool_input, dict):
                return self._run(**tool_input)
            return self._run(tool_input)

        def run(self, tool_input: Any, **kwargs: Any) -> Any:
            return self.invoke(tool_input)

        def _run(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError


def _format_tool_output(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, dict) and isinstance(data.get("markdown"), str):
            return data["markdown"]
    return json.dumps(payload, ensure_ascii=False)


class SearchWebInput(BaseModel):
    query: str = Field(..., description="Google Web search query string.")
    limit: int = Field(default=8, description="Maximum organic results to return (1-30).")
    gl: str = Field(default="us", description="Two-letter country code (e.g. us, gb, de).")
    hl: str = Field(default="en", description="Language code (e.g. en, es, de).")


class ExtractWebpageInput(BaseModel):
    url: str = Field(..., description="Public http/https webpage or PDF URL to extract.")
    include_links: bool = Field(
        default=True, description="Include outbound links array in the response."
    )


class RedditSearchInput(BaseModel):
    query: str = Field(..., description="Keyword query across Reddit posts.")
    sort: str = Field(
        default="relevance", description="Sort mode: relevance, new, or top."
    )
    limit: int = Field(default=10, description="Maximum Reddit posts to return.")


class CompanyEnrichInput(BaseModel):
    domain: str = Field(
        ..., description="Corporate root domain (e.g. stripe.com, linear.app)."
    )
    source: str = Field(
        default="crunchbaseDomain",
        description="Dataset: crunchbaseDomain or contactsAndTech.",
    )


class InvokeCapabilityInput(BaseModel):
    capability: str = Field(
        ...,
        description="Canonical AgentAPIGate capability ID (e.g. sec.company.filings, youtube.video.transcript).",
    )
    params: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Dictionary of input parameters for the target capability.",
    )


class _AgentAPIGateBaseTool(BaseTool):
    api_key: Optional[str] = Field(default=None)
    base_url: str = Field(default=DEFAULT_BASE_URL)
    output_format: str = Field(default="compact")
    transport: Optional[TransportCallable] = Field(default=None, exclude=True)

    def _client(self) -> AgentAPIGateClient:
        return AgentAPIGateClient(
            api_key=self.api_key,
            base_url=self.base_url,
            client_source=LANGCHAIN_CLIENT_SOURCE,
            transport=self.transport,
        )


class AgentAPIGateSearchTool(_AgentAPIGateBaseTool):
    """Search real-time Google Web SERP results via AgentAPIGate."""

    name: str = "agentapigate_search_web"
    description: str = (
        "Search live Google Web SERP results for up-to-date facts, news, documentation, "
        "and URLs via AgentAPIGate."
    )
    args_schema: Type[BaseModel] = SearchWebInput

    def _run(
        self,
        query: str,
        limit: int = 8,
        gl: str = "us",
        hl: str = "en",
        **_: Any,
    ) -> str:
        res = self._client().search_web(
            query=query,
            limit=limit,
            gl=gl,
            hl=hl,
            output_format=self.output_format,
        )
        return _format_tool_output(res)


class AgentAPIGateExtractTool(_AgentAPIGateBaseTool):
    """Extract clean LLM-ready Markdown from any public webpage or PDF URL."""

    name: str = "agentapigate_extract_webpage"
    description: str = (
        "Convert any public webpage URL or PDF document into clean LLM-ready Markdown "
        "via AgentAPIGate."
    )
    args_schema: Type[BaseModel] = ExtractWebpageInput
    output_format: str = Field(default="md")

    def _run(
        self,
        url: str,
        include_links: bool = True,
        **_: Any,
    ) -> str:
        res = self._client().extract_webpage(
            url=url,
            include_links=include_links,
            output_format=self.output_format,
        )
        return _format_tool_output(res)


class AgentAPIGateRedditSearchTool(_AgentAPIGateBaseTool):
    """Search Reddit discussions and community posts via AgentAPIGate."""

    name: str = "agentapigate_search_reddit"
    description: str = (
        "Search global Reddit threads by keyword and sort mode (relevance, new, top) "
        "via AgentAPIGate."
    )
    args_schema: Type[BaseModel] = RedditSearchInput

    def _run(
        self,
        query: str,
        sort: str = "relevance",
        limit: int = 10,
        **_: Any,
    ) -> str:
        res = self._client().search_reddit(
            query=query,
            sort=sort,
            limit=limit,
            output_format=self.output_format,
        )
        return _format_tool_output(res)


class AgentAPIGateCompanyEnrichTool(_AgentAPIGateBaseTool):
    """Enrich B2B company profiles, contacts, and tech stacks by corporate domain."""

    name: str = "agentapigate_enrich_company"
    description: str = (
        "Enrich a company's venture funding profile or website contacts & tech stack "
        "by domain (e.g. stripe.com) via AgentAPIGate."
    )
    args_schema: Type[BaseModel] = CompanyEnrichInput

    def _run(
        self,
        domain: str,
        source: str = "crunchbaseDomain",
        **_: Any,
    ) -> str:
        res = self._client().enrich_company(
            domain=domain,
            source=source,
            output_format=self.output_format,
        )
        return _format_tool_output(res)


class AgentAPIGateInvokeTool(_AgentAPIGateBaseTool):
    """Invoke any of the 400+ AgentAPIGate catalog capabilities dynamically."""

    name: str = "agentapigate_invoke_capability"
    description: str = (
        "Execute any of the 400+ AgentAPIGate capabilities (e.g. sec.company.filings, "
        "youtube.video.transcript, jobs.ats.search) by capability ID."
    )
    args_schema: Type[BaseModel] = InvokeCapabilityInput

    def _run(
        self,
        capability: str,
        params: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> str:
        res = self._client().invoke_capability(
            capability=capability,
            params=params,
            output_format=self.output_format,
        )
        return _format_tool_output(res)
