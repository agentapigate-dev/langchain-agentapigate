from __future__ import annotations

from typing import Any, List, Optional

from langchain_agentapigate.client import DEFAULT_BASE_URL, TransportCallable
from langchain_agentapigate.tools import (
    AgentAPIGateCompanyEnrichTool,
    AgentAPIGateExtractTool,
    AgentAPIGateInvokeTool,
    AgentAPIGateRedditSearchTool,
    AgentAPIGateSearchTool,
    BaseTool,
)

try:
    from langchain_core.tools import BaseToolkit  # type: ignore[import-not-found]
    from pydantic import Field  # type: ignore[import-not-found]
except ImportError:

    def Field(default: Any = None, **kwargs: Any) -> Any:  # type: ignore[misc]
        return default

    class BaseToolkit:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

        def get_tools(self) -> List[BaseTool]:
            raise NotImplementedError


class AgentAPIGateToolkit(BaseToolkit):
    """LangChain Toolkit bundling real-time AgentAPIGate search, extraction, social, and B2B tools."""

    api_key: Optional[str] = Field(default=None)
    base_url: str = Field(default=DEFAULT_BASE_URL)
    include_dynamic_invoke: bool = Field(default=True)
    transport: Optional[TransportCallable] = Field(default=None, exclude=True)

    def get_tools(self) -> List[BaseTool]:
        shared = {
            "api_key": self.api_key,
            "base_url": self.base_url,
            "transport": self.transport,
        }
        tools: List[BaseTool] = [
            AgentAPIGateSearchTool(**shared),
            AgentAPIGateExtractTool(**shared),
            AgentAPIGateRedditSearchTool(**shared),
            AgentAPIGateCompanyEnrichTool(**shared),
        ]
        if self.include_dynamic_invoke:
            tools.append(AgentAPIGateInvokeTool(**shared))
        return tools
