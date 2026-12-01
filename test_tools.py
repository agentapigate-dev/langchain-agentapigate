from __future__ import annotations

import json
import os
import unittest
from typing import Any, Dict, List, Optional, Tuple

from langchain_agentapigate import (
    AgentAPIGateClient,
    AgentAPIGateCompanyEnrichTool,
    AgentAPIGateExtractTool,
    AgentAPIGateInvokeTool,
    AgentAPIGateRedditSearchTool,
    AgentAPIGateSearchTool,
    AgentAPIGateToolkit,
)


class TestLangChainAgentAPIGate(unittest.TestCase):
    def setUp(self) -> None:
        self.calls: List[Tuple[str, str, Dict[str, str], Optional[bytes]]] = []

        def fake_transport(
            method: str,
            url: str,
            headers: Dict[str, str],
            body: Optional[bytes],
            timeout: float,
        ) -> Any:
            self.calls.append((method, url, headers, body))
            if "/v1/web/extract/markdown" in url:
                return {"ok": True, "data": {"markdown": "# Extracted Page\nHello world"}}
            return {"ok": True, "data": {"items": [{"title": "Result 1"}]}}

        self.transport = fake_transport

    def test_missing_api_key_raises_helpful_error(self) -> None:
        prev = os.environ.pop("AGENTAPIGATE_API_KEY", None)
        try:
            with self.assertRaises(ValueError):
                AgentAPIGateClient(api_key="")
        finally:
            if prev is not None:
                os.environ["AGENTAPIGATE_API_KEY"] = prev

    def test_search_and_extract_tools_send_langchain_header(self) -> None:
        search_tool = AgentAPIGateSearchTool(
            api_key="aag_live_lc_test",
            transport=self.transport,
        )
        out_search = search_tool.invoke({"query": "MCP specification", "limit": 5})
        self.assertIn("Result 1", out_search)

        extract_tool = AgentAPIGateExtractTool(
            api_key="aag_live_lc_test",
            transport=self.transport,
        )
        out_md = extract_tool.invoke({"url": "https://agentapigate.ai/docs"})
        self.assertEqual(out_md, "# Extracted Page\nHello world")

        self.assertEqual(len(self.calls), 2)
        for method, url, headers, _ in self.calls:
            self.assertEqual(method, "GET")
            self.assertEqual(headers["Authorization"], "Bearer aag_live_lc_test")
            self.assertEqual(headers["X-Client-Source"], "langchain")
        self.assertIn("/v1/search/google/web?", self.calls[0][1])
        self.assertIn("/v1/web/extract/markdown?", self.calls[1][1])

    def test_toolkit_bundles_five_tools_and_dynamic_invoke(self) -> None:
        toolkit = AgentAPIGateToolkit(
            api_key="aag_live_lc_test",
            transport=self.transport,
        )
        tools = toolkit.get_tools()
        self.assertEqual(len(tools), 5)
        names = [t.name for t in tools]
        self.assertEqual(
            names,
            [
                "agentapigate_search_web",
                "agentapigate_extract_webpage",
                "agentapigate_search_reddit",
                "agentapigate_enrich_company",
                "agentapigate_invoke_capability",
            ],
        )

        reddit_tool = AgentAPIGateRedditSearchTool(
            api_key="aag_live_lc_test",
            transport=self.transport,
        )
        reddit_tool.invoke({"query": "langgraph", "sort": "top", "limit": 5})

        enrich_tool = AgentAPIGateCompanyEnrichTool(
            api_key="aag_live_lc_test",
            transport=self.transport,
        )
        enrich_tool.invoke({"domain": "stripe.com"})

        invoke_tool = AgentAPIGateInvokeTool(
            api_key="aag_live_lc_test",
            transport=self.transport,
        )
        invoke_tool.invoke(
            {"capability": "sec.company.filings", "params": {"ticker": "NVDA"}}
        )

        self.assertEqual(len(self.calls), 3)
        self.assertIn("/v1/reddit/search/posts?", self.calls[0][1])
        self.assertIn("/v1/b2b/crunchbase/company_by_domain?", self.calls[1][1])
        self.assertEqual(self.calls[2][0], "POST")
        self.assertTrue(self.calls[2][1].endswith("/v1/invoke"))
        sent_json = json.loads((self.calls[2][3] or b"{}").decode("utf-8"))
        self.assertEqual(sent_json["capability"], "sec.company.filings")
        self.assertEqual(self.calls[2][2]["X-Client-Source"], "langchain")


if __name__ == "__main__":
    unittest.main()
