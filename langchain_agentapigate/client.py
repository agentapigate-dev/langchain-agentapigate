from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional

DEFAULT_BASE_URL = "https://api.agentapigate.ai"
LANGCHAIN_CLIENT_SOURCE = "langchain"

TransportCallable = Callable[[str, str, Dict[str, str], Optional[bytes], float], Any]


def _default_urllib_transport(
    method: str,
    url: str,
    headers: Dict[str, str],
    body: Optional[bytes],
    timeout: float,
) -> Any:
    req = urllib.request.Request(url=url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"AgentAPIGate HTTP {exc.code} for {method} {url}: {detail[:300]}"
        ) from exc


class AgentAPIGateClient:
    """Typed synchronous HTTP client for AgentAPIGate with X-Client-Source attribution."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        client_source: str = LANGCHAIN_CLIENT_SOURCE,
        timeout: float = 30.0,
        transport: Optional[TransportCallable] = None,
    ) -> None:
        resolved_key = (api_key or os.environ.get("AGENTAPIGATE_API_KEY", "")).strip()
        if not resolved_key:
            raise ValueError(
                "Missing AgentAPIGate API key. Pass `api_key=...` or set "
                "`AGENTAPIGATE_API_KEY` (get one at https://agentapigate.ai)."
            )
        self.api_key = resolved_key
        self.base_url = base_url.rstrip("/")
        self.client_source = client_source
        self.timeout = timeout
        self._transport: TransportCallable = transport or _default_urllib_transport

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers: Dict[str, str] = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "X-Client-Source": self.client_source,
        }
        if extra:
            headers.update(extra)
        return headers

    def get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        clean_params: Dict[str, str] = {}
        if params:
            for k, v in params.items():
                if v is not None and v != "":
                    if isinstance(v, bool):
                        clean_params[k] = "true" if v else "false"
                    else:
                        clean_params[k] = str(v)
        query_str = urllib.parse.urlencode(clean_params)
        url = f"{self.base_url}{path}"
        if query_str:
            url = f"{url}?{query_str}"
        return self._transport("GET", url, self._headers(), None, self.timeout)

    def post(self, path: str, payload: Dict[str, Any]) -> Any:
        url = f"{self.base_url}{path}"
        encoded = json.dumps(payload).encode("utf-8")
        headers = self._headers({"Content-Type": "application/json"})
        return self._transport("POST", url, headers, encoded, self.timeout)

    def search_web(
        self,
        query: str,
        limit: int = 10,
        gl: str = "us",
        hl: str = "en",
        output_format: str = "compact",
    ) -> Any:
        return self.get(
            "/v1/search/google/web",
            {"q": query, "limit": limit, "gl": gl, "hl": hl, "format": output_format},
        )

    def extract_webpage(
        self,
        url: str,
        include_links: bool = True,
        output_format: str = "md",
    ) -> Any:
        return self.get(
            "/v1/web/extract/markdown",
            {"url": url, "include_links": include_links, "format": output_format},
        )

    def search_reddit(
        self,
        query: str,
        sort: str = "relevance",
        limit: int = 10,
        output_format: str = "compact",
    ) -> Any:
        return self.get(
            "/v1/reddit/search/posts",
            {"query": query, "sort": sort, "limit": limit, "format": output_format},
        )

    def enrich_company(
        self,
        domain: str,
        source: str = "crunchbaseDomain",
        output_format: str = "compact",
    ) -> Any:
        path = (
            "/v1/b2b/website/contacts_and_tech"
            if source == "contactsAndTech"
            else "/v1/b2b/crunchbase/company_by_domain"
        )
        return self.get(path, {"domain": domain, "format": output_format})

    def invoke_capability(
        self,
        capability: str,
        params: Optional[Dict[str, Any]] = None,
        output_format: str = "compact",
    ) -> Any:
        return self.post(
            "/v1/invoke",
            {"capability": capability, "params": params or {}, "format": output_format},
        )

    def get_balance(self) -> Any:
        return self.get("/v1/balance")
