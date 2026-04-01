from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import shutil
import socket
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx

from cook_agent.retrieval.base import RecipeRetrievalStrategy, build_retrieved_recipe, coerce_text

JSON_RPC_VERSION = "2.0"
MCP_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
MCP_PROTOCOL_VERSION = MCP_PROTOCOL_VERSIONS[0]
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_TOOL_CANDIDATES = (
    "search_notes",
    "search",
    "search_recipes",
    "search_recipe",
    "search_xiaohongshu",
    "xiaohongshu_search",
)
TITLE_KEYS = ("title", "name", "note_title", "recipe_title")
URL_KEYS = ("url", "link", "href", "source_url", "note_url", "jump_url", "share_url")
BODY_KEYS = (
    "body",
    "content",
    "card_body",
    "description",
    "desc",
    "note_content",
    "instructions",
    "steps",
)
SNIPPET_KEYS = ("snippet", "summary", "excerpt", "intro", "text")
CONTAINER_KEYS = ("cards", "items", "results", "data", "list", "hits", "records")
XHS_ITEM_URL_TEMPLATE = "https://www.xiaohongshu.com/discovery/item/{feed_id}"


class MCPRecipeStrategy(RecipeRetrievalStrategy):
    name = "MCP"

    def __init__(
        self,
        base_url: str | None = None,
        command: str | Sequence[str] | None = None,
        *,
        tool_name: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
        force_list_feeds_fallback: bool = False,
    ) -> None:
        normalized_base_url = _normalize_optional_text(base_url)
        normalized_command = _normalize_command(command)
        if not normalized_base_url and not normalized_command:
            raise ValueError("MCPRecipeStrategy requires a base_url or command")

        self.base_url = normalized_base_url
        self.command = normalized_command
        self.tool_name = _normalize_optional_text(tool_name)
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self.last_retrieval_path: str | None = None
        self.force_list_feeds_fallback = force_list_feeds_fallback

    async def retrieve(self, query: str) -> list:
        if self.base_url:
            recipes, path = await self._retrieve_via_http(query)
            self.last_retrieval_path = path
            return recipes
        if self.command:
            recipes, path = await self._retrieve_via_command(query)
            self.last_retrieval_path = path
            return recipes
        raise RuntimeError("No MCP transport is configured")

    async def _retrieve_via_command(self, query: str) -> tuple[list, str]:
        if not self.command:
            raise RuntimeError("No MCP command configured")

        launch_command, launched_base_url = prepare_command_for_http_launch(self.command)
        process = await asyncio.create_subprocess_exec(
            *launch_command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            await wait_for_http_server(launched_base_url, timeout_seconds=self.timeout_seconds)
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                transport=self._transport,
            ) as client:
                direct_result = await self._try_direct_http_search(client, query, base_url=launched_base_url)
                if direct_result is not None:
                    return (
                        normalize_mcp_results(query=query, payload=direct_result, source_strategy=self.name),
                        "direct_http",
                    )
                return await self._call_mcp_over_http(client, query, base_url=launched_base_url)
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=2)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
            if process.returncode not in (0, -15, 1):
                stderr = await _read_process_stderr(process)
                if stderr:
                    raise RuntimeError(stderr)

    async def _retrieve_via_http(self, query: str, base_url: str | None = None) -> tuple[list, str]:
        resolved_base_url = base_url or self.base_url
        if not resolved_base_url:
            raise RuntimeError("No MCP base URL configured")
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self._transport,
        ) as client:
            direct_result = await self._try_direct_http_search(client, query, base_url=resolved_base_url)
            if direct_result is not None:
                return (
                    normalize_mcp_results(query=query, payload=direct_result, source_strategy=self.name),
                    "direct_http",
                )
            return await self._call_mcp_over_http(client, query, base_url=resolved_base_url)

    async def _try_direct_http_search(
        self,
        client: httpx.AsyncClient,
        query: str,
        base_url: str | None = None,
    ) -> Any | None:
        for endpoint in _candidate_http_search_urls(base_url or self.base_url or ""):
            for payload in (
                {"query": query},
                {"keyword": query},
                {"keywords": query},
            ):
                try:
                    response = await client.post(endpoint, json=payload)
                    if response.status_code >= 400:
                        continue
                    return response.json()
                except (httpx.HTTPError, json.JSONDecodeError):
                    continue
        return None

    async def _call_mcp_over_http(
        self,
        client: httpx.AsyncClient,
        query: str,
        base_url: str | None = None,
    ) -> tuple[list, str]:
        last_error: Exception | None = None
        for endpoint in _candidate_mcp_urls(base_url or self.base_url or ""):
            for protocol_version in MCP_PROTOCOL_VERSIONS:
                session_id: str | None = None
                try:
                    initialize_response, session_id = await _post_jsonrpc_message(
                        client=client,
                        endpoint=endpoint,
                        message={
                            "jsonrpc": JSON_RPC_VERSION,
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": protocol_version,
                                "capabilities": {},
                                "clientInfo": {"name": "cook-agent", "version": "0.1.0"},
                            },
                        },
                        session_id=session_id,
                        protocol_version=protocol_version,
                    )
                    _raise_on_jsonrpc_error(initialize_response)

                    await _post_jsonrpc_message(
                        client=client,
                        endpoint=endpoint,
                        message={"jsonrpc": JSON_RPC_VERSION, "method": "notifications/initialized"},
                        session_id=session_id,
                        protocol_version=protocol_version,
                    )

                    tools_response, session_id = await _post_jsonrpc_message(
                        client=client,
                        endpoint=endpoint,
                        message={"jsonrpc": JSON_RPC_VERSION, "id": 2, "method": "tools/list"},
                        session_id=session_id,
                        protocol_version=protocol_version,
                    )
                    _raise_on_jsonrpc_error(tools_response)
                    recipes, path = await retrieve_recipes_from_mcp_tools(
                        query=query,
                        tools=tools_response.get("result", {}).get("tools", []),
                        call_tool=build_isolated_mcp_tool_caller(
                            client=client,
                            endpoint=endpoint,
                            protocol_version=protocol_version,
                        ),
                        source_strategy=self.name,
                        preferred_tool_name=self.tool_name,
                        force_list_feeds_fallback=self.force_list_feeds_fallback,
                    )
                    return recipes, path
                except Exception as exc:
                    last_error = exc
        raise RuntimeError(f"Unable to retrieve MCP results over HTTP: {last_error}") from last_error


def normalize_mcp_results(
    *,
    query: str,
    payload: Any,
    source_strategy: str = "MCP",
) -> list:
    recipes: list = []
    seen: set[tuple[str, str]] = set()

    for candidate in _iter_recipe_candidates(payload):
        title = _extract_first(candidate, TITLE_KEYS)
        url = _extract_first(candidate, URL_KEYS)
        if not title or not url:
            continue

        body = _extract_first(candidate, BODY_KEYS)
        snippet = _extract_first(candidate, SNIPPET_KEYS)
        recipe = build_retrieved_recipe(
            query=query,
            strategy_name=source_strategy,
            title=title,
            url=url,
            body=body,
            snippet=snippet,
        )
        key = (recipe.title, str(recipe.source_url))
        if key in seen:
            continue
        seen.add(key)
        recipes.append(recipe)

    return recipes


def select_tool(tools: Sequence[Mapping[str, Any]], preferred_name: str | None = None) -> Mapping[str, Any]:
    if not tools:
        raise RuntimeError("MCP server returned no tools")

    if preferred_name:
        for tool in tools:
            if tool.get("name") == preferred_name:
                return tool
        raise RuntimeError(f"MCP tool not found: {preferred_name}")

    lowered_candidates = tuple(candidate.casefold() for candidate in DEFAULT_TOOL_CANDIDATES)
    for tool in tools:
        name = coerce_text(tool.get("name"))
        if name and any(candidate in name.casefold() for candidate in lowered_candidates):
            return tool

    for tool in tools:
        description = coerce_text(tool.get("description"))
        if description and any(candidate in description.casefold() for candidate in ("search", "recipe", "note")):
            return tool

    return tools[0]


def build_tool_arguments(query: str, schema: Mapping[str, Any] | None) -> dict[str, Any]:
    if not schema:
        return {"query": query}

    properties = schema.get("properties", {}) if isinstance(schema, Mapping) else {}
    required = schema.get("required", []) if isinstance(schema, Mapping) else []
    for key in ("query", "keyword", "keywords", "q", "search_query", "prompt", "text"):
        if key in properties:
            return {key: query}
    for key in required:
        property_schema = properties.get(key, {})
        if property_schema.get("type") == "string":
            return {key: query}
    if len(properties) == 1:
        only_key = next(iter(properties))
        return {only_key: query}
    return {"query": query}


async def retrieve_recipes_from_mcp_tools(
    *,
    query: str,
    tools: Sequence[Mapping[str, Any]],
    call_tool,
    source_strategy: str = "MCP",
    preferred_tool_name: str | None = None,
    force_list_feeds_fallback: bool = False,
) -> tuple[list, str]:
    if preferred_tool_name:
        preferred_tool = _find_tool(tools, preferred_tool_name)
        payload = await call_tool(preferred_tool["name"], build_tool_arguments(query, preferred_tool.get("inputSchema", {})))
        recipes = normalize_mcp_results(query=query, payload=payload, source_strategy=source_strategy)
        if recipes:
            return recipes, preferred_tool["name"]

    search_tool = _find_tool(tools, "search_feeds")
    if search_tool is not None and not force_list_feeds_fallback:
        try:
            payload = await call_tool(
                search_tool["name"],
                build_tool_arguments(query, search_tool.get("inputSchema", {})),
            )
            recipes = normalize_mcp_results(query=query, payload=payload, source_strategy=source_strategy)
            if recipes:
                return recipes, "search_feeds"

            feed_candidates = extract_feed_candidates(query=query, payload=payload)
            if feed_candidates:
                return await _enrich_feed_candidates_into_recipes(
                    query=query,
                    candidates=feed_candidates,
                    tools=tools,
                    call_tool=call_tool,
                    source_strategy=source_strategy,
                    path="search_feeds",
                )
        except Exception:
            pass

    list_tool = _find_tool(tools, "list_feeds")
    if list_tool is None:
        fallback_tool = select_tool(tools, preferred_name=None)
        payload = await call_tool(
            fallback_tool["name"],
            build_tool_arguments(query, fallback_tool.get("inputSchema", {})),
        )
        return normalize_mcp_results(query=query, payload=payload, source_strategy=source_strategy), fallback_tool["name"]

    payload = await call_tool(list_tool["name"], {})
    candidates = extract_feed_candidates(query=query, payload=payload)
    return await _enrich_feed_candidates_into_recipes(
        query=query,
        candidates=candidates,
        tools=tools,
        call_tool=call_tool,
        source_strategy=source_strategy,
        path="list_feeds_fallback",
    )


async def run_smoke_query(
    *,
    query: str,
    base_url: str | None = None,
    command: str | Sequence[str] | None = None,
    tool_name: str | None = None,
    force_list_feeds_fallback: bool = False,
) -> int:
    strategy = MCPRecipeStrategy(
        base_url=base_url,
        command=command,
        tool_name=tool_name,
        force_list_feeds_fallback=force_list_feeds_fallback,
    )
    recipes = await strategy.retrieve(query)
    print(f"query={query}")
    print(f"path={strategy.last_retrieval_path or 'unknown'}")
    if not recipes:
        print("title=<none>")
        print("link=<none>")
        print("body_retrieved=False")
        return 1

    first = recipes[0]
    print(f"title={first.title}")
    print(f"link={first.source_url}")
    print(f"body_retrieved={bool(first.instructions_or_snippet.strip())}")
    return 0


def discover_default_command() -> tuple[str, ...] | None:
    direct_match = shutil.which("xiaohongshu-mcp")
    if direct_match:
        return (direct_match,)

    repo_root = Path(__file__).resolve().parents[3]
    for candidate in (
        repo_root / "vendor" / "xiaohongshu-mcp" / "bin" / "xiaohongshu-mcp-windows-amd64.exe",
        repo_root / "vendor" / "xiaohongshu-mcp" / "bin" / "xiaohongshu-mcp-windows-amd64",
    ):
        if candidate.exists():
            return (str(candidate),)

    return None


def prepare_command_for_http_launch(
    command: Sequence[str],
    *,
    port: int | None = None,
) -> tuple[tuple[str, ...], str]:
    port_value = port or _port_from_command(command) or find_free_port()
    if any(part == "-port" for part in command):
        final_command = tuple(command)
    else:
        final_command = tuple(command) + ("-port", f":{port_value}")
    return final_command, f"http://127.0.0.1:{port_value}"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the MCP retrieval smoke test.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--base-url")
    parser.add_argument("--tool-name")
    parser.add_argument("--command", nargs="+")
    parser.add_argument("--force-list-feeds-fallback", action="store_true")
    args = parser.parse_args(argv)

    command = tuple(args.command) if args.command else discover_default_command()
    if not args.base_url and not command:
        parser.error("provide --base-url or --command, or install xiaohongshu-mcp in a default location")

    return asyncio.run(
        run_smoke_query(
            query=args.query,
            base_url=args.base_url,
            command=command,
            tool_name=args.tool_name,
            force_list_feeds_fallback=args.force_list_feeds_fallback,
        )
    )


def _normalize_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_command(command: str | Sequence[str] | None) -> tuple[str, ...] | None:
    if command is None:
        return None
    if isinstance(command, str):
        parts = tuple(part for part in shlex.split(command, posix=False) if part.strip())
        return parts or None
    parts = tuple(str(part).strip() for part in command if str(part).strip())
    return parts or None


def _extract_first(candidate: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        if key in candidate and (value := coerce_text(candidate[key])):
            return value
    return None


def _find_tool(tools: Sequence[Mapping[str, Any]], name: str) -> Mapping[str, Any] | None:
    for tool in tools:
        if tool.get("name") == name:
            return tool
    return None


def extract_feed_candidates(query: str, payload: Any) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    query_tokens = _tokenize_query(query)

    for document in _iter_embedded_json_documents(payload):
        feeds = document.get("feeds")
        if not isinstance(feeds, list):
            continue
        for feed in feeds:
            if not isinstance(feed, Mapping):
                continue
            note_card = feed.get("noteCard", {})
            if not isinstance(note_card, Mapping):
                note_card = {}
            title = (
                coerce_text(note_card.get("displayTitle"))
                or coerce_text(note_card.get("title"))
                or coerce_text(feed.get("title"))
            )
            snippet = (
                coerce_text(note_card.get("desc"))
                or coerce_text(feed.get("desc"))
                or coerce_text(note_card.get("content"))
            )
            haystack = " ".join(part for part in (title, snippet) if part)
            if query_tokens and not _matches_query_tokens(haystack, query_tokens):
                continue
            feed_id = coerce_text(feed.get("id")) or coerce_text(feed.get("feed_id"))
            xsec_token = coerce_text(feed.get("xsecToken")) or coerce_text(feed.get("xsec_token"))
            if not feed_id:
                continue
            candidates.append(
                {
                    "feed_id": feed_id,
                    "xsec_token": xsec_token or "",
                    "title": title or feed_id,
                    "url": _build_feed_url(feed_id),
                    "snippet": snippet or "",
                }
            )

    return candidates


def extract_feed_detail(payload: Any) -> dict[str, str]:
    for document in _iter_embedded_json_documents(payload):
        note = document.get("data", {}).get("note")
        if isinstance(note, Mapping):
            title = coerce_text(note.get("title")) or ""
            body = coerce_text(note.get("desc")) or ""
            note_id = coerce_text(note.get("noteId")) or coerce_text(document.get("feed_id")) or ""
            return {
                "title": title,
                "body": body,
                "url": _build_feed_url(note_id) if note_id else "",
            }
    return {}


def _iter_embedded_json_documents(payload: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(payload, Mapping):
        yield payload
        content = payload.get("content")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, Mapping):
                    continue
                text = coerce_text(item.get("text"))
                if not text:
                    continue
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, Mapping):
                    yield parsed
        for value in payload.values():
            if isinstance(value, Mapping):
                yield from _iter_embedded_json_documents(value)
            elif isinstance(value, list):
                for entry in value:
                    if isinstance(entry, Mapping):
                        yield from _iter_embedded_json_documents(entry)


def _tokenize_query(query: str) -> list[str]:
    return [token.casefold() for token in query.split() if token.strip()]


def _matches_query_tokens(text: str | None, query_tokens: Sequence[str]) -> bool:
    if not query_tokens:
        return True
    haystack = (text or "").casefold()
    return sum(1 for token in query_tokens if token in haystack) >= max(1, min(2, len(query_tokens)))


def _build_feed_url(feed_id: str) -> str:
    return XHS_ITEM_URL_TEMPLATE.format(feed_id=feed_id)


async def _enrich_feed_candidates_into_recipes(
    *,
    query: str,
    candidates: Sequence[Mapping[str, str]],
    tools: Sequence[Mapping[str, Any]],
    call_tool,
    source_strategy: str,
    path: str,
) -> tuple[list, str]:
    detail_tool = _find_tool(tools, "get_feed_detail")
    recipes: list = []
    for candidate in candidates:
        title = coerce_text(candidate.get("title")) or "Untitled"
        url = coerce_text(candidate.get("url")) or ""
        body = coerce_text(candidate.get("body"))
        snippet = coerce_text(candidate.get("snippet"))

        if detail_tool is not None and candidate.get("feed_id") and candidate.get("xsec_token"):
            try:
                detail_payload = await call_tool(
                    detail_tool["name"],
                    {
                        "feed_id": candidate["feed_id"],
                        "xsec_token": candidate["xsec_token"],
                    },
                )
                detail = extract_feed_detail(detail_payload)
                title = detail.get("title") or title
                body = detail.get("body") or body
                url = detail.get("url") or url
            except Exception:
                pass

        recipes.append(
            build_retrieved_recipe(
                query=query,
                strategy_name=source_strategy,
                title=title,
                url=url,
                body=body,
                snippet=snippet,
            )
        )

    return recipes, path


def _iter_recipe_candidates(payload: Any) -> Iterable[Mapping[str, Any]]:
    if payload is None:
        return
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return
        try:
            yield from _iter_recipe_candidates(json.loads(text))
        except json.JSONDecodeError:
            return
        return
    if isinstance(payload, list):
        for item in payload:
            yield from _iter_recipe_candidates(item)
        return
    if not isinstance(payload, Mapping):
        return

    if _extract_first(payload, TITLE_KEYS) and _extract_first(payload, URL_KEYS):
        yield payload

    for key in CONTAINER_KEYS:
        if key in payload:
            yield from _iter_recipe_candidates(payload[key])

    content = payload.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, Mapping):
                if item.get("type") == "text":
                    yield from _iter_recipe_candidates(item.get("text"))
                else:
                    yield from _iter_recipe_candidates(item)

    for value in payload.values():
        if isinstance(value, (Mapping, list)):
            yield from _iter_recipe_candidates(value)


def _candidate_http_search_urls(base_url: str) -> tuple[str, ...]:
    trimmed = base_url.rstrip("/")
    return (
        trimmed,
        urljoin(f"{trimmed}/", "search"),
        urljoin(f"{trimmed}/", "recipes/search"),
    )


def _candidate_mcp_urls(base_url: str) -> tuple[str, ...]:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/mcp"):
        return (trimmed,)
    return (trimmed, urljoin(f"{trimmed}/", "mcp"))


def _port_from_command(command: Sequence[str]) -> int | None:
    for index, part in enumerate(command):
        if part != "-port" or index + 1 >= len(command):
            continue
        raw = str(command[index + 1]).strip()
        normalized = raw.lstrip(":")
        if normalized.isdigit():
            return int(normalized)
    return None


async def wait_for_http_server(base_url: str, timeout_seconds: float) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    async with httpx.AsyncClient(timeout=2) as client:
        while True:
            try:
                response = await client.get(base_url)
                if response.status_code < 500:
                    return
            except httpx.HTTPError:
                pass
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"Timed out waiting for MCP server at {base_url}")
            await asyncio.sleep(0.25)


def build_isolated_mcp_tool_caller(
    *,
    client: httpx.AsyncClient,
    endpoint: str,
    protocol_version: str,
):
    async def call_tool(name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        initialize_response, fresh_session_id = await _post_jsonrpc_message(
            client=client,
            endpoint=endpoint,
            message={
                "jsonrpc": JSON_RPC_VERSION,
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": protocol_version,
                    "capabilities": {},
                    "clientInfo": {"name": "cook-agent", "version": "0.1.0"},
                },
            },
            session_id=None,
            protocol_version=protocol_version,
        )
        _raise_on_jsonrpc_error(initialize_response)
        await _post_jsonrpc_message(
            client=client,
            endpoint=endpoint,
            message={"jsonrpc": JSON_RPC_VERSION, "method": "notifications/initialized"},
            session_id=fresh_session_id,
            protocol_version=protocol_version,
        )
        response, _ = await _post_jsonrpc_message(
            client=client,
            endpoint=endpoint,
            message={
                "jsonrpc": JSON_RPC_VERSION,
                "id": 3,
                "method": "tools/call",
                "params": {"name": name, "arguments": dict(arguments)},
            },
            session_id=fresh_session_id,
            protocol_version=protocol_version,
        )
        _raise_on_jsonrpc_error(response)
        return response.get("result", response)

    return call_tool


async def _post_jsonrpc_message(
    *,
    client: httpx.AsyncClient,
    endpoint: str,
    message: Mapping[str, Any],
    session_id: str | None,
    protocol_version: str = MCP_PROTOCOL_VERSION,
) -> tuple[dict[str, Any], str | None]:
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": protocol_version,
    }
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    response = await client.post(endpoint, json=message, headers=headers)
    response.raise_for_status()
    next_session_id = response.headers.get("Mcp-Session-Id", session_id)
    if not response.content:
        return {}, next_session_id
    if response.headers.get("Content-Type", "").startswith("text/event-stream"):
        return _parse_sse_jsonrpc_response(response.text), next_session_id
    return response.json(), next_session_id


def _parse_sse_jsonrpc_response(raw_text: str) -> dict[str, Any]:
    data_lines: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if not data_lines:
        raise ValueError("No JSON-RPC payload found in SSE response")
    payload = "\n".join(data_lines)
    return json.loads(payload)


async def _write_stdio_message(process: asyncio.subprocess.Process, message: Mapping[str, Any]) -> None:
    if process.stdin is None:
        raise RuntimeError("MCP process stdin is unavailable")
    body = json.dumps(message).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    process.stdin.write(header + body)
    await process.stdin.drain()


async def _read_stdio_message(
    process: asyncio.subprocess.Process,
    timeout_seconds: float,
) -> dict[str, Any]:
    if process.stdout is None:
        raise RuntimeError("MCP process stdout is unavailable")

    async def _read() -> dict[str, Any]:
        headers: dict[str, str] = {}
        while True:
            line = await process.stdout.readline()
            if not line:
                stderr = await _read_process_stderr(process)
                raise RuntimeError(f"MCP process closed before replying. stderr={stderr}")
            if line in (b"\r\n", b"\n"):
                break
            name, _, value = line.decode("utf-8").partition(":")
            headers[name.strip().lower()] = value.strip()

        content_length = int(headers["content-length"])
        payload = await process.stdout.readexactly(content_length)
        return json.loads(payload.decode("utf-8"))

    return await asyncio.wait_for(_read(), timeout=timeout_seconds)


async def _read_process_stderr(process: asyncio.subprocess.Process) -> str:
    if process.stderr is None:
        return ""
    try:
        raw = await asyncio.wait_for(process.stderr.read(), timeout=0.1)
    except asyncio.TimeoutError:
        return ""
    return raw.decode("utf-8", errors="ignore").strip()


def _raise_on_jsonrpc_error(message: Mapping[str, Any]) -> None:
    if "error" not in message:
        return
    error = message["error"]
    if isinstance(error, Mapping):
        code = error.get("code")
        message_text = error.get("message")
        raise RuntimeError(f"JSON-RPC error {code}: {message_text}")
    raise RuntimeError(f"JSON-RPC error: {error}")


if __name__ == "__main__":
    raise SystemExit(main())
