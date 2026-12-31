"""Pure protocol tests for CutCat MCP session discovery and receipts."""
from __future__ import annotations

import http.client
import json

from lumen.mcp_server import (
    MCP_SESSION_HEADER,
    CutCatMCPHandler,
    LocalMCPHttpServer,
)
from lumen.model import Editor, Project


def _handler():
    editor = Editor(Project())
    return CutCatMCPHandler(lambda: editor)


def test_initialize_negotiates_session_and_vendor_names_are_not_blocked():
    handler = _handler()
    response = handler.handle_jsonrpc({
        "jsonrpc": "2.0",
        "id": "init-1",
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "clientInfo": {"name": "Claude Desktop", "vendor": "Anthropic"},
        },
    })
    result = response["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["capabilities"]["tools"]["listChanged"] is False
    assert result["sessionId"]
    assert handler.has_session(result["sessionId"])


def test_tool_failure_has_structured_content_receipt():
    handler = _handler()
    init = handler.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    sid = init["result"]["sessionId"]
    response = handler.handle_jsonrpc({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "does_not_exist", "arguments": {}},
    }, session_id=sid)
    result = response["result"]
    assert result["isError"] is True
    assert result["structuredContent"]["ok"] is False
    assert result["structuredContent"]["error"]["code"] == "ValueError"
    assert result["_meta"]["cutcatReceipt"]["requestId"] == "2"


def test_http_returns_and_reuses_mcp_session_header():
    server = LocalMCPHttpServer(_handler(), port=0)
    port = server.start()
    try:
        def call(payload, session=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            headers = {"Content-Type": "application/json", "User-Agent": "Claude Desktop"}
            if session:
                headers[MCP_SESSION_HEADER] = session
            try:
                conn.request("POST", "/mcp", body=json.dumps(payload).encode(), headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                return resp, json.loads(body) if body else None
            finally:
                conn.close()

        init_resp, init_body = call({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        })
        assert init_resp.status == 200
        sid = init_resp.getheader(MCP_SESSION_HEADER)
        assert sid == init_body["result"]["sessionId"]

        list_resp, list_body = call({
            "jsonrpc": "2.0", "id": 2, "method": "tools/list",
        }, sid)
        assert list_resp.status == 200
        assert list_body["result"]["tools"]

        bad_resp, bad_body = call({
            "jsonrpc": "2.0", "id": 3, "method": "ping",
        }, "expired-session")
        assert bad_resp.status == 200
        assert bad_body["error"]["code"] == -32001
    finally:
        server.stop()
