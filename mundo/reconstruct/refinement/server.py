"""The tool server of an editing session: the editor's tools as a local MCP server over HTTP.

The agent reaches nothing but the tools listed here, on a port of this machine and with the bearer token of the
session. One tool call runs at a time.
"""

import base64
import json
import secrets
import threading
from contextlib import AbstractContextManager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..io import json_default

MAX_REQUEST_BYTES = 1_000_000


def content(data, images=()):
    """The result of a tool call in MCP form: the data as JSON text, followed by the images."""
    result = [{"type": "text", "text": json.dumps(data, ensure_ascii=False, default=json_default)}]
    for path in map(Path, images):
        media = "image/png" if path.suffix == ".png" else "image/jpeg"
        result.append(dict(type="image", mimeType=media, data=base64.b64encode(path.read_bytes()).decode()))
    return dict(content=result, isError=False)


class EditorServer(AbstractContextManager):
    """Serves the tools of `editor`, or only those named in `allowed_tools`, at `url` to requests that carry `token`,
    for as long as the `with` block lasts."""

    def __init__(self, editor, *, allowed_tools=None):
        self.editor = editor
        self.tools = [t for t in editor.tools if allowed_tools is None or t["name"] in allowed_tools]
        self.allowed_tools = {t["name"] for t in self.tools}
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        # a tool call that has started completes before the server closes, also when the agent was interrupted
        self.server.daemon_threads = False
        self.server.block_on_close = True
        self.url = f"http://127.0.0.1:{self.server.server_port}/mcp"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def reply(self, request):
        """The HTTP status and body that answer a JSON-RPC request."""
        method = request["method"]
        if "id" not in request:  # a notification: nothing to answer
            return 202, None
        if method == "initialize":
            result = dict(
                protocolVersion="2024-11-05",
                capabilities=dict(tools={}),
                serverInfo=dict(name="scene-editor", version="1.0"),
            )
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = dict(tools=self.tools)
        elif method == "tools/call":
            name = request["params"]["name"]
            if name not in self.allowed_tools:
                raise ValueError("Tool is not available in this session")
            with self.lock:
                result = self.editor.call(name, request["params"].get("arguments", {}))
        else:
            error = dict(code=-32601, message="Unsupported method")
            return 200, dict(jsonrpc="2.0", id=request["id"], error=error)
        return 200, dict(jsonrpc="2.0", id=request["id"], result=result)


def _handler(owner):
    """The HTTP request handler of `owner`, an EditorServer."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, data=None):
            payload = json.dumps(data).encode() if data is not None else b""
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            authorized = self.path == "/mcp" and secrets.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + owner.token
            )
            if not authorized or self.headers.get("Origin"):  # a request sent by a web page is not the agent's
                self.respond(403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_REQUEST_BYTES:
                    self.respond(413)
                    return
                self.respond(*owner.reply(json.loads(self.rfile.read(size))))
            except (ValueError, KeyError, TypeError) as error:
                self.respond(400, dict(error=str(error)))

    return Handler
