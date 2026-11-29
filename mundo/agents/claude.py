"""Claude Code backend: `claude -p` with images in the first message, the answer constrained by a JSON schema."""

from __future__ import annotations

import base64
import json
import shutil

from . import SERVER, TOKEN_VARIABLE, Agent

MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
BUILT_IN = "Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch,Agent,TaskStop,Skill,NotebookEdit"  # the agent only looks, answers and calls the session's tools


class ClaudeAgent(Agent):
    def command(self, work, prompt, images, schema, tools, effort):
        executable = shutil.which(self.config.executable or "claude")
        if not executable:
            raise FileNotFoundError("Claude Code CLI not found: install it or set agent.executable")
        argv = [
            executable,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--json-schema",
            json.dumps(schema),
            "--effort",
            effort,
            "--tools",
            "",
            "--disallowedTools",
            BUILT_IN,
            "--permission-mode",
            "dontAsk",
            "--strict-mcp-config",
        ]
        if self.config.model:
            argv += ["--model", self.config.model]
        if tools is not None:
            server = dict(type="http", url=tools.url, headers={"Authorization": f"Bearer ${{{TOKEN_VARIABLE}}}"})
            (work / "mcp.json").write_text(json.dumps({"mcpServers": {SERVER: server}}))
            argv += ["--mcp-config", str(work / "mcp.json"), "--allowedTools", f"mcp__{SERVER}"]
        content = [{"type": "text", "text": prompt}]
        content += [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": MEDIA[image.suffix.lower()],
                    "data": base64.b64encode(image.read_bytes()).decode(),
                },
            }
            for image in images
        ]
        message = {"type": "user", "message": {"role": "user", "content": content}, "parent_tool_use_id": None}
        return argv, json.dumps(message) + "\n", {}

    def answer(self, work, events):
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        if (
            result is None
            or result.get("is_error")
            or result.get("subtype") != "success"
            or "structured_output" not in result
        ):
            raise ValueError(f"the session ended without an answer ({(result or {}).get('subtype', 'no result')})")
        return result["structured_output"], result.get("usage", {})
