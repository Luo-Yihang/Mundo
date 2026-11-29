"""Codex CLI backend: `codex exec` with images attached, the answer constrained by an output schema."""

from __future__ import annotations

import json
import shutil

from . import SERVER, TOKEN_VARIABLE, Agent

DISABLED = (
    "shell_tool",
    "apps",
    "multi_agent",
    "image_generation",
)  # the agent only looks, answers and calls the session's tools


class CodexAgent(Agent):
    def command(self, work, prompt, images, schema, tools, effort):
        executable = shutil.which(self.config.executable or "codex")
        if not executable:
            raise FileNotFoundError("Codex CLI not found: install it or set agent.executable")
        argv = [
            executable,
            "exec",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--json",
            "--output-schema",
            str(work / "schema.json"),
            "--output-last-message",
            str(work / "answer.json"),
            "-c",
            f'model_reasoning_effort="{effort}"',
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            'web_search="disabled"',
        ]
        if self.config.model:
            argv += ["--model", self.config.model]
        for feature in DISABLED:
            argv += ["-c", f"features.{feature}=false"]
        argv += ["-c", f"features.code_mode_host={str(tools is not None).lower()}"]
        if tools is not None:
            server = dict(
                url=tools.url,
                bearer_token_env_var=TOKEN_VARIABLE,
                required=True,
                startup_timeout_sec=20,
                tool_timeout_sec=240,
                default_tools_approval_mode="approve",
            )
            for key, value in server.items():
                argv += ["-c", f"mcp_servers.{SERVER}.{key}={json.dumps(value)}"]
        for image in images:
            argv += ["--image", str(image)]
        return argv + ["-"], prompt, {}

    def answer(self, work, events):
        usage = next((e.get("usage", {}) for e in reversed(events) if e.get("type") == "turn.completed"), None)
        if usage is None or not (work / "answer.json").exists():
            raise ValueError("the session ended without an answer")
        return json.loads((work / "answer.json").read_text()), usage
