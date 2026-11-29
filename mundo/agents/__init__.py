"""The agent: a coding-agent CLI that looks at images, answers with JSON of a given schema and, during an editing
session, calls the tools of one MCP server. Codex and Claude Code are supported behind the same interface.

  agent = make_agent(folder, {'backend': 'codex', 'model': 'gpt-6-astra'})
  plan = agent.call('plan', prompt, images, schema)
  result = agent.call('edit', prompt, images, schema, tools=server)        # server: an MCP endpoint with .url and .token

Every call is a fresh session. Its prompt, event stream and answer are kept in folder/<name>/.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

SERVER = "scene_editor"  # name under which the MCP server of an editing session is registered
TOKEN_VARIABLE = "MUNDO_TOOLS_TOKEN"  # environment variable that carries its bearer token to the CLI
BUSY = (
    "at capacity",
    "429",
    "too many requests",
    "rate_limit",
    "overloaded",
    "temporarily unavailable",
    "502",
    "503",
    "529",
    "stream disconnected",
    "connection reset",
)


@dataclass
class AgentConfig:
    backend: str = "codex"  # 'codex' or 'claude'
    model: str | None = None  # default: the backend's default model
    effort: str = "medium"  # reasoning effort
    executable: str | None = None  # default: `codex` or `claude` on PATH
    timeout: int = 900  # seconds one call may take
    retries: tuple = (30, 90, 180)  # waits before repeating a call the service was too busy to answer


class AgentError(RuntimeError):
    def __init__(self, message, timed_out=False, busy=False):
        super().__init__(message)
        self.timed_out, self.busy = timed_out, busy


class Agent:
    """One backend. A subclass builds the command line of a call and reads the answer from its event stream."""

    executable = None

    def __init__(self, folder, config: AgentConfig | None = None):
        self.folder, self.config = Path(folder), config or AgentConfig()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.calls = []  # [{'name', 'seconds', 'usage'}] of the calls made so far

    def command(self, work, prompt, images, schema, tools, effort):
        """(argv, text for stdin, environment additions) of one call; `work` is the call's folder."""
        raise NotImplementedError

    def answer(self, work, events):
        """(answer object, usage) read from the finished call; raises ValueError when there is none."""
        raise NotImplementedError

    def call(self, name, prompt, images=(), schema=None, *, tools=None, timeout=None, effort=None):
        """Ask once and return the JSON answer. A call the service was too busy to answer is repeated after a wait.
        `timeout` and `effort` replace the configured values for this call. Raises AgentError, whose `timed_out` and
        `busy` say whether the call can simply be made again."""
        for attempt, wait in enumerate((*self.config.retries, None)):
            try:
                return self._call(
                    name if not attempt else f"{name}_retry{attempt}",
                    prompt,
                    images,
                    schema,
                    tools,
                    timeout or self.config.timeout,
                    effort or self.config.effort,
                )
            except AgentError as error:
                if not error.busy or wait is None:
                    raise
                print(f"[agent] {name}: the service is busy, asking again in {wait} s", flush=True)
                time.sleep(wait)

    def _call(self, name, prompt, images, schema, tools, timeout, effort):
        work = self.folder / name
        if work.exists():
            raise FileExistsError(f"{work} exists: every call needs its own name")
        work.mkdir(parents=True)
        (work / "prompt.txt").write_text(prompt)
        (work / "schema.json").write_text(json.dumps(schema))
        images = [Path(p).resolve() for p in images]
        argv, stdin, extra = self.command(work, prompt, images, schema, tools, effort)
        environment = dict(os.environ, **extra)
        if tools is not None:
            environment[TOKEN_VARIABLE] = tools.token
            for key in ("NO_PROXY", "no_proxy"):
                environment[key] = ",".join(filter(None, [environment.get(key, ""), "127.0.0.1", "localhost"]))
        tick, timed_out = time.monotonic(), False
        with (work / "events.jsonl").open("w") as events, (work / "stderr.txt").open("w") as errors:
            process = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=events,
                stderr=errors,
                text=True,
                env=environment,
                cwd=work,
                start_new_session=True,
            )
            try:
                process.communicate(stdin, timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                _stop(process)
            except BaseException:
                _stop(process)
                raise
        log = (work / "events.jsonl").read_text()
        record = dict(name=name, seconds=round(time.monotonic() - tick, 1), usage={})
        self.calls.append(record)
        try:
            if timed_out:
                raise ValueError(f"no answer within {timeout} s")
            result, record["usage"] = self.answer(
                work, [json.loads(line) for line in log.splitlines() if line.startswith("{")]
            )
        except ValueError as error:
            tail = (log[-20000:] + (work / "stderr.txt").read_text()[-4000:]).lower()
            raise AgentError(
                f"agent call {name} failed: {error} (see {work})",
                timed_out,
                busy=not timed_out and any(m in tail for m in BUSY),
            ) from None
        (work / "response.json").write_text(json.dumps(result, indent=1))
        return result


def _stop(process):
    """End the CLI and everything it started."""
    for sign in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sign)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


def make_agent(folder, config=None) -> Agent:
    """The agent of a settings block such as {'backend': 'claude', 'model': 'claude-opus-5-5'}."""
    from .claude import ClaudeAgent
    from .codex import CodexAgent

    config = config if isinstance(config, AgentConfig) else AgentConfig(**(config or {}))
    backends = dict(codex=CodexAgent, claude=ClaudeAgent)
    if config.backend not in backends:
        raise ValueError(f"unknown agent backend {config.backend!r}: use one of {sorted(backends)}")
    return backends[config.backend](folder, config)
