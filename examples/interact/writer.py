"""The agent as a writer: questions about pictures, answered with JSON that a check accepts."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

SCHEMA = {
    "type": "object",
    "properties": {"json": {"type": "string"}},
    "required": ["json"],
    "additionalProperties": False,
}


class Writer:
    def __init__(self, agent, workers=3):
        self.agent, self.workers, self.asked = agent, workers, 0

    def ask(self, requests, validate, retries=2, strict=True):
        """requests: [(text, [PIL images])]. Every reply is parsed as JSON and passed to `validate` (one callable, or
        one per request), which returns the cleaned value or raises; a rejected reply is asked again with the reason.
        After `retries` the failure is raised (`strict`) or the value is None."""
        checks = validate if isinstance(validate, list) else [validate] * len(requests)
        results, pending, notes = [None] * len(requests), list(range(len(requests))), {}
        for _ in range(retries + 1):
            batch = [
                (
                    requests[i][0]
                    + (f"\nYour previous reply was rejected: {notes[i]}. Reply again." if i in notes else ""),
                    requests[i][1],
                )
                for i in pending
            ]
            with ThreadPoolExecutor(max(1, min(self.workers, len(batch)))) as pool:
                replies = list(pool.map(self._one, range(self.asked, self.asked + len(batch)), batch))
            self.asked += len(batch)
            failed = []
            for i, reply in zip(pending, replies):
                try:
                    results[i] = checks[i](json.loads(re.sub(r"^```(?:json)?|```$", "", reply.strip(), flags=re.M)))
                except (ValueError, KeyError, TypeError, AssertionError) as error:
                    notes[i] = str(error)[:300] or type(error).__name__
                    failed.append(i)
            pending = failed
            if not pending:
                break
        if pending and strict:
            raise ValueError(f"the agent gave no valid answer: {[notes[i] for i in pending]}")
        return results

    def _one(self, index, request):
        text, images = request
        folder = self.agent.folder / f"pictures_{index:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for k, image in enumerate(images):
            paths.append(folder / f"{k:02d}.jpg")
            image.convert("RGB").save(paths[-1], quality=92)
        prompt = (
            "The pictures are attached in the order the text refers to them.\n\n"
            + text
            + '\n\nPut the JSON value described above, as a string, in the field "json" of your answer.'
        )
        try:
            return self.agent.call(f"ask_{index:04d}", prompt, paths, SCHEMA)["json"]
        except RuntimeError as error:
            print(f"[agent] question {index} failed: {str(error)[:200]}", flush=True)
            return ""
