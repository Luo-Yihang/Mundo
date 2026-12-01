from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from mundo.reconstruct import pipeline
from mundo.reconstruct.io import write_json
from mundo.reconstruct.proposals import boxer


class GeometryFailureTest(unittest.TestCase):
    def test_geometry_failure_releases_waiting_boxer(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            work = {"reconstruction": {"sam3": {}, "boxer": {}, "pi3x": {}}}
            failures = []

            def plan(agent, manifest, prompt, output):
                write_json(output / "input_plan.json", {})
                return {}

            def run_model(command, **kwargs):
                module = command[2]
                if module.endswith(".boxer"):
                    geometry = Path(command[command.index("--geometry") + 1])
                    plan_path = Path(command[command.index("--plan") + 1])
                    try:
                        boxer.wait_for_inputs(geometry, plan_path)
                    except SystemExit as error:
                        failures.append(str(error))
                        return SimpleNamespace(returncode=1)
                return SimpleNamespace(returncode=int(module.endswith(".pi3x")))

            with (
                patch.object(pipeline, "prepare_input", return_value=run / "input.json"),
                patch.object(pipeline.agents, "make_agent", return_value=object()),
                patch.object(pipeline, "plan", side_effect=plan),
                patch.object(pipeline.subprocess, "run", side_effect=run_model),
                patch.object(boxer, "INPUT_WAIT_SECONDS", 0.3),
            ):
                with self.assertRaisesRegex(RuntimeError, "geometry failed"):
                    pipeline.stages(run / "images", run, work, None, None)
            self.assertEqual(failures, ["Inputs never arrived: geometry preparation failed"])
