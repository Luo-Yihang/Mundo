"""The edge fit: a local refinement of one upright box on image edges the agent matched to its edges.

The parameters the agent chooses among position, size and yaw move within a small trust region, so that the projected
box edges fall on the annotated segments. The observation of every edge in one view is held out of the fit. The fit
is accepted when it lowers the error on the fitted observations and does not raise the error on the held-out ones.
"""

from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from ...program.mesh import matrix_quaternion
from ..composition.program import world_basis
from ..geometry.transforms import box_rotation
from .edges import UNPROJECTED, edge_error, edge_observations, edge_offsets

PARAMETERS = ["x", "y", "z", "sx", "sy", "sz", "yaw"]
SIZE_LIMIT = 0.15  # largest relative change of an extent
YAW_LIMIT = np.deg2rad(15)
HELDOUT_SLACK = 0.5  # pixels the held-out error may rise


def optimize_edges(state, geometry, compile_state, annotations, parameters):
    """Fit `parameters` of the one annotated object. Returns the state to continue with (the fitted state when the
    fit is accepted, the given one otherwise) and the report of the fit."""
    if not parameters or len(parameters) != len(set(parameters)):
        raise ValueError("Choose nonempty unique parameters from " + str(PARAMETERS))
    entries, summary = edge_observations(state["program"], geometry, annotations)
    if len({e["object_id"] for e in entries}) != 1 or len(annotations) != 1:
        raise ValueError("Local refinement needs exactly one object with an observed edge in at least two views")
    oid = entries[0]["object_id"]
    base_scene = compile_state(state)
    actual = next(o for o in base_scene["objects"] if o["id"] == oid)
    if next(o for o in state["program"]["objects"] if o["id"] == oid)["orientation_mode"] != "upright":
        raise ValueError("Local edge refinement currently supports upright proxies")
    position, size, rotation = np.asarray(actual["translation"]), np.asarray(actual["scale"]), box_rotation(actual)
    basis = world_basis(base_scene["scene_frame"])
    indices = [PARAMETERS.index(p) for p in parameters]
    # the position moves by at most a fifth of the largest extent, and between 0.05 and 0.5 scene units
    position_limit = max(0.05, min(float(size.max()) * 0.2, 0.5))
    limits = np.r_[np.repeat(position_limit, 3), np.repeat(SIZE_LIMIT, 3), YAW_LIMIT]

    def candidate(x):
        """The state with the box moved by the step x of the chosen parameters."""
        d = np.zeros(7)
        d[indices] = x
        moved = deepcopy(state)
        target = next(o for o in moved["program"]["objects"] if o["id"] == oid)
        c, s = np.cos(d[6]), np.sin(d[6])
        yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        target["box"] = dict(
            translation=(position + d[:3]).tolist(),
            scale=(size * (1 + d[3:6])).tolist(),
            rotation=matrix_quaternion(basis @ yaw @ basis.T @ rotation),
        )
        return moved

    fitted = [e for e in entries if not e["heldout"]]

    def residual(x):
        scene = compile_state(candidate(x))
        box = next(o for o in scene["objects"] if o["id"] == oid)
        values = []
        for entry in fitted:
            offsets = edge_offsets(box, entry)
            if offsets is None:
                values.extend([UNPROJECTED] * 4)
                continue
            across, beyond = offsets
            values.extend(across.tolist())
            values.extend(beyond.tolist())
        # a weak pull to the start: one projected line must not buy a large change of depth or size
        return np.r_[values, 0.5 * x / limits[indices]]

    def errors(scene):
        return dict(train=edge_error(scene, entries, False), heldout=edge_error(scene, entries, True))

    before = errors(base_scene)
    fit = least_squares(
        residual,
        np.zeros(len(indices)),
        bounds=(-limits[indices], limits[indices]),
        loss="soft_l1",
        f_scale=3.0,
        max_nfev=80,
    )
    proposed = candidate(fit.x)
    after = errors(compile_state(proposed))
    accepted = (
        after["train"]["loss"] < before["train"]["loss"] - 1e-8
        and after["heldout"]["rms_pixels"] <= before["heldout"]["rms_pixels"] + HELDOUT_SLACK
    )
    report = dict(
        object_id=oid,
        parameters=parameters,
        before=before,
        after=after,
        accepted=accepted,
        evaluations=fit.nfev,
        annotation_audit=summary,
        note="Optional finite RGB edge fit; held-out annotations are not ground truth. Re-render and inspect.",
    )
    return proposed if accepted else deepcopy(state), report
