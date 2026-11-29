"""The agent's code edits: a small Python vocabulary run on the boxes of the scene program.

The agent edits the scene by writing code over `objects` (every box of the program as an object with a location, a
rotation and a scale, see transforms.py) and over the records of the scene program. The code is checked against a
fixed vocabulary (arithmetic, variables, conditionals, bounded loops, helper functions, list and dictionary edits)
and then run here, with nothing in reach but that vocabulary. Afterwards the boxes whose transform changed are read
back into the program. Mesh and material edits are refused, since the scene program has no place to keep them.
"""

import ast
import json
import math
import sys
import time
import traceback
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..io import read_json, write_json
from .transforms import Box, Euler, Quaternion, Vector

MAX_CHARACTERS, MAX_NODES = 64_000, 15_000  # size of one edit
TRANSFORMS = {"location", "rotation_quaternion", "rotation_euler", "scale", "dimensions", "rotation_mode"}
COMPONENTS = {"x", "y", "z", "w"}
MATH = "sin cos tan radians degrees pi sqrt atan2".split()  # what the code has of the math module
# attributes that may be read or called: vector components, math, and methods of lists, dictionaries and strings
ATTRS = (
    TRANSFORMS
    | COMPONENTS
    | set(MATH)
    | set("get append pop update items values keys extend replace title startswith endswith".split())
)
CALLS = set(
    "len range enumerate zip min max abs float int list dict tuple round sum next sorted".split()
    + "Vector Quaternion Euler deepcopy".split()
)
SYNTAX = tuple(
    getattr(ast, name)
    for name in (
        "Module Assign AugAssign Expr For If Pass Break Continue Name Constant List Tuple Dict Subscript Slice "
        "Attribute Call keyword BinOp UnaryOp BoolOp Compare IfExp Load Store operator unaryop boolop cmpop "
        "FunctionDef arguments arg Return ListComp DictComp comprehension GeneratorExp Assert"
    ).split()
)

SHARED = ("program", "contract", "understanding", "bindings")  # the records of the editing state the code may change
MAX_RANGE = 256  # elements of one range()
MAX_SECONDS = 120  # running time of one edit
CODE_NAME = "agent_edit.py"  # the name of the agent's code in the error messages it gets


def bounded_range(*args):
    """range() of at most MAX_RANGE elements."""
    r = range(*args)
    if len(r) > MAX_RANGE:
        raise ValueError(f"range exceeds {MAX_RANGE} elements")
    return r


BUILTINS = dict(  # the only built-in functions the code can name
    len=len,
    range=bounded_range,
    enumerate=enumerate,
    zip=zip,
    min=min,
    max=max,
    abs=abs,
    float=float,
    int=int,
    list=list,
    dict=dict,
    tuple=tuple,
    round=round,
    sum=sum,
    next=next,
    sorted=sorted,
)


def validate_code(source):
    """Refuse code outside the editing vocabulary; the message tells the agent what is not available."""
    if not isinstance(source, str) or not source.strip() or len(source) > MAX_CHARACTERS:
        raise ValueError("Editing code must be nonempty, at most 64000 characters")
    nodes = list(ast.walk(ast.parse(source)))
    functions = {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
    if any(name.startswith("_") or name in CALLS for name in functions):
        raise ValueError("Helper names must be public and cannot replace editing builtins")
    if len(nodes) > MAX_NODES:
        raise ValueError("Editing code exceeds node limit")
    for node in nodes:
        if not isinstance(node, SYNTAX):
            raise ValueError(
                f"Unsupported editing syntax: {type(node).__name__}; imports and mesh operations are not exposed"
            )
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise ValueError("Function decorators are not exposed")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("Private names are not exposed")
        if isinstance(node, ast.Attribute):
            if node.attr not in ATTRS:
                raise ValueError(f"Unsupported attribute {node.attr}; use native transforms or program room records")
            if isinstance(node.ctx, ast.Store) and node.attr not in TRANSFORMS | COMPONENTS:
                raise ValueError("Only native transform attributes are assignable")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in CALLS | functions:
                    raise ValueError("Unsupported function call: " + node.func.id)
            elif not isinstance(node.func, ast.Attribute) or node.func.attr not in ATTRS - TRANSFORMS:
                raise ValueError(
                    "Unsupported function call: "
                    + ast.unparse(node.func)
                    + "; use supported public helpers or explicit list/dict edits"
                )
    return source


def time_limit(seconds):
    """A trace function that stops the code it follows once `seconds` have passed."""
    deadline = time.monotonic() + seconds

    def trace(frame, event, argument):
        if time.monotonic() > deadline:
            raise TimeoutError(f"editing code ran longer than {seconds} seconds")
        return trace

    return trace


def execute(source, state, boxes):
    """Run checked code on the editing state and the boxes, in place."""
    scope = dict(
        __builtins__=BUILTINS,
        objects=boxes,
        math=SimpleNamespace(**{name: getattr(math, name) for name in MATH}),
        Vector=Vector,
        Quaternion=Quaternion,
        Euler=Euler,
        deepcopy=deepcopy,
        **{key: state[key] for key in SHARED},
    )
    tracing = sys.gettrace()
    sys.settrace(time_limit(MAX_SECONDS))
    try:
        exec(compile(source, CODE_NAME, "exec"), scope, scope)
    finally:
        sys.settrace(tracing)
    for key in SHARED:
        state[key] = scope[key]


def failure(error):
    """What the agent is told of an error in its code: where in the code it arose, and the error."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == CODE_NAME]
    return "".join(traceback.format_list(frames)) + "".join(traceback.format_exception_only(type(error), error))


def run_code_edit(scene, state, source, output):
    """Run the agent's code on the editing state `state` and on the boxes of `scene`, the scene compiled from it.

    Returns the editing state after the code, in which every box whose transform object the code changed has that
    transform, and the ids of those boxes under `native_transform_edits`. The folder `output` keeps the code and the
    state before and after it. A refused or failing edit raises ValueError and changes nothing."""
    validate_code(source)
    output = Path(output)
    write_json(output / "before.json", state)
    (output / "edit.py").write_text(source)
    state = read_json(output / "before.json")
    ids = {o["id"] for o in state["program"]["objects"]}
    boxes = {
        o["id"]: Box(o["translation"], o["rotation"], o["scale"])
        for o in scene["objects"]
        if o["representation"] == "box" and o["id"] in ids
    }
    before = {oid: box.snapshot() for oid, box in boxes.items()}
    try:
        with np.errstate(all="ignore"):  # a number out of range is refused below, when the state is written
            execute(source, state, boxes)
            changed = []
            for record in state["program"]["objects"]:
                oid = record["id"]
                if oid not in boxes or boxes[oid].snapshot() == before[oid]:
                    continue
                translation, rotation, scale = boxes[oid].transform()
                record["box"] = dict(translation=translation, rotation=rotation, scale=scale)
                changed.append(oid)
        state["native_transform_edits"] = changed
        text = json.dumps(state, allow_nan=False)
    except Exception as error:
        raise ValueError("Editing code failed; scene unchanged. " + failure(error)[-3500:]) from None
    (output / "after.json").write_text(text)
    return json.loads(text)
