"""Mundo: Towards Customizable World Models.

reconstruct/   context views -> proxy world (agentic proxy world reconstruction)
simulate/      proxy world + instruction -> motion (code-driven physical simulation)
render/        proxy video + context views -> video (proxy-conditioned video rendering)
"""

import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

W, H, FPS = 640, 480, 24  # frame size and rate of the renderer
CHUNK, STEP, OVERLAP = 124, 90, 34  # frames per chunk, chunk stride, frames a chunk shares with the one before it
CONTEXTS = 12  # context views and reference images the renderer takes per chunk


def frames_for(chunks: int) -> int:
    return CHUNK + STEP * (chunks - 1)


@contextmanager
def workspace(out):
    """A folder in `out` for the intermediate files of a run: removed when the run succeeds, kept when it fails."""
    Path(out).mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="work-", dir=out))
    try:
        yield work
    except BaseException:
        print(f"the intermediate files of the failed run are kept in {work}", file=sys.stderr, flush=True)
        raise
    shutil.rmtree(work)


from .proxy.gl import use_mesa  # noqa: E402

use_mesa()
