from collections.abc import Iterator

import rerun as rr
from pxr import Usd, UsdGeom

from ._visual_recorder import VisualRecorder
from .mesh import mesh_visuals
from .prim import cube_visuals


_ENCODERS = ((UsdGeom.Mesh, mesh_visuals), (UsdGeom.Cube, cube_visuals))


def prim_visuals(prim: Usd.Prim) -> Iterator[tuple[str, rr.AsComponents]]:
    """Yield entity paths and geometry for the first matching USD schema."""
    for schema, encode in _ENCODERS:
        if prim.IsA(schema):
            yield from encode(prim)
            return


def log_visuals(recording_stream: rr.RecordingStream, prim: Usd.Prim):
    """Log visual geometry as static data."""
    VisualRecorder(recording_stream).record(str(prim.GetPath()), prim_visuals(prim))
