from collections.abc import Iterator

from ._visual_recorder import VisualRecorder

from pxr import Usd, UsdGeom
import rerun as rr


def cube_visuals(prim: Usd.Prim) -> Iterator[tuple[str, rr.AsComponents]]:
    """Yield the Rerun box for a cube prim."""
    cube = UsdGeom.Cube(prim)
    entity_path = str(prim.GetPath())
    size_attr = cube.GetSizeAttr()
    size = size_attr.Get() if size_attr else 2.0
    half_size = size / 2.0

    color = None
    display_color_attr = cube.GetDisplayColorAttr()
    if display_color_attr and display_color_attr.HasValue():
        colors = display_color_attr.Get()
        if colors and len(colors) > 0:
            c = colors[0]
            color = (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))

    yield (
        entity_path,
        rr.Boxes3D(
            half_sizes=[half_size, half_size, half_size],
            colors=color,
            fill_mode="solid",
        ),
    )


def log_cube(recording_stream: rr.RecordingStream, prim: Usd.Prim):
    """Log cube geometry as static data."""
    VisualRecorder(recording_stream).record(str(prim.GetPath()), cube_visuals(prim))
