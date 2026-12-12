from pxr import Usd, UsdGeom
import rerun as rr

from .shader import extract_color_map


def log_cube(recording_stream: rr.RecordingStream, prim: Usd.Prim):
    """Log a cube prim as a Rerun box."""
    cube = UsdGeom.Cube(prim)
    entity_path = str(prim.GetPath())
    size_attr = cube.GetSizeAttr()
    size = size_attr.Get() if size_attr else 2.0
    half_size = size / 2.0

    _, color = extract_color_map(prim, load_textures=False)
    if color is None:
        display_colors = cube.GetDisplayColorAttr().Get()
        color = display_colors[0] if display_colors else None

    recording_stream.log(
        entity_path,
        rr.Boxes3D(
            half_sizes=[half_size, half_size, half_size],
            colors=tuple(int(max(0, min(1, c)) * 255) for c in color)
            if color is not None
            else None,
            fill_mode="solid",
        ),
        static=True,
    )
