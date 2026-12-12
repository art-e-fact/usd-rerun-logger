import os
from collections.abc import Iterator

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Sdr, Tf, Usd, UsdShade

from usd_rerun_logger.util import download_image, is_url


def _load_texture(stage, texture_path):
    """Load texture from path."""
    if not texture_path:
        return None
    try:
        # Resolve path relative to stage
        if not os.path.isabs(texture_path):
            stage_path = stage.GetRootLayer().realPath
            if stage_path:
                texture_path = os.path.join(os.path.dirname(stage_path), texture_path)

        if not os.path.exists(texture_path):
            print(f"Warning: Texture file does not exist: {texture_path}")
            return None

        with Image.open(texture_path) as img:
            img = img.convert("RGB")  # Ensure 3 channels
            # mirror the image vertically and horizontally
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            # img = img.transpose(Image.FLIP_LEFT_RIGHT)
            img_data = np.array(img)
            return img_data

    except Exception as e:
        print(f"Failed to load texture {texture_path}: {e}")
        return None


def _resolve_asset_path(asset_path) -> str | None:
    """Resolve an Sdf.AssetPath to an absolute file path.

    Handles both local paths and URLs. For URLs, downloads the image
    to a cache directory and returns the local path.
    """
    if not isinstance(asset_path, Sdf.AssetPath):
        return None

    # TODO: Use Ar.GetResolver().OpenAsset() when it will be available
    path = asset_path.resolvedPath or asset_path.path
    if not path:
        print(f"Failed to resolve asset path: {asset_path}")
        return None

    if is_url(path):
        return download_image(path)

    if os.path.exists(path):
        return path

    path = asset_path.path
    if path:
        if is_url(path):
            return download_image(path)

        if os.path.exists(path):
            return path

    return None


def _shader_default_color(shader: UsdShade.Shader) -> Gf.Vec3f | None:
    if shader.GetImplementationSource() == UsdShade.Tokens.id:
        identifier = shader.GetIdAttr().Get()
        nodes = (
            [Sdr.Registry().GetShaderNodeByIdentifier(identifier)] if identifier else []
        )
    else:
        nodes = (
            shader.GetShaderNodeForSourceType(t)
            for t in shader.GetSourceTypes() or [""]
        )

    for node in nodes:
        if node:
            for name in ("diffuseColor", "diffuse_color_constant"):
                prop = node.GetShaderInput(name)
                value = prop.GetDefaultValue() if prop else None
                if isinstance(value, Gf.Vec3f):
                    return value
    return None


def _color_sources(prim: Usd.Prim) -> Iterator[Gf.Vec3f | Sdf.AssetPath]:
    """Yield supported colors and texture assets in material priority order."""
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not material:
        return
    shader = (
        material.ComputeSurfaceSource()[0] or material.ComputeSurfaceSource("mdl")[0]
    )
    if not shader:
        return

    diffuse = shader.GetInput("diffuseColor")
    texture = shader.GetInput("diffuse_texture")
    constant = shader.GetInput("diffuse_color_constant")
    base_texture = shader.GetInput("base_color_texture")
    if diffuse:
        source = diffuse.GetConnectedSource()
        if source:
            file_input = source[0].GetInput("file")
            asset = file_input.Get() if file_input else None
            if isinstance(asset, Sdf.AssetPath):
                yield asset
            return
        value = diffuse.Get()
        if isinstance(value, (Sdf.AssetPath, Gf.Vec3f)):
            yield value
            return

    if texture:
        source = texture.GetConnectedSource()
        if source:
            file_input = source[0].GetInput(source[1])
            asset = file_input.Get() if file_input else None
            if isinstance(asset, Sdf.AssetPath):
                yield asset
        asset = texture.Get()
        if isinstance(asset, Sdf.AssetPath) and asset.path:
            yield asset

    if constant:
        value = constant.Get()
        if isinstance(value, Gf.Vec3f):
            yield value
            return
    if base_texture and (source := base_texture.GetConnectedSource()):
        file_input = source[0].GetInput("texture")
        asset = file_input.Get() if file_input else None
        if isinstance(asset, Sdf.AssetPath):
            yield asset

    # A blocked value or unsupported connection must not acquire a registry default.
    if any(
        inp
        and (inp.GetAttr().HasAuthoredValueOpinion() or inp.GetAttr().GetConnections())
        for inp in (diffuse, texture, constant, base_texture)
    ):
        return
    try:
        color = _shader_default_color(shader)
    except Tf.ErrorException as error:
        print(f"Failed to read shader definition for {shader.GetPath()}: {error}")
        return
    if color is not None:
        yield color


def extract_color_map(
    prim: Usd.Prim, *, load_textures: bool = True
) -> tuple[np.ndarray | None, Gf.Vec3f | None]:
    """Extract a bound material's diffuse color or, for textured geometry, its image."""
    for value in _color_sources(prim):
        if isinstance(value, Gf.Vec3f):
            return None, value
        if not load_textures:
            break
        path = _resolve_asset_path(value)
        if path:
            return _load_texture(prim.GetStage(), path), None
    if load_textures:
        print(f"Failed to parse color for prim {prim.GetPath()}.")
    return None, None
