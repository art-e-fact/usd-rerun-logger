"""Diffuse material inputs on meshes and boxes."""

from unittest.mock import patch

import pytest
import rerun as rr
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from usd_rerun_logger import UsdRerunLogger
from usd_rerun_logger.shader import extract_color_map


def bind_shader(prim, context=""):
    stage = prim.GetStage()
    material = UsdShade.Material.Define(stage, "/Material")
    shader = UsdShade.Shader.Define(stage, "/Material/Shader")
    output = shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput(context).ConnectToSource(output)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    return shader


def recorded_cube_color(stage):
    stream = rr.RecordingStream("cube-colors")
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        UsdRerunLogger(stage, recording_stream=stream).log_stage()
    (box,) = (
        call.args[2]
        for call in log.call_args_list
        if isinstance(call.args[2], rr.Boxes3D)
    )
    return box.colors.as_arrow_array().to_pylist()


def test_inherited_solid_material_overrides_cube_display_color():
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, "/World")
    cube = UsdGeom.Cube.Define(stage, "/World/Cube")
    cube.CreateDisplayColorAttr([Gf.Vec3f(0, 1, 0)])
    assert recorded_cube_color(stage) == [0x00FF00FF]
    shader = bind_shader(parent.GetPrim())
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
    assert recorded_cube_color(stage) == [0x000000FF]


def test_cube_colors_are_clamped():
    stage = Usd.Stage.CreateInMemory()
    cube = UsdGeom.Cube.Define(stage, "/Cube")
    cube.CreateDisplayColorAttr([Gf.Vec3f(2, 0.5, -1)])
    assert recorded_cube_color(stage) == [0xFF7F00FF]


@pytest.mark.parametrize(
    ("context", "name", "default"),
    [
        # UsdPreviewSurface specifies its default; an MDL module's is not read.
        ("", "diffuseColor", Gf.Vec3f(0.18)),
        ("mdl", "diffuse_color_constant", None),
    ],
)
def test_unauthored_default_and_authored_precedence(context, name, default):
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/mesh")
    subset = UsdGeom.Subset.CreateGeomSubset(mesh, "subset", UsdGeom.Tokens.face, [0])
    shader = bind_shader(subset.GetPrim(), context)
    if context == "mdl":
        shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    else:
        shader.CreateIdAttr("UsdPreviewSurface")
    assert extract_color_map(subset.GetPrim()) == (None, default)
    color = shader.CreateInput(name, Sdf.ValueTypeNames.Color3f)
    assert extract_color_map(subset.GetPrim()) == (None, default)
    color.Set(Gf.Vec3f(0))
    assert extract_color_map(subset.GetPrim()) == (None, Gf.Vec3f(0))
    color.GetAttr().Block()
    assert extract_color_map(subset.GetPrim()) == (None, None)


def test_texture_precedes_constant_and_unresolved_texture_falls_back(tmp_path):
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/mesh")
    shader = bind_shader(mesh.GetPrim(), "mdl")
    red = Gf.Vec3f(1, 0, 0)
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(red)
    texture = shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
    texture.Set(Sdf.AssetPath(str(tmp_path / "missing.png")))
    assert extract_color_map(mesh.GetPrim()) == (None, red)
    path = tmp_path / "diffuse.png"
    Image.new("RGB", (1, 1), (11, 22, 33)).save(path)
    texture.Set(Sdf.AssetPath(str(path)))
    image, color = extract_color_map(mesh.GetPrim())
    assert color is None
    assert image.tolist() == [[[11, 22, 33]]]


def test_connected_color_is_not_replaced_by_the_default():
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/mesh")
    shader = bind_shader(mesh.GetPrim())
    shader.CreateIdAttr("UsdPreviewSurface")
    material = UsdShade.Material.Get(stage, "/Material")
    interface = material.CreateInput("color", Sdf.ValueTypeNames.Color3f)
    interface.Set(Gf.Vec3f(1, 0, 0))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        interface
    )
    # A color behind a connection is not read; the default must not stand in for it.
    assert extract_color_map(mesh.GetPrim()) == (None, None)


def test_texture_input_precedes_constant_color_unless_empty(tmp_path):
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, "/World")
    cube = UsdGeom.Cube.Define(stage, "/World/Cube")
    cube.CreateDisplayColorAttr([Gf.Vec3f(0, 1, 0)])
    mesh = UsdGeom.Mesh.Define(stage, "/World/Mesh")
    shader = bind_shader(parent.GetPrim(), "mdl")
    red = Gf.Vec3f(1, 0, 0)
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(red)
    texture = shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
    texture.Set(Sdf.AssetPath(""))
    assert recorded_cube_color(stage) == [0xFF0000FF]
    # Some Isaac assets connect the shader's input to a material input left empty.
    material = UsdShade.Material.Get(stage, "/Material")
    interface = material.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
    interface.Set(Sdf.AssetPath(""))
    texture.ConnectToSource(interface)
    assert recorded_cube_color(stage) == [0xFF0000FF]
    assert extract_color_map(mesh.GetPrim()) == (None, red)
    path = tmp_path / "diffuse.png"
    Image.new("RGB", (1, 1), (11, 22, 33)).save(path)
    interface.Set(Sdf.AssetPath(str(path)))
    # A box has no texture, so a textured cube falls back to its display color.
    assert recorded_cube_color(stage) == [0x00FF00FF]
    image, color = extract_color_map(mesh.GetPrim())
    assert color is None
    assert image.tolist() == [[[11, 22, 33]]]


@pytest.mark.parametrize("texture_input", ["connected", "diffuse_texture"])
def test_textured_mesh_loads_image_and_cube_uses_display_color(tmp_path, texture_input):
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, "/World")
    cube = UsdGeom.Cube.Define(stage, "/World/Cube")
    cube.CreateDisplayColorAttr([Gf.Vec3f(0, 1, 0)])
    shader = bind_shader(parent.GetPrim())
    asset = Sdf.AssetPath("https://example.invalid/diffuse.png")
    if texture_input == "connected":
        reader = UsdShade.Shader.Define(stage, "/Material/Texture")
        reader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(asset)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            reader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
    else:
        shader.CreateInput(texture_input, Sdf.ValueTypeNames.Asset).Set(asset)
        shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(1, 0, 0)
        )
    path = tmp_path / "diffuse.png"
    Image.new("RGB", (1, 1), (11, 22, 33)).save(path)
    with patch(
        "usd_rerun_logger.shader.download_image", return_value=str(path)
    ) as download:
        assert recorded_cube_color(stage) == [0x00FF00FF]
        download.assert_not_called()
        mesh = UsdGeom.Mesh.Define(stage, "/World/Mesh")
        image, color = extract_color_map(mesh.GetPrim())
        assert color is None
        assert image.tolist() == [[[11, 22, 33]]]
        download.assert_called_once_with(asset.path)


@pytest.mark.parametrize(
    ("material", "message"),
    [
        (None, "No material found for prim /World/Mesh."),
        ("no surface", "Failed to parse color for prim /World/Mesh."),
        ("other shader", "Failed to parse color for prim /World/Mesh."),
    ],
)
def test_missing_color_is_reported_for_meshes_but_not_cubes(material, message, capsys):
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, "/World")
    cube = UsdGeom.Cube.Define(stage, "/World/Cube")
    cube.CreateDisplayColorAttr([Gf.Vec3f(0, 1, 0)])
    if material == "other shader":
        bind_shader(parent.GetPrim()).CreateIdAttr("ND_standard_surface")
    elif material:
        UsdShade.MaterialBindingAPI.Apply(parent.GetPrim()).Bind(
            UsdShade.Material.Define(stage, "/Material")
        )
    assert recorded_cube_color(stage) == [0x00FF00FF]
    assert capsys.readouterr().out == ""
    mesh = UsdGeom.Mesh.Define(stage, "/World/Mesh")
    assert extract_color_map(mesh.GetPrim()) == (None, None)
    assert capsys.readouterr().out.splitlines() == [message]
