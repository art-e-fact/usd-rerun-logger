"""Diffuse material inputs on meshes and boxes, including registered shader defaults."""

from unittest.mock import patch

import pytest
import rerun as rr
from PIL import Image
from pxr import Gf, Sdf, Sdr, Tf, Usd, UsdGeom, UsdShade

from usd_rerun_logger import UsdRerunLogger
from usd_rerun_logger.shader import extract_color_map


@pytest.fixture
def registered_shader(tmp_path, implementation):
    # The 25.11 macOS wheel can report missing bundled resources on first discovery.
    try:
        registry = Sdr.Registry()
    except Tf.ErrorException as error:
        if "Could not find shader resource: shaderDefs.usda" not in str(error):
            raise
        registry = Sdr.Registry()
    definition_path = tmp_path / "colors.usda"
    stage = Usd.Stage.CreateNew(str(definition_path))
    shader = UsdShade.Shader.Define(stage, "/TestDiffuseDefault")
    (tmp_path / "implementation.glslfx").touch()
    shader.SetSourceAsset(Sdf.AssetPath("./implementation.glslfx"), "glslfx")
    name = "diffuseColor" if implementation == "id" else "diffuse_color_constant"
    shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 0, 1))
    stage.GetRootLayer().Save()
    if implementation == "id":
        for result in UsdShade.ShaderDefUtils.GetDiscoveryResults(
            shader, str(definition_path)
        ):
            registry.AddDiscoveryResult(result)
    return definition_path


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


@pytest.mark.parametrize("implementation", ["id", "sourceAsset"])
def test_registered_diffuse_default_and_authored_precedence(
    registered_shader, implementation
):
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/mesh")
    subset = UsdGeom.Subset.CreateGeomSubset(mesh, "subset", UsdGeom.Tokens.face, [0])
    shader = bind_shader(
        subset.GetPrim(), "mdl" if implementation == "sourceAsset" else ""
    )
    if implementation == "id":
        shader.CreateIdAttr("TestDiffuseDefault")
    else:
        shader.SetSourceAsset(Sdf.AssetPath(str(registered_shader)), "glslfx")
        shader.SetSourceAssetSubIdentifier("TestDiffuseDefault", "glslfx")
    assert extract_color_map(subset.GetPrim()) == (None, Gf.Vec3f(1, 0, 1))
    name = "diffuseColor" if implementation == "id" else "diffuse_color_constant"
    color = shader.CreateInput(name, Sdf.ValueTypeNames.Color3f)
    color.Set(Gf.Vec3f(0))
    assert extract_color_map(subset.GetPrim()) == (None, Gf.Vec3f(0))
    color.GetAttr().Block()
    assert extract_color_map(subset.GetPrim()) == (None, None)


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
