"""Material subsets retain only referenced vertices, with aligned normals and UVs."""

from unittest.mock import patch

import numpy as np
import pytest
import rerun as rr
from pxr import Sdf, Usd, UsdGeom

from usd_rerun_logger import UsdRerunLogger


@pytest.mark.parametrize("interpolation", ["vertex", "faceVarying"])
def test_subset_payload_preserves_triangles_and_attributes_without_unused_vertices(
    interpolation,
):
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/mesh")
    mesh.CreatePointsAttr([(99, 99, 99), (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
    indices = [3, 1, 2, 2, 3, 4]
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr(indices)
    normals = [(0, 0, 1), (0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, -1)]
    uv = [(99, 99), (0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)]
    mesh.CreateNormalsAttr(
        [normals[i] for i in indices] if interpolation == "faceVarying" else normals
    )
    mesh.SetNormalsInterpolation(interpolation)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation
    ).Set([uv[i] for i in indices] if interpolation == "faceVarying" else uv)
    UsdGeom.Subset.CreateGeomSubset(mesh, "a", UsdGeom.Tokens.face, [0])
    UsdGeom.Subset.CreateGeomSubset(mesh, "b", UsdGeom.Tokens.face, [1])
    stream = rr.RecordingStream("subset-test")
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        UsdRerunLogger(stage, recording_stream=stream).log_stage()
    payloads = {
        call.args[1]: call.args[2]
        for call in log.call_args_list
        if isinstance(call.args[2], rr.Mesh3D)
    }
    expected = {
        "/mesh/a": (
            [[0, 1, 0], [0, 0, 0], [1, 0, 0]],
            [[1, 0, 0], [0, 0, 1], [0, 1, 0]],
            [[0, 0.5], [0, 0], [0.5, 0]],
        ),
        "/mesh/b": (
            [[1, 0, 0], [0, 1, 0], [1, 1, 0]],
            [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
            [[0.5, 0], [0, 0.5], [0.5, 0.5]],
        ),
    }
    assert payloads.keys() == expected.keys()
    for entity, (positions, normals, uv) in expected.items():
        payload = payloads[entity]
        triangles = np.asarray(payload.triangle_indices.as_arrow_array().to_pylist())
        assert len(payload.vertex_positions.as_arrow_array()) == 3
        for field, values in [
            ("vertex_positions", positions),
            ("vertex_normals", normals),
            ("vertex_texcoords", uv),
        ]:
            attribute = getattr(payload, field).as_arrow_array().to_pylist()
            assert np.asarray(attribute)[triangles].tolist() == [values]


def test_subset_payload_keeps_full_arrays_with_uniform_normals():
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/mesh")
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 1, 1)]
    normals = [(0, 0, 1), (1, 0, 0)]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 2, 0, 3])
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    UsdGeom.Subset.CreateGeomSubset(mesh, "subset", UsdGeom.Tokens.face, [1])

    stream = rr.RecordingStream("subset-test")
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        UsdRerunLogger(stage, recording_stream=stream).log_stage()

    [(path, payload)] = [
        call.args[1:]
        for call in log.call_args_list
        if isinstance(call.args[2], rr.Mesh3D)
    ]
    assert path == "/mesh/subset"
    assert payload.vertex_positions.as_arrow_array().to_pylist() == [
        list(p) for p in points
    ]
    assert payload.vertex_normals.as_arrow_array().to_pylist() == [
        list(n) for n in normals
    ]
    assert payload.triangle_indices.as_arrow_array().to_pylist() == [[2, 0, 3]]


@pytest.mark.parametrize(
    ("indices", "counts"),
    [([0, 1, -1], [3]), ([0, 1, 3], [3]), ([0, 1, 2], [4]), ([0, 1, 2, 0], [3])],
    ids=[
        "negative-index",
        "index-past-points",
        "counts-exceed-indices",
        "indices-exceed-counts",
    ],
)
@pytest.mark.parametrize("variant", ["indexed", "subset", "face-varying"])
def test_mesh_with_invalid_topology_is_skipped_with_one_warning(
    indices, counts, variant, capsys
):
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/bad")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    if variant == "subset":
        UsdGeom.Subset.CreateGeomSubset(mesh, "subset", UsdGeom.Tokens.face, [0])
    if variant == "face-varying":
        mesh.CreateNormalsAttr([(0, 0, 1)] * 3)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    # Traversed after the bad mesh: the rest of the stage must still be logged.
    UsdGeom.Cube.Define(stage, "/cube")

    stream = rr.RecordingStream("subset-test")
    logger = UsdRerunLogger(stage, recording_stream=stream)
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        logger.log_stage()
        logger.log_stage()

    geometry = {
        call.args[1]: type(call.args[2])
        for call in log.call_args_list
        if isinstance(call.args[2], (rr.Mesh3D, rr.Points3D, rr.Boxes3D))
    }
    assert geometry == {"/cube": rr.Boxes3D}
    assert capsys.readouterr().out.count("Skipping mesh /bad: ") == 1


def test_mesh_with_int64_topology_arrays_is_logged():
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(
        """#usda 1.0
        def Mesh "mesh"
        {
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            int64[] faceVertexCounts = [3]
            int64[] faceVertexIndices = [0, 1, 2]
        }
        """
    )
    stage = Usd.Stage.Open(layer)

    stream = rr.RecordingStream("subset-test")
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        UsdRerunLogger(stage, recording_stream=stream).log_stage()

    [mesh] = [
        call.args[2]
        for call in log.call_args_list
        if isinstance(call.args[2], rr.Mesh3D)
    ]
    assert mesh.triangle_indices.as_arrow_array().to_pylist() == [[0, 1, 2]]
