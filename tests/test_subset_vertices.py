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
