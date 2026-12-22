"""Stage samples record the lifetime of each emitted visual."""

from unittest.mock import patch

import pytest
import rerun as rr
from pxr import Usd, UsdGeom

from usd_rerun_logger import UsdRerunLogger
from usd_rerun_logger.visual import log_visuals


def _define_triangle(stage, path):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    return mesh


def test_temporal_cube_is_emitted_once_per_observed_lifetime():
    stage = Usd.Stage.CreateInMemory()
    stream = rr.RecordingStream("cube-lifetime")
    logger = UsdRerunLogger(stage, recording_stream=stream, static_geometry=False)
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        logger.log_stage()
        assert not log.called
        for size in (2, 6):
            UsdGeom.Cube.Define(stage, "/cube").CreateSizeAttr(size)
            logger.log_stage()
            logger.log_stage()
            assert [type(call.args[2]) for call in log.call_args_list] == [
                rr.Transform3D,
                rr.Boxes3D,
            ]
            box = log.call_args
            assert box.args[1] == "/cube" and not box.kwargs.get("static", False)
            assert box.args[2].half_sizes.as_arrow_array().to_pylist() == [
                [size / 2] * 3
            ]

            log.reset_mock()
            stage.RemovePrim("/cube")
            logger.log_stage()
            logger.log_stage()
            assert log.call_count == 1
            assert log.call_args.args[1] == "/cube"
            clear = log.call_args.args[2]
            assert isinstance(clear, rr.Clear)
            assert clear.is_recursive.as_arrow_array().to_pylist() == [False]
            log.reset_mock()


def test_removed_mesh_clears_only_emitted_subsets_even_with_parent_only_filter():
    stage = Usd.Stage.CreateInMemory()
    stream = rr.RecordingStream("subset-lifetime")
    logger = UsdRerunLogger(
        stage, path_filter="/mesh", recording_stream=stream, static_geometry=False
    )
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        for subset_name in ("left", "right"):
            mesh = UsdGeom.Mesh.Define(stage, "/mesh")
            mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            UsdGeom.Subset.CreateGeomSubset(mesh, subset_name, UsdGeom.Tokens.face, [0])
            UsdGeom.Subset.CreateGeomSubset(mesh, "unused", UsdGeom.Tokens.face, [])
            logger.log_stage()
            subset_path = f"/mesh/{subset_name}"
            assert [
                (call.args[1], call.kwargs.get("static", False))
                for call in log.call_args_list
                if isinstance(call.args[2], rr.Mesh3D)
            ] == [(subset_path, False)]

            log.reset_mock()
            stage.RemovePrim("/mesh")
            logger.log_stage()
            assert sorted(call.args[1] for call in log.call_args_list) == sorted(
                ["/mesh", subset_path]
            )
            for call in log.call_args_list:
                assert isinstance(call.args[2], rr.Clear)
                assert call.args[2].is_recursive.as_arrow_array().to_pylist() == [False]
            log.reset_mock()


def test_default_geometry_is_static_and_emitted_once():
    stage = Usd.Stage.CreateInMemory()
    stream = rr.RecordingStream("static-geometry")
    logger = UsdRerunLogger(stage, recording_stream=stream)
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        for size in (2, 6):
            UsdGeom.Cube.Define(stage, "/cube").CreateSizeAttr(size)
            logger.log_stage()
            stage.RemovePrim("/cube")
            logger.log_stage()
    boxes = [
        call for call in log.call_args_list if isinstance(call.args[2], rr.Boxes3D)
    ]
    assert len(boxes) == 1
    assert boxes[0].kwargs["static"] is True


@pytest.mark.parametrize("static", [True, False])
def test_points_only_mesh_uses_the_recording_policy(static, capsys):
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/points")
    mesh.CreatePointsAttr([(1, 2, 3)])
    UsdGeom.Mesh.Define(stage, "/empty")
    stream = rr.RecordingStream("point-cloud")
    logger = UsdRerunLogger(stage, recording_stream=stream, static_geometry=static)
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        logger.log_stage()
        logger.log_stage()
    points = [
        (call.args[1], call.kwargs["static"])
        for call in log.call_args_list
        if isinstance(call.args[2], rr.Points3D)
    ]
    assert points == [("/points", static)]
    assert capsys.readouterr().out.count("Mesh /empty has no points") == 1


def test_partial_mesh_write_clears_only_the_subset_that_was_written():
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/mesh")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    for name in ("first", "second"):
        UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face, [0])
    stream = rr.RecordingStream("partial-mesh")
    logger = UsdRerunLogger(stage, recording_stream=stream, static_geometry=False)

    def fail_second_subset(stream, path, geometry, **kwargs):
        if path == "/mesh/second":
            raise RuntimeError("write failed")

    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        log.side_effect = fail_second_subset
        with pytest.raises(RuntimeError, match="write failed"):
            logger.log_stage()
        log.reset_mock()
        stage.RemovePrim("/mesh")
        logger.log_stage()
    assert sorted(call.args[1] for call in log.call_args_list) == [
        "/mesh",
        "/mesh/first",
    ]


def test_failed_mesh_write_is_retried_on_the_next_sample():
    stage = Usd.Stage.CreateInMemory()
    mesh = _define_triangle(stage, "/mesh")
    for name in ("first", "second"):
        UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face, [0])
    stream = rr.RecordingStream("retried-mesh")
    logger = UsdRerunLogger(stage, recording_stream=stream, static_geometry=False)
    failures = [RuntimeError("write failed")]

    def fail_second_subset_once(stream, path, geometry, **kwargs):
        if path == "/mesh/second" and failures:
            raise failures.pop()

    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        log.side_effect = fail_second_subset_once
        with pytest.raises(RuntimeError, match="write failed"):
            logger.log_stage()
        log.reset_mock()
        logger.log_stage()
        logger.log_stage()
    assert [
        call.args[1]
        for call in log.call_args_list
        if isinstance(call.args[2], rr.Mesh3D)
    ] == ["/mesh/first", "/mesh/second"]


def test_removed_parent_clears_each_descendant_once_in_path_order():
    stage = Usd.Stage.CreateInMemory()
    stream = rr.RecordingStream("parent-lifetime")
    logger = UsdRerunLogger(stage, recording_stream=stream, static_geometry=False)
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        for _ in range(2):
            UsdGeom.Xform.Define(stage, "/world")
            _define_triangle(stage, "/world/mesh")
            UsdGeom.Cube.Define(stage, "/world/cube")
            logger.log_stage()
            logger.log_stage()
            assert [
                (call.args[1], type(call.args[2]), call.kwargs.get("static", False))
                for call in log.call_args_list
                if not isinstance(call.args[2], rr.Transform3D)
            ] == [("/world/mesh", rr.Mesh3D, False), ("/world/cube", rr.Boxes3D, False)]

            log.reset_mock()
            stage.RemovePrim("/world")
            logger.log_stage()
            logger.log_stage()
            assert [
                (call.args[1], type(call.args[2])) for call in log.call_args_list
            ] == [
                ("/world", rr.Clear),
                ("/world/cube", rr.Clear),
                ("/world/mesh", rr.Clear),
            ]
            log.reset_mock()


def test_log_visuals_writes_static_geometry_at_the_prim_path():
    stage = Usd.Stage.CreateInMemory()
    _define_triangle(stage, "/mesh")
    UsdGeom.Cube.Define(stage, "/cube")
    UsdGeom.Xform.Define(stage, "/xform")
    stream = rr.RecordingStream("log-visuals")
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        for path in ("/mesh", "/cube", "/xform"):
            log_visuals(stream, stage.GetPrimAtPath(path))
    assert [
        (call.args[1], type(call.args[2]), call.kwargs["static"])
        for call in log.call_args_list
    ] == [("/mesh", rr.Mesh3D, True), ("/cube", rr.Boxes3D, True)]


def test_removed_meshes_clear_their_subsets_in_path_order():
    stage = Usd.Stage.CreateInMemory()
    meshes = ["/a", "/b", "/c", "/d"]
    subsets = ["w", "x", "y", "z"]
    for path in reversed(meshes):
        mesh = _define_triangle(stage, path)
        for name in reversed(subsets):
            UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face, [0])
    stream = rr.RecordingStream("subset-order")
    logger = UsdRerunLogger(stage, recording_stream=stream, static_geometry=False)
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        logger.log_stage()
        log.reset_mock()
        for path in meshes:
            stage.RemovePrim(path)
        logger.log_stage()
    assert [call.args[1] for call in log.call_args_list] == [
        f"{mesh}/{subset}" for mesh in meshes for subset in subsets
    ] + meshes
