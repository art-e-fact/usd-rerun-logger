"""Stage samples record the lifetime of each emitted visual."""

from unittest.mock import patch

import pytest
import rerun as rr
from pxr import Usd, UsdGeom

from usd_rerun_logger import TemporalUsdRerunLogger, UsdRerunLogger


def test_temporal_cube_is_emitted_once_per_observed_lifetime():
    stage = Usd.Stage.CreateInMemory()
    stream = rr.RecordingStream("cube-lifetime")
    logger = TemporalUsdRerunLogger(stage, recording_stream=stream)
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
    logger = TemporalUsdRerunLogger(stage, path_filter="/mesh", recording_stream=stream)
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


@pytest.mark.parametrize(
    ("logger_type", "static"),
    [(UsdRerunLogger, True), (TemporalUsdRerunLogger, False)],
)
def test_points_only_mesh_uses_the_recording_policy(logger_type, static):
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/points")
    mesh.CreatePointsAttr([(1, 2, 3)])
    UsdGeom.Mesh.Define(stage, "/empty")
    stream = rr.RecordingStream("point-cloud")
    logger = logger_type(stage, recording_stream=stream)
    with patch.object(rr.RecordingStream, "log", autospec=True) as log:
        logger.log_stage()
    points = [
        (call.args[1], call.kwargs["static"])
        for call in log.call_args_list
        if isinstance(call.args[2], rr.Points3D)
    ]
    assert points == [("/points", static)]


def test_partial_mesh_write_clears_only_the_subset_that_was_written():
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/mesh")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    for name in ("first", "second"):
        UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face, [0])
    stream = rr.RecordingStream("partial-mesh")
    logger = TemporalUsdRerunLogger(stage, recording_stream=stream)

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
