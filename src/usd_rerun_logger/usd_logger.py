"""Rerun.io logger for any USD stage."""

import fnmatch
from pathlib import Path

from .util import assert_usd_core_dependency

assert_usd_core_dependency()

import rerun as rr  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

from .transfom import log_usd_transform  # noqa: E402
from .util import get_recording_stream  # noqa: E402
from ._visual_recorder import VisualRecorder  # noqa: E402
from .visual import prim_visuals  # noqa: E402

__all__ = [
    "UsdRerunLogger",
]


class UsdRerunLogger:
    """Logs USD (Universal Scene Description) stages to Rerun.io for visualization.

    This logger traverses a USD stage and logs all transforms and visual geometry
    (meshes and cubes) to a Rerun recording stream. It supports incremental
    logging, only re-logging transforms that have changed between calls to :meth:`log_stage`.

    The recording stream can either be provided directly via ``recording_stream``, or
    a new recording stream can be created that saves to ``save_path``. If neither is
    provided, it will try to find it using ``rr.get_data_recording()``. ``save_path``
    takes precedence over ``recording_stream``.

    Parameters
    ----------
    stage:
        The USD stage to log. This is the root of the scene hierarchy that will
        be traversed and logged.
    path_filter:
        Glob pattern(s) to filter which prims are logged. Can be a single pattern
        string or a list of patterns. Patterns starting with ``"!"`` are treated
        as exclusion patterns. For example, ``"/World/*"`` includes only prims
        under ``/World``, while ``"!/World/Hidden/*"`` excludes prims under
        ``/World/Hidden``. If ``None``, all prims are logged.
    recording_stream:
        The Rerun recording stream to use. Ignored if ``save_path`` is provided.
    save_path:
        Path where the Rerun recording will be saved as an ``.rrd`` file. If provided,
        a new recording stream is created that saves to this path.
    application_id:
        Application ID for the Rerun recording. Used when creating a new recording
        stream (either via ``save_path`` or when falling back to a new stream).
        Defaults to ``"usd_logger"`` if not provided.
    static_geometry:
        If ``True`` (default), geometry is logged as static data: it is visible at
        all times on every timeline, also after its prim is removed. Set this to
        ``False`` for scenes that spawn or remove objects: geometry is then logged
        at the stream's current time when a prim appears, cleared when it
        disappears, and logged again when it returns after a :meth:`log_stage`
        call has seen it missing.
        Set the stream time before every :meth:`log_stage` call, including the
        first: geometry exists only on the timelines that were set when its prim
        was first sampled.

    Attributes
    ----------
    stage : Usd.Stage
        The USD stage being logged.
    recording_stream : rr.RecordingStream
        The Rerun recording stream used for logging.

    Notes
    -----
    - Geometry is read once, when its prim is first seen (with
      ``static_geometry=False``: each time the prim appears). Later edits to a
      present prim's geometry or material are not logged, and a mesh sampled
      before its points are authored, or while its topology is invalid, stays
      missing.
    - Transforms are logged every time :meth:`log_stage` is called, but only if
      they have changed since the last call.
    - Prims with ``purpose`` set to ``guide`` are skipped, along with their children.
    - Instance proxies (referenced/instanced prims) are traversed and logged.
    - Removing a prim clears its transform at the current stream time. Its
      geometry is cleared too only with ``static_geometry=False``; static geometry
      stays visible, but without the prim's own transform.

    Examples
    --------
    Log a USD stage to the Rerun viewer:

    .. code-block:: python

       import rerun as rr
       from pxr import Usd
       from usd_rerun_logger import UsdRerunLogger

       rr.init("my_usd_viewer", spawn=True)
       stage = Usd.Stage.Open("my_scene.usda")
       logger = UsdRerunLogger(stage)
       logger.log_stage()

    Save the recording to a file:

    .. code-block:: python

       stage = Usd.Stage.Open("my_scene.usda")
       logger = UsdRerunLogger(stage, save_path="recording.rrd")
       logger.log_stage()

    Filter which prims are logged:

    .. code-block:: python

       # Log only prims under /World/Robots, but exclude /World/Robots/Debug
       logger = UsdRerunLogger(
           stage,
           path_filter=["/World/Robots/*", "!/World/Robots/Debug/*"]
       )
       logger.log_stage()

    Animate a scene by logging at each time step:

    .. code-block:: python

       from pxr import UsdGeom

       rr.init("animated_scene", spawn=True)
       stage = Usd.Stage.Open("my_scene.usda")
       logger = UsdRerunLogger(stage)
       cube = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Cube"))

       for frame in range(100):
           # Edit the stage, here by moving a prim
           cube.SetTranslate((0.1 * frame, 0, 0))
           # Log current state - only changed transforms are re-logged
           rr.set_time("frame", sequence=frame)
           logger.log_stage()

    Record objects that are spawned and removed while logging:

    .. code-block:: python

       logger = UsdRerunLogger(stage, static_geometry=False)

       rr.set_time("frame", sequence=0)
       logger.log_stage()  # /World/Cube appears at frame 0
       stage.RemovePrim("/World/Cube")
       rr.set_time("frame", sequence=1)
       logger.log_stage()  # ...and is gone from frame 1 on
    """

    def __init__(
        self,
        stage: Usd.Stage,
        path_filter: str | list[str] | None = None,
        recording_stream: rr.RecordingStream | None = None,
        save_path: Path | str | None = None,
        application_id: str | None = None,
        *,
        static_geometry: bool = True,
    ):
        """Create the USD Rerun logger."""
        self._stage = stage
        self._recording_stream = get_recording_stream(
            recording_stream=recording_stream,
            save_path=save_path,
            application_id=application_id,
        )
        self._visuals = VisualRecorder(self._recording_stream, static=static_geometry)
        self._last_usd_transforms: dict[
            str, Gf.Matrix4d
        ] = {}  # Track last logged transforms for change detection
        filters = (
            [path_filter] if isinstance(path_filter, str) else list(path_filter or [])
        )
        self._path_filter = filters or None
        include_filters: list[str] = []
        exclude_filters: list[str] = []
        for pattern in filters:
            if pattern.startswith("!") and len(pattern) > 1:
                exclude_filters.append(pattern[1:])
            else:
                include_filters.append(pattern)
        self._include_filter = include_filters or None
        self._exclude_filter = exclude_filters or None
        self._prev_transforms: dict[str, Gf.Matrix4d] = {}

    @property
    def stage(self) -> Usd.Stage:
        """The USD stage being logged."""
        return self._stage

    @property
    def recording_stream(self) -> rr.RecordingStream:
        """The Rerun recording stream used for logging."""
        return self._recording_stream

    def log_stage(self):
        """Log the current state of the USD stage to Rerun.

        Traverses all prims in the stage and logs their transforms and visual
        geometry. Transforms are only re-logged if they have changed since the
        last call. Geometry is logged when a prim is first seen and, with
        ``static_geometry=False``, again when it returns after a call has seen it
        missing.

        Prims with ``purpose`` set to ``guide`` are skipped along with their
        children. Path filters (if configured) are applied to include/exclude
        specific prim paths.

        Removing a prim between calls clears its transform at the current time,
        and with ``static_geometry=False`` its geometry too.
        """
        # Traverse all prims in the stage
        current_paths = set()
        # Using Usd.TraverseInstanceProxies to traverse into instanceable prims (references)
        predicate = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)

        iterator = iter(self._stage.Traverse(predicate))
        for prim in iterator:
            # Skip guides
            if prim.GetAttribute("purpose").Get() == UsdGeom.Tokens.guide:
                iterator.PruneChildren()
                continue

            entity_path = str(prim.GetPath())

            # Apply path filters
            if self._include_filter and not any(
                fnmatch.fnmatch(entity_path, pattern)
                for pattern in self._include_filter
            ):
                continue
            if self._exclude_filter and any(
                fnmatch.fnmatch(entity_path, pattern)
                for pattern in self._exclude_filter
            ):
                continue

            current_paths.add(entity_path)

            # Log transforms for all Xformable prims
            log_usd_transform(self._recording_stream, prim, self._last_usd_transforms)

            self._visuals.record(entity_path, prim_visuals(prim))

        self._visuals.clear_removed(current_paths)
        # Clearing a removed prim's path drops its transform and any temporal
        # geometry logged at that same path.
        for path in sorted(self._last_usd_transforms.keys() - current_paths):
            self._recording_stream.log(path, rr.Clear.flat())
            del self._last_usd_transforms[path]
