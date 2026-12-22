"""Record encoded USD geometry and track the entity paths owned by each prim."""

from collections.abc import Iterable

import rerun as rr


class VisualRecorder:
    """Write each prim's geometry once, or once per appearance with ``static=False``.

    A prim (the owner) can emit geometry at its own path and at other paths,
    such as a mesh's material subsets. With ``static=False`` the recorder
    remembers those other paths so they can be cleared when the owner is removed.
    """

    def __init__(self, stream: rr.RecordingStream, *, static: bool = True):
        self._stream = stream
        self._static = static
        self._recorded: set[str] = set()
        self._children: dict[str, set[str]] = {}

    def record(
        self, owner: str, visuals: Iterable[tuple[str, rr.AsComponents]]
    ) -> None:
        """Write ``visuals`` unless ``owner`` was already recorded."""
        if owner in self._recorded:
            return
        for path, geometry in visuals:
            self._stream.log(path, geometry, static=self._static)
            if not self._static and path != owner:
                self._children.setdefault(owner, set()).add(path)
        # Marked only after every write succeeded, so a failed write is retried.
        self._recorded.add(owner)

    def clear_removed(self, current_paths: set[str]) -> None:
        """Forget owners that are not in ``current_paths``; no-op for static data.

        Clears the paths an owner wrote other than its own. The caller clears
        the owner's own path.
        """
        if self._static:
            return
        for owner in sorted(self._children.keys() - current_paths):
            for path in sorted(self._children[owner]):
                self._stream.log(path, rr.Clear.flat())
            del self._children[owner]
        self._recorded.intersection_update(current_paths)
