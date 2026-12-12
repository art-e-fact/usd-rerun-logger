"""Record encoded USD geometry and track the entity paths owned by each prim."""

from collections.abc import Iterable

import rerun as rr


class VisualRecorder:
    def __init__(self, stream: rr.RecordingStream, *, static: bool = True):
        self._stream = stream
        self._static = static
        self._recorded: set[str] = set()
        self._children: dict[str, set[str]] = {}

    def record(
        self, owner: str, visuals: Iterable[tuple[str, rr.AsComponents]]
    ) -> None:
        if owner in self._recorded:
            return
        for path, geometry in visuals:
            self._stream.log(path, geometry, static=self._static)
            if not self._static and path != owner:
                self._children.setdefault(owner, set()).add(path)
        self._recorded.add(owner)

    def clear_removed(self, current_paths: set[str]) -> None:
        if self._static:
            return
        for owner in self._children.keys() - current_paths:
            for path in self._children[owner]:
                self._stream.log(path, rr.Clear.flat())
            del self._children[owner]
        self._recorded.intersection_update(current_paths)
