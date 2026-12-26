"""Remembering the last answer of a slow pure function that is asked the same again."""

from __future__ import annotations


class Same[T]:
    """An argument for `functools.lru_cache` that is the same only if it is the very same object: comparing
    all poses of a clip would take longer than it saves. The cache keeps the object, so no other gets its
    id."""

    __slots__ = ("value",)

    def __init__(self, value: T) -> None:
        self.value = value

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Same) and other.value is self.value
