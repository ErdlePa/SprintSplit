"""Helpers to convert core types to and from JSON-compatible values.

Field names are camelCase (e.g. in `detections.json`). Reading and writing files is the job of `storage`;
`core` only builds and checks the plain values.
"""

from collections.abc import Mapping
from enum import StrEnum

from sprintsplit.core.errors import InvalidDataError

type JSONObject = dict[str, object]


def read_object(data: object, what: str) -> Mapping[str, object]:
    if not isinstance(data, Mapping):
        raise InvalidDataError(f"{what}: expected an object, got {type(data).__name__}")
    for key in data:
        if not isinstance(key, str):
            raise InvalidDataError(f"{what}: object key {key!r} is not a string")
    return data


def read_list(data: object, what: str) -> list[object]:
    if not isinstance(data, list):
        raise InvalidDataError(f"{what}: expected a list, got {type(data).__name__}")
    return data


def read_field(obj: Mapping[str, object], key: str) -> object:
    try:
        return obj[key]
    except KeyError:
        raise InvalidDataError(f"missing field {key!r}") from None


def to_float(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidDataError(f"{what}: expected a number, got {type(value).__name__}")
    return float(value)


def read_float(obj: Mapping[str, object], key: str) -> float:
    return to_float(read_field(obj, key), f"field {key!r}")


def read_int(obj: Mapping[str, object], key: str) -> int:
    value = read_field(obj, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidDataError(f"field {key!r}: expected an integer, got {type(value).__name__}")
    return value


def read_bool(obj: Mapping[str, object], key: str) -> bool:
    value = read_field(obj, key)
    if not isinstance(value, bool):
        raise InvalidDataError(f"field {key!r}: expected a boolean, got {type(value).__name__}")
    return value


def to_enum[E: StrEnum](value: object, enum: type[E], what: str) -> E:
    try:
        return enum(str(value))
    except ValueError:
        raise InvalidDataError(f"unknown {what} {value!r}") from None


def read_str(obj: Mapping[str, object], key: str) -> str:
    value = read_field(obj, key)
    if not isinstance(value, str):
        raise InvalidDataError(f"field {key!r}: expected a string, got {type(value).__name__}")
    return value
