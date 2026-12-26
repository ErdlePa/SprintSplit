"""Runs the analysis on every fixture and compares with its `expected.json`.

With `UPDATE_GOLDEN=1` the expected values are rewritten instead; the diff shows what changed.
"""

import json
import os

from tests.golden.snapshot import FIXTURES, differences, encode, fixture_names, report, run


def test_fixtures_match_their_expected_values() -> None:
    names, reports = fixture_names(), []
    assert names
    for name in names:
        actual, expected_file = run(name), FIXTURES / name / "expected.json"
        if os.environ.get("UPDATE_GOLDEN") == "1":
            expected_file.write_text(encode(actual), encoding="utf-8", newline="\n")
            continue
        assert expected_file.exists(), f"{name} has no expected.json; create it with UPDATE_GOLDEN=1"
        if found := differences(json.loads(expected_file.read_text(encoding="utf-8")), actual):
            reports.append(report(found, name))
    assert not reports, "\n".join(reports)
