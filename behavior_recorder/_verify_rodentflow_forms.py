# -*- coding: utf-8 -*-
"""Read-only checks for the RodentFlow task parameter forms and calibration.

Verifies:
  - every form key exists in the engine's default params for all 27 tasks;
  - Barnes holeCount/holeRadius/pokeMargin/holePokeMin match AssayForms;
  - changing holeCount changes the generated hole zones (20 -> 30);
  - representative phase/value-dependent rows and typed values work.

Run:  cd behavior_recorder && python _verify_rodentflow_forms.py
"""

import sys

sys.path.insert(0, ".")

from external.rodentflow_engine import RodentFlowEngine
from external.rodentflow_forms import (
    CHOICE, NUMBER, PERCENT, TOGGLE, ParamValues, common_rows, rows_for,
    unknown_keys,
)


def _rows(paradigm):
    return [row for group in rows_for(paradigm) for row in group.rows]


def _row(paradigm, key):
    return next(row for row in _rows(paradigm) if row.key == key)


def main() -> int:
    engine = RodentFlowEngine()
    catalogue = engine.catalogue()
    paradigms = catalogue.get("paradigms") or []
    assert len(paradigms) >= 27, len(paradigms)

    problems = {}
    for paradigm in paradigms:
        setup = engine.default_setup(paradigm["id"], 1280, 960)
        missing = unknown_keys(paradigm["id"], setup["params"])
        if missing:
            problems[paradigm["id"]] = missing
    assert not problems, problems
    print("form keys OK for {} tasks".format(len(paradigms)))

    barnes = _rows("barnes_maze")
    assert [row.key for row in barnes] == [
        "holeCount", "holeRadius", "pokeMargin", "holePokeMin"]
    count = _row("barnes_maze", "holeCount")
    assert count.kind == NUMBER and count.integer
    assert (count.minimum, count.maximum) == (4, 60)
    radius = _row("barnes_maze", "holeRadius")
    assert (radius.minimum, radius.maximum) == (0.5, 10)
    poke = _row("barnes_maze", "pokeMargin")
    assert (poke.minimum, poke.maximum) == (0, 5)
    minimum = _row("barnes_maze", "holePokeMin")
    assert (minimum.minimum, minimum.maximum) == (0, 2)

    setup = engine.default_setup("barnes_maze", 1280, 960)
    params = dict(setup["params"])
    assert params.get("holeCount") == 20
    session = {
        "paradigm": "barnes_maze", "phase": "Acquisition",
        "calibration": setup["calibration"], "params": params,
        "inference": {"stride": 1, "grayscale": True, "animalCount": 1,
                      "startTime": 0, "endTime": 0, "region": "arena",
                      "arenaMargin": 0.12, "coat": "dark"},
    }
    view = engine.setup_view(session, 1280, 960)
    zones_20 = view["zones"]
    assert sum(1 for zone in zones_20
               if zone["role"] in ("hole", "target")) == 20

    params["holeCount"] = 30
    params["holeRadius"] = 3.25
    params["pokeMargin"] = 1.5
    params["holePokeMin"] = 0.2
    session["params"] = params
    view = engine.setup_view(session, 1280, 960)
    holes = [zone for zone in view["zones"]
             if zone["role"] in ("hole", "target")]
    assert len(holes) == 30, len(holes)
    assert any(zone["id"] == "hole_29" for zone in holes)
    assert view["params"]["holeCount"] == 30
    assert abs(view["params"]["holeRadius"] - 3.25) < 1e-9
    assert abs(view["params"]["holePokeMin"] - 0.2) < 1e-9
    print("Barnes holeCount 20 -> 30 OK ({} hole zones)".format(len(holes)))

    # Representative typed rows / phase and parameter visibility.
    assert _row("novel_object_recognition", "novelObject").kind == CHOICE
    assert _row("novel_object_recognition", "headTolerance").key == "headTolerance"
    assert _row("elevated_plus_maze", "openAxis").kind == CHOICE
    assert _row("open_field", "centerFraction").kind == PERCENT
    assert _row("place_preference", "ppMiddle").kind == TOGGLE
    assert _row("fear_conditioning", "csOnsets").kind == "onsets"
    assert any(row.key == "timeBin" for group in common_rows("open_field")
               for row in group.rows)
    assert not any(row.key == "timeBin"
                   for group in common_rows("fear_conditioning")
                   for row in group.rows)
    print("representative rows OK")

    # The engine silently defaults wrong types; the host must detect it.
    sent = dict(params)
    sent["holeCount"] = "thirty"
    read = dict(params)
    assert ParamValues.differences(sent, read) == ["holeCount"]
    print("parameter type-difference detection OK")
    print("\nAll RodentFlow form checks OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
