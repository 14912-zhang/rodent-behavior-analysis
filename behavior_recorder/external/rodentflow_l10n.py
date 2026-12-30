# -*- coding: utf-8 -*-
"""English localization of engine display texts for the Record path.

The Swift engine localizes through ``L10n.tr``, which loads
``EnglishTranslations.json`` and ``L10nPatterns.json`` from ``Bundle.main`` —
the host executable's directory. In the official Windows app those files sit
next to RodentFlow.exe (RodentFlow.App.csproj copies engine/Resources/*.json to
the output); in this Python host ``Bundle.main`` is the interpreter directory,
so the engine's dictionary is empty and ``rf_set_language(0)`` still returns
Chinese handle/zone titles.

This module reproduces ``L10n.english`` (engine Shared/PoseEngine/L10n.swift)
with the same resource files shipped in ``RodentFlow-Windows/runtime``, so the
calibration editor shows exactly the official English words. Display only —
calibration/params sent to the engine are never touched.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

from external.rodentflow_engine import RUNTIME_DIR

_DICTIONARY: Dict[str, str] = {}
_PATTERNS: List[Any] = []
_MEMO: Dict[str, str] = {}
_LOADED = False


def _load() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    try:
        with open(os.path.join(RUNTIME_DIR, "EnglishTranslations.json"),
                  encoding="utf-8") as handle:
            _DICTIONARY.update(json.load(handle))
        with open(os.path.join(RUNTIME_DIR, "L10nPatterns.json"),
                  encoding="utf-8") as handle:
            templates = json.load(handle)
    except (OSError, ValueError):
        return
    # Most specific first (longest fixed text); equal lengths keep file order,
    # as in L10n.dynamicEntries.
    ranked = sorted(
        enumerate(templates),
        key=lambda item: (-len(re.sub(r"\{[0-9]+\}", "",
                                      item[1].get("source", ""))), item[0]))
    for _, template in ranked:
        try:
            regex = re.compile(template["regex"])
        except (re.error, KeyError, TypeError):
            continue
        _PATTERNS.append((regex, template.get("translation", "")))


def english(text: str) -> str:
    """Port of L10n.english: static dictionary, then ranked dynamic patterns."""
    if not text:
        return text
    _load()
    hit = _DICTIONARY.get(text)
    if hit is not None:
        return hit
    if text in _MEMO:
        return _MEMO[text]
    result = text
    for regex, translation in _PATTERNS:
        match = regex.fullmatch(text)
        if match is None:
            continue
        out = translation
        for i in range(match.lastindex or 0, 0, -1):
            captured = match.group(i)
            if captured is None:
                continue
            out = out.replace("{" + str(i - 1) + "}", english(captured))
        result = out
        break
    if len(_MEMO) > 4000:
        _MEMO.clear()
    _MEMO[text] = result
    return result


def translate_view_titles(view: Dict[str, Any]) -> None:
    """Translate handle/zone titles of a setup view in place (display only)."""
    for handle in view.get("handles") or []:
        title = handle.get("title")
        if title:
            handle["title"] = english(str(title))
    for zone in view.get("zones") or []:
        title = zone.get("title")
        if title:
            zone["title"] = english(str(title))