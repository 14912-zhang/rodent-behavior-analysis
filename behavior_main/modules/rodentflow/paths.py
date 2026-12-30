# -*- coding: utf-8 -*-
"""Locate the installed RodentFlow Store app, its models, and its output folder.

RodentFlow is distributed as a Microsoft Store (MSIX) app, so there is no
stable installation path: the package folder carries a version number and is
replaced on every update. Everything here is resolved at call time from the
package folder and the app's own settings file, and every function degrades to
``None``/an empty value instead of raising when the app is not installed.
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
from typing import Dict, List, Optional

PACKAGE_FAMILY = "ZiqingShi.RodentFlow_gr9r1m5qrrk00"
APPLICATION_ID = "App"
AUMID = "{}!{}".format(PACKAGE_FAMILY, APPLICATION_ID)

WINDOWS_APPS = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                            "WindowsApps")
PACKAGE_PATTERN = os.path.join(WINDOWS_APPS, "ZiqingShi.RodentFlow_*_x64__gr9r1m5qrrk00")

# The five pose models the Windows engine expects for the single-animal and
# two-animal workflows. The Store package also ships MouseDetector and
# CylinderPose7; they are listed by ``model_status`` but not required here.
REQUIRED_MODELS = (
    "MousePose6_960_fp32.onnx",
    "WhiteMousePose6_960_fp32.onnx",
    "MousePose6Dyad_960_fp32.onnx",
    "MousePose6DyadBW_960_fp32.onnx",
    "GroupPose6_960_fp32.onnx",
)

_HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(os.path.dirname(_HERE))       # behavior_main/
WORKSPACE_DIR = os.path.dirname(APP_DIR)                # version3/


def workspace_models_dir() -> str:
    """Models copied from the Store package into the workspace."""
    return os.path.join(WORKSPACE_DIR, "RodentFlow-Windows", "models")


def _version_key(path: str):
    name = os.path.basename(path)
    match = re.search(r"ZiqingShi\.RodentFlow_([0-9]+(?:\.[0-9]+)*)_x64", name)
    if not match:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


_INSTALL_CACHE = []      # [] = not looked up yet, [None] = not installed


def _powershell_install_dir() -> Optional[str]:
    """Ask AppX for the package location.

    ``WindowsApps`` itself is not enumerable without special rights, so a
    wildcard glob usually returns nothing even though the package folder is
    readable. ``Get-AppxPackage`` is the supported, permission-free lookup.
    """
    try:
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             "Get-AppxPackage -Name ZiqingShi.RodentFlow | "
             "Select-Object -ExpandProperty InstallLocation"],
            capture_output=True, text=True, timeout=15, **kwargs)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in completed.stdout.splitlines():
        candidate = line.strip()
        if candidate and os.path.isdir(candidate):
            return candidate
    return None


def find_install() -> Optional[Dict[str, str]]:
    """Return the newest installed RodentFlow package, if any."""
    if _INSTALL_CACHE:
        return _INSTALL_CACHE[0]

    candidates = sorted(glob.glob(PACKAGE_PATTERN), key=_version_key, reverse=True)
    if not candidates:
        found = _powershell_install_dir()
        if found:
            candidates = [found]
    for install_dir in candidates:
        exe = os.path.join(install_dir, "RodentFlow.exe")
        if not os.path.isfile(exe):
            continue
        info = {
            "install_dir": install_dir,
            "version": ".".join(str(v) for v in _version_key(install_dir)) or "unknown",
            "exe": exe,
            "models_dir": os.path.join(install_dir, "models"),
            "aumid": AUMID,
        }
        _INSTALL_CACHE[:] = [info]
        return info
    _INSTALL_CACHE[:] = [None]
    return None


def installed_models() -> List[str]:
    """ONNX filenames shipped with the installed package."""
    install = find_install()
    if not install:
        return []
    try:
        return sorted(name for name in os.listdir(install["models_dir"])
                      if name.lower().endswith(".onnx"))
    except OSError:
        return []


def model_status() -> List[Dict[str, object]]:
    """Per-model presence in the installed package and the workspace copy."""
    install = find_install()
    installed_dir = install["models_dir"] if install else ""
    workspace_dir = workspace_models_dir()

    def _has(folder: str, name: str) -> bool:
        return bool(folder) and os.path.isfile(os.path.join(folder, name))

    known = list(REQUIRED_MODELS)
    for name in installed_models():
        if name not in known:
            known.append(name)
    return [{
        "name": name,
        "required": name in REQUIRED_MODELS,
        "installed": _has(installed_dir, name),
        "workspace": _has(workspace_dir, name),
    } for name in known]


def settings_path() -> str:
    local = os.environ.get("LOCALAPPDATA", "")
    return os.path.join(local, "Packages", PACKAGE_FAMILY, "LocalCache",
                        "Local", "RodentFlow", "settings.json")


def _settings() -> Dict[str, object]:
    try:
        with open(settings_path(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def work_folder() -> str:
    """The app's configured WorkFolder (where every run is written)."""
    configured = _settings().get("WorkFolder")
    if isinstance(configured, str) and configured.strip():
        return os.path.expanduser(configured)
    return os.path.join(os.path.expanduser("~"), "Documents", "RodentFlow")


def launch_argv() -> List[str]:
    """Command that activates the Store app without touching WindowsApps exes.

    Packaged apps must be started through their AUMID; executing the exe inside
    ``WindowsApps`` directly bypasses package identity and can fail.
    """
    return ["explorer.exe", "shell:AppsFolder\\" + AUMID]


def open_folder(path: str) -> bool:
    """Open a folder in Explorer; returns False when the path is missing."""
    if not path or not os.path.isdir(path):
        return False
    try:
        os.startfile(path)  # noqa: S606 - Windows shell open
        return True
    except OSError:
        return False
