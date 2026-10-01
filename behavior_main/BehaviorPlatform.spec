# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the unified Behavioral Analysis Platform (behavior_main).

Build (from behavior_main/):
    python -m PyInstaller --noconfirm --clean BehaviorPlatform.spec

Result: dist/BehaviorPlatform/BehaviorPlatform.exe  (onedir layout)

Design notes
------------
* onedir (NOT onefile): torch+CUDA DLLs are several GB; onefile would extract
  them to a temp dir on every launch. The EPM default-model lookup also relies
  on the installed layout staying stable.
* The EPM widget/dialogs reference ``epm_analyzer/model/*.pt`` which lives
  OUTSIDE behavior_main in the source tree. The modules were patched to use
  ``sys._MEIPASS`` when frozen, so the two .pt files below are bundled under
  ``<dist>/BehaviorPlatform/_internal/epm_analyzer/model/``.
* tensorrt is excluded on purpose: TensorRT engines are GPU/CUDA-specific and
  must be built on the machine that runs inference (never ship them), and
  ``widgets/model_utils.py`` detects its absence and falls back to the .pt.
  To ship a TensorRT-capable build, remove 'tensorrt' from `excludes`.
"""
import os
from PyInstaller.utils.hooks import collect_data_files

SPECS_DIR = os.path.abspath(SPECPATH)                 # behavior_main/
REPO_DIR = os.path.dirname(SPECS_DIR)                 # version2/
EPM_MODEL_DIR = os.path.join(REPO_DIR, 'epm_analyzer', 'model')

datas = [
    (os.path.join(EPM_MODEL_DIR, 'mouse.pt'), 'epm_analyzer/model'),
    (os.path.join(EPM_MODEL_DIR, 'field.pt'), 'epm_analyzer/model'),
]
# ultralytics cfg/*.yaml etc. (its community hook collects some; this is idempotent)
datas += collect_data_files('ultralytics')

hiddenimports = [
    # resolved dynamically by ultralytics' model loader at runtime
    'ultralytics.nn.tasks',
]

a = Analysis(
    ['main.py'],
    pathex=[SPECS_DIR],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        'tensorrt', 'tkinter',
        # The yolo env has PyQt5 AND PyQt6 installed; matplotlib's backend scan
        # pulls in PyQt6 and PyInstaller 6.x aborts on multiple Qt bindings.
        # matplotlib falls back to PyQt5 gracefully at runtime.
        'PyQt6', 'PySide6', 'PySide2',
        # pandas/matplotlib chain pulls IPython (-> jedi/pygments/sphinx/zmq,
        # hundreds of MB of dead weight); both degrade gracefully without it.
        'IPython',
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='BehaviorPlatform',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # GUI app; flip to True temporarily to see tracebacks
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='BehaviorPlatform',
)
