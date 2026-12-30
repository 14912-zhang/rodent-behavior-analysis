# -*- coding: utf-8 -*-
"""Headless import smoke test for the standalone Behavior Recorder.

Verifies the full import chain — theme, config, shared widgets/export,
camera, library, and the EPM/OFT/Barnes/NOR analysis engines plus the generic
analyze UI — without a GUI event loop, camera, or model weights. Exits
non-zero on the first failure.

Run:  cd behavior_recorder && python _verify_imports.py
"""

import sys
import traceback

sys.path.insert(0, '.')


def check(label, fn):
    try:
        fn()
        print(f'{label} OK')
    except Exception:
        traceback.print_exc()
        sys.exit(1)


# -- shared infrastructure ------------------------------------------------
check('theme', lambda: __import__('theme'))
check('config', lambda: __import__('config'))
check('widgets.image_label',
      lambda: __import__('widgets.image_label', fromlist=['ScaledImageLabel']))
check('widgets.plot_canvas',
      lambda: __import__('widgets.plot_canvas', fromlist=['PlotCanvas']))
check('export.excel_export',
      lambda: __import__('export.excel_export', fromlist=['export_batch_excel']))
check('export.chart_export',
      lambda: __import__('export.chart_export', fromlist=['export_charts']))
check('export.csv_export',
      lambda: __import__('export.csv_export', fromlist=['write_rows_csv']))

# -- camera ---------------------------------------------------------------
check('camera.camera_manager',
      lambda: __import__('camera.camera_manager', fromlist=['enumerate_cameras']))
check('camera.recording_thread',
      lambda: __import__('camera.recording_thread', fromlist=['RecordingThread']))
check('camera.session_log',
      lambda: __import__('camera.session_log',
                         fromlist=['TimestampLog', 'timestamp_path_for']))
check('camera.preview_thread',
      lambda: __import__('camera.preview_thread', fromlist=['PreviewThread']))
check('camera.synthetic_source',
      lambda: __import__('camera.synthetic_source',
                         fromlist=['SyntheticFrameSource']))

# -- library --------------------------------------------------------------
check('library.session',
      lambda: __import__('library.session', fromlist=['RecordingSession']))
check('library.library_store',
      lambda: __import__('library.library_store', fromlist=['LibraryStore']))

# -- analysis engines (each worker carries the uniform API) --------------
check('analysis.epm.models',
      lambda: __import__('analysis.epm.models', fromlist=['ROIManager']))
check('analysis.epm.roi_manager',
      lambda: __import__('analysis.epm.roi_manager', fromlist=['ROIManager']))
check('analysis.epm.analyzer',
      lambda: __import__('analysis.epm.analyzer', fromlist=['TrackingAnalyzer']))
check('analysis.epm.worker',
      lambda: __import__('analysis.epm.worker', fromlist=['AnalysisThread']))
check('analysis.epm.dialogs',
      lambda: __import__('analysis.epm.dialogs',
                         fromlist=['ROICalibrationDialog']))
check('analysis.epm.cross_fit',
      lambda: __import__('analysis.epm.cross_fit', fromlist=['fit_plus_maze']))

check('analysis.oft.roi_manager',
      lambda: __import__('analysis.oft.roi_manager', fromlist=['OFTRoiManager']))
check('analysis.oft.analyzer',
      lambda: __import__('analysis.oft.analyzer', fromlist=['OFTAnalyzer']))
check('analysis.oft.worker',
      lambda: __import__('analysis.oft.worker',
                         fromlist=['OFTAnalysisThread']))
check('analysis.oft.dialogs',
      lambda: __import__('analysis.oft.dialogs', fromlist=['OFTRoiDialog']))

check('analysis.barnes.roi_manager',
      lambda: __import__('analysis.barnes.roi_manager',
                         fromlist=['BarnesRoiManager']))
check('analysis.barnes.analyzer',
      lambda: __import__('analysis.barnes.analyzer',
                         fromlist=['BarnesAnalyzer']))
check('analysis.barnes.worker',
      lambda: __import__('analysis.barnes.worker',
                         fromlist=['BarnesAnalysisThread']))
check('analysis.barnes.dialogs',
      lambda: __import__('analysis.barnes.dialogs',
                         fromlist=['BarnesRoiDialog']))

check('analysis.nor.roi_manager',
      lambda: __import__('analysis.nor.roi_manager',
                         fromlist=['NORZoneManager']))
check('analysis.nor.analyzer',
      lambda: __import__('analysis.nor.analyzer', fromlist=['NORAnalyzer']))
check('analysis.nor.worker',
      lambda: __import__('analysis.nor.worker', fromlist=['NORAnalysisThread']))
check('analysis.nor.events',
      lambda: __import__('analysis.nor.events',
                         fromlist=['exploration_intervals', 'EVENT_HEADER']))
check('analysis.nor.dialogs',
      lambda: __import__('analysis.nor.dialogs', fromlist=['NORZoneDialog']))

# -- registry + runner (imports all four paradigm workers) ---------------
check('analysis.registry', lambda: __import__('analysis.registry'))
check('analysis.runner', lambda: __import__('analysis.runner'))
check('analysis.model_cache', lambda: __import__('analysis.model_cache'))
check('analysis.live_thread',
      lambda: __import__('analysis.live_thread', fromlist=['LiveAnalysisThread']))
check('hardware.arduino_io',
      lambda: __import__('hardware.arduino_io', fromlist=['ArduinoIO']))
check('hardware',
      lambda: __import__('hardware'))
check('arduino_test_gui',
      lambda: __import__('arduino_test_gui', fromlist=['ArduinoTestWindow']))


def _registry_contents():
    from analysis.registry import PARADIGM_REGISTRY
    assert {p.id for p in PARADIGM_REGISTRY} == {'epm', 'oft', 'barnes', 'nor'}, \
        'registry must contain exactly EPM/OFT/Barnes/NOR'
    for p in PARADIGM_REGISTRY:
        for attr in ('build_worker', 'calibrate_roi', 'roi_payload_to_dict',
                     'roi_payload_from_dict', 'display_zones', 'positions_of',
                     'speeds_of', 'summary_row', 'trajectory_df',
                     'build_live_roi', 'make_analyzer', 'detect', 'ingest',
                     'draw_overlay', 'build_result'):
            assert callable(getattr(p, attr)), f'{p.id}.{attr} missing'
    strides = {p.id: p.default_detection_stride for p in PARADIGM_REGISTRY}
    assert strides == {'epm': 1, 'oft': 5, 'barnes': 1, 'nor': 1}, strides
    # D9 exploration hook must exist only on NOR.
    by_id = {p.id: p for p in PARADIGM_REGISTRY}
    assert callable(by_id['nor'].is_exploring), 'nor.is_exploring missing'
    for p in PARADIGM_REGISTRY:
        if p.id != 'nor':
            assert p.is_exploring is None, f'{p.id}.is_exploring should be None'
    # Exploration-event export must exist only on NOR, with a matching header.
    assert callable(by_id['nor'].events_of), 'nor.events_of missing'
    assert list(by_id['nor'].events_header or []), 'nor.events_header missing'
    for p in PARADIGM_REGISTRY:
        if p.id != 'nor':
            assert p.events_of is None, f'{p.id}.events_of should be None'
            assert p.events_header is None, f'{p.id}.events_header should be None'


check('registry contents', _registry_contents)

# -- UI (import only; no QApplication needed) -----------------------------
check('ui.record_tab', lambda: __import__('ui.record_tab', fromlist=['RecordTab']))
check('ui.library_tab',
      lambda: __import__('ui.library_tab', fromlist=['LibraryTab']))
check('ui.analyze_tab',
      lambda: __import__('ui.analyze_tab', fromlist=['AnalyzeTab']))
check('external.rodentflow',
      lambda: __import__('external.rodentflow', fromlist=['load', 'find_install']))
check('external.rodentflow_engine',
      lambda: __import__('external.rodentflow_engine',
                         fromlist=['RodentFlowEngine']))
check('external.rodentflow_forms',
      lambda: __import__('external.rodentflow_forms',
                         fromlist=['rows_for', 'common_rows', 'ParamValues']))
check('external.rodentflow_onnx',
      lambda: __import__('external.rodentflow_onnx',
                         fromlist=['OnnxPoseModel', 'FramePreparer']))
check('external.rodentflow_live',
      lambda: __import__('external.rodentflow_live',
                         fromlist=['RodentFlowLiveConfig']))
check('analysis.rodentflow_live_thread',
      lambda: __import__('analysis.rodentflow_live_thread',
                         fromlist=['RodentFlowLiveThread']))
check('ui.rodentflow_calibration_dialog',
      lambda: __import__('ui.rodentflow_calibration_dialog',
                         fromlist=['RodentFlowCalibrationDialog']))
check('ui.rodentflow_tab',
      lambda: __import__('ui.rodentflow_tab', fromlist=['RodentFlowTab']))
check('app_window', lambda: __import__('app_window', fromlist=['MainWindow']))

print()
print('All imports OK.')
