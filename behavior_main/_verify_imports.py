import sys
import traceback

sys.path.insert(0, '.')

try:
    from modules.epm.models import Zone, BehaviorMetrics
    print('models OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.epm.roi_manager import ROIManager
    print('roi OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.epm.analyzer import TrackingAnalyzer
    print('analyzer OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.epm.worker import AnalysisThread
    print('worker OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.epm.epm_widget import EPMWidget
    print('widget OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.tst.models import TSTMetrics
    print('tst models OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.tst.roi_manager import TSTRoiManager
    print('tst roi OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.tst.segmentation import build_tst_processors
    print('tst segmentation OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.tst.analyzer import TSTAnalyzer
    print('tst analyzer OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.tst.worker import TSTAnalysisThread
    print('tst worker OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.tst.tst_widget import TSTWidget
    print('tst widget OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.runs import split_runs
    print('runs OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.fst.models import FSTMetrics
    print('fst models OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.fst.roi_manager import FSTRoiManager
    print('fst roi OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.fst.analyzer import FSTAnalyzer
    from modules.fst.forced_swim import ForcedSwimTracker
    from modules.fst.vision import OpticalFlowAnalyzer, build_standard_processors
    print('fst analyzer OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.fst.edge_detect import detect_edge
    print('fst edge OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.fst.worker import FSTAnalysisThread
    print('fst worker OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.fst.fst_widget import FSTWidget
    print('fst widget OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from widgets.image_label import ScaledImageLabel, show_frame_on_label
    print('widgets image_label OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.rodentflow.paths import find_install, model_status
    print('rodentflow paths OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.rodentflow.results import load as load_rodentflow_results
    print('rodentflow results OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    from modules.rodentflow.rodentflow_widget import RodentFlowWidget
    print('rodentflow widget OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)
