from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QStackedWidget, QFileDialog, QStatusBar
)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont

from theme import COLORS


MODULE_REGISTRY = [
    {
        'id': 'epm',
        'name': 'Elevated Plus Maze',
        'abbr': 'EPM',
        'desc': 'Open/closed arm entries, time, distance, speed',
        'color': '#34d399',
    },
    {
        'id': 'oft',
        'name': 'Open Field Test',
        'abbr': 'OFT',
        'desc': 'Total distance, center time/distance ratio, speed distribution',
        'color': '#38bdf8',
    },
    {
        'id': 'barnes',
        'name': 'Barnes Maze',
        'abbr': 'BM',
        'desc': 'Circular arena trajectory, distance, speed',
        'color': '#fbbf24',
    },
    {
        'id': 'nor',
        'name': 'Novel Object Recognition',
        'abbr': 'NOR',
        'desc': 'YOLO inference tracking, object interaction metrics',
        'color': '#f87171',
    },
    {
        'id': 'tst',
        'name': 'Tail Suspension Test',
        'abbr': 'TST',
        'desc': 'Struggle/immobility detection via optical flow + YOLO segmentation',
        'color': '#a78bfa',
    },
    {
        'id': 'fst',
        'name': 'Forced Swim Test',
        'abbr': 'FST',
        'desc': 'Immobility/struggling via background subtraction + optical-flow motion scoring',
        'color': '#f472b6',
    },
    {
        'id': 'rodentflow',
        'name': 'RodentFlow (Windows)',
        'abbr': 'RF',
        'desc': 'Launch the installed RodentFlow app and import its 27-task analysis results',
        'color': '#22d3ee',
    },
]


class ModuleCard(QPushButton):
    """Clickable card representing a behavioral module."""

    def __init__(self, module_info, parent=None):
        super().__init__(parent)
        self.module_id = module_info['id']
        self.setFixedSize(280, 160)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(f"""
            ModuleCard {{
                background-color: {COLORS['bg_secondary']};
                border: 2px solid {COLORS['bg_tertiary']};
                border-radius: 12px;
                padding: 16px;
                text-align: left;
            }}
            ModuleCard:hover {{
                border-color: {module_info['color']};
                background-color: {COLORS['bg_tertiary']};
            }}
            ModuleCard:pressed {{
                background-color: {COLORS['bg_primary']};
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        abbr_label = QLabel(module_info['abbr'])
        abbr_label.setFont(QFont('Segoe UI', 22, QFont.Bold))
        abbr_label.setStyleSheet(f"color: {module_info['color']}; background: transparent; border: none;")
        layout.addWidget(abbr_label)

        name_label = QLabel(module_info['name'])
        name_label.setFont(QFont('Segoe UI', 12, QFont.Bold))
        name_label.setStyleSheet(f"color: {COLORS['text_primary']}; background: transparent; border: none;")
        layout.addWidget(name_label)

        desc_label = QLabel(module_info['desc'])
        desc_label.setFont(QFont('Segoe UI', 9))
        desc_label.setWordWrap(True)
        desc_label.setStyleSheet(f"color: {COLORS['text_secondary']}; background: transparent; border: none;")
        layout.addWidget(desc_label)

        layout.addStretch()


class LauncherWindow(QMainWindow):
    """Main window with card-based module selection."""

    module_selected = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Behavioral Analysis Platform v1.0")
        self.setGeometry(50, 50, 1400, 900)
        self.setMinimumSize(900, 600)

        self._module_widgets = {}
        self._setup_ui()
        self._setup_statusbar()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self._stack = QStackedWidget()
        main_layout.addWidget(self._stack)

        self._launcher_page = self._build_launcher_page()
        self._stack.addWidget(self._launcher_page)

    def _build_launcher_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(30)

        title = QLabel("Behavioral Analysis Platform")
        title.setFont(QFont('Segoe UI', 26, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(f"color: {COLORS['text_primary']};")
        layout.addWidget(title)

        subtitle = QLabel("Select a behavioral paradigm to begin analysis")
        subtitle.setFont(QFont('Segoe UI', 12))
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet(f"color: {COLORS['text_secondary']};")
        layout.addWidget(subtitle)

        layout.addSpacing(20)

        grid = QGridLayout()
        grid.setSpacing(24)
        grid.setAlignment(Qt.AlignCenter)

        for i, info in enumerate(MODULE_REGISTRY):
            card = ModuleCard(info)
            card.clicked.connect(lambda checked, mid=info['id']: self._on_card_clicked(mid))
            row, col = divmod(i, 2)
            grid.addWidget(card, row, col, Qt.AlignCenter)

        layout.addLayout(grid)
        layout.addStretch()
        return page

    def _setup_statusbar(self):
        self._statusbar = QStatusBar()
        self.setStatusBar(self._statusbar)
        self._statusbar.showMessage("Ready")

    def _on_card_clicked(self, module_id):
        if module_id in self._module_widgets:
            self._stack.setCurrentWidget(self._module_widgets[module_id])
            self.module_selected.emit(module_id)
            return
        loading = self._build_loading_widget(module_id)
        self._stack.addWidget(loading)
        self._stack.setCurrentWidget(loading)
        self._statusbar.showMessage("Loading module...")
        from PyQt5.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._finish_module_load(module_id, loading))

    def _finish_module_load(self, module_id, loading_widget):
        widget = self._create_module_widget(module_id)
        self._stack.removeWidget(loading_widget)
        loading_widget.deleteLater()
        if widget is None:
            self._statusbar.showMessage(f"Module '{module_id}' not available yet")
            self._stack.setCurrentWidget(self._launcher_page)
            return
        self._module_widgets[module_id] = widget
        self._stack.addWidget(widget)
        self._stack.setCurrentWidget(widget)
        self._statusbar.showMessage("Ready")
        self.module_selected.emit(module_id)

    def _build_loading_widget(self, module_id):
        info = next((m for m in MODULE_REGISTRY if m['id'] == module_id), None)
        name = info['name'] if info else module_id
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setAlignment(Qt.AlignCenter)
        label = QLabel(f"Loading {name}...")
        label.setFont(QFont('Segoe UI', 16))
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        layout.addWidget(label)
        return widget

    def _create_module_widget(self, module_id):
        """Import and instantiate module widget. Returns None if not yet implemented."""
        try:
            if module_id == 'epm':
                from modules.epm.epm_widget import EPMWidget
                return EPMWidget(self)
            elif module_id == 'oft':
                from modules.oft.oft_widget import OFTWidget
                return OFTWidget(self)
            elif module_id == 'barnes':
                from modules.barnes.barnes_widget import BarnesWidget
                return BarnesWidget(self)
            elif module_id == 'nor':
                from modules.nor.nor_widget import NORWidget
                return NORWidget(self)
            elif module_id == 'tst':
                from modules.tst.tst_widget import TSTWidget
                return TSTWidget(self)
            elif module_id == 'fst':
                from modules.fst.fst_widget import FSTWidget
                return FSTWidget(self)
            elif module_id == 'rodentflow':
                from modules.rodentflow.rodentflow_widget import RodentFlowWidget
                return RodentFlowWidget(self)
        except ImportError:
            return self._build_placeholder(module_id)
        return None

    def _build_placeholder(self, module_id):
        """Placeholder widget for modules not yet implemented."""
        info = next((m for m in MODULE_REGISTRY if m['id'] == module_id), None)
        name = info['name'] if info else module_id

        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(20, 20, 20, 20)

        top_bar = QHBoxLayout()
        back_btn = QPushButton("< Back")
        back_btn.setFixedWidth(80)
        back_btn.clicked.connect(self.go_home)
        top_bar.addWidget(back_btn)

        title = QLabel(f"{name} Module")
        title.setFont(QFont('Segoe UI', 18, QFont.Bold))
        top_bar.addWidget(title)
        top_bar.addStretch()
        layout.addLayout(top_bar)

        placeholder = QLabel("This module is under development.")
        placeholder.setAlignment(Qt.AlignCenter)
        placeholder.setFont(QFont('Segoe UI', 14))
        placeholder.setStyleSheet(f"color: {COLORS['text_secondary']};")
        layout.addWidget(placeholder)

        return widget

    def go_home(self):
        self._stack.setCurrentWidget(self._launcher_page)

    def set_status(self, msg):
        self._statusbar.showMessage(msg)
