# Light theme palette. To revert to the previous dark theme, restore the
# commented VALUES below (the dict keys are unchanged).
COLORS = {
    'bg_primary': '#ffffff',
    'bg_secondary': '#f1f5f9',
    'bg_tertiary': '#e2e8f0',
    'border': '#cbd5e1',
    'text_primary': '#1e293b',
    'text_secondary': '#64748b',
    'accent': '#0284c7',
    'success': '#059669',
    'warning': '#fbbf24',
    'danger': '#dc2626',
}
# Previous dark palette:
#   bg_primary #0f172a  bg_secondary #1e293b  bg_tertiary #334155  border #475569
#   text_primary #e2e8f0  text_secondary #94a3b8
#   accent #38bdf8  success #34d399  warning #fbbf24  danger #f87171

FONT_STACK = "'Segoe UI', 'Microsoft YaHei', sans-serif"

STYLESHEET = f"""
    QMainWindow {{ background-color: {COLORS['bg_primary']}; }}
    QWidget {{ background-color: {COLORS['bg_primary']}; color: {COLORS['text_primary']};
             font-family: {FONT_STACK}; }}
    QGroupBox {{ border: 2px solid {COLORS['bg_tertiary']}; border-radius: 8px; margin-top: 10px;
               padding-top: 15px; font-weight: bold; background-color: {COLORS['bg_secondary']}; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 5px;
                       color: {COLORS['accent']}; }}
    QPushButton {{ background-color: {COLORS['bg_tertiary']}; color: {COLORS['text_primary']};
                 border: 1px solid {COLORS['border']}; border-radius: 5px;
                 padding: 8px 15px; font-weight: bold; }}
    QPushButton:hover {{ background-color: {COLORS['border']}; border-color: #64748b; }}
    QPushButton:pressed {{ background-color: {COLORS['bg_secondary']}; }}
    QPushButton:disabled {{ background-color: {COLORS['bg_secondary']}; color: #64748b;
                          border-color: {COLORS['bg_tertiary']}; }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {COLORS['bg_secondary']}; color: {COLORS['text_primary']};
        border: 1px solid {COLORS['border']}; border-radius: 4px; padding: 5px; }}
    QProgressBar {{ border: 2px solid {COLORS['border']}; border-radius: 5px;
                  text-align: center; background-color: {COLORS['bg_secondary']}; }}
    QProgressBar::chunk {{ background-color: {COLORS['accent']}; border-radius: 3px; }}
    QTableWidget {{ background-color: {COLORS['bg_secondary']};
                  alternate-background-color: {COLORS['bg_primary']};
                  color: {COLORS['text_primary']}; gridline-color: {COLORS['bg_tertiary']};
                  border: 1px solid {COLORS['bg_tertiary']}; }}
    QTableWidget::item:selected {{ background-color: {COLORS['accent']}; color: white; }}
    QHeaderView::section {{ background-color: {COLORS['bg_tertiary']};
                          color: {COLORS['text_primary']}; padding: 8px;
                          font-weight: bold; border: 1px solid {COLORS['border']}; }}
    QTextEdit {{ background-color: {COLORS['bg_primary']}; color: {COLORS['text_primary']};
               border: 1px solid {COLORS['bg_tertiary']}; border-radius: 5px;
               font-family: 'Consolas', monospace; font-size: 11px; }}
    QLabel {{ color: {COLORS['text_primary']}; }}
    QRadioButton {{ color: {COLORS['text_primary']}; spacing: 8px; }}
    QCheckBox {{ color: {COLORS['text_primary']}; spacing: 8px; }}
    QDialog {{ background-color: {COLORS['bg_primary']}; }}
    QSplitter::handle {{ background-color: {COLORS['bg_tertiary']}; }}
    QMenuBar {{ background-color: {COLORS['bg_secondary']}; color: {COLORS['text_primary']};
              border-bottom: 1px solid {COLORS['bg_tertiary']}; }}
    QMenuBar::item:selected {{ background-color: {COLORS['accent']}; }}
    QMenu {{ background-color: {COLORS['bg_secondary']}; color: {COLORS['text_primary']};
           border: 1px solid {COLORS['bg_tertiary']}; }}
    QMenu::item:selected {{ background-color: {COLORS['accent']}; }}
    QStatusBar {{ background-color: {COLORS['bg_primary']}; color: {COLORS['text_secondary']};
                border-top: 1px solid {COLORS['bg_tertiary']}; }}
    QToolBar {{ background-color: {COLORS['bg_secondary']}; border: 1px solid {COLORS['bg_tertiary']};
              spacing: 5px; padding: 5px; }}
    QListWidget {{ background-color: {COLORS['bg_primary']}; color: {COLORS['text_primary']};
                 border: 1px solid {COLORS['bg_tertiary']}; border-radius: 4px; }}
    QListWidget::item {{ padding: 4px; border-bottom: 1px solid {COLORS['bg_secondary']}; }}
    QListWidget::item:selected {{ background-color: {COLORS['accent']}; color: white; }}
    QListWidget::item:hover {{ background-color: {COLORS['bg_tertiary']}; }}
    QTabWidget::pane {{ border: 1px solid {COLORS['bg_tertiary']};
                      background-color: {COLORS['bg_primary']}; }}
    QTabBar::tab {{ background-color: {COLORS['bg_secondary']}; color: {COLORS['text_secondary']};
                  padding: 8px 16px; border: 1px solid {COLORS['bg_tertiary']};
                  border-bottom: none; border-top-left-radius: 4px; border-top-right-radius: 4px; }}
    QTabBar::tab:selected {{ background-color: {COLORS['bg_primary']};
                           color: {COLORS['text_primary']}; }}
    QTabBar::tab:hover {{ background-color: {COLORS['bg_tertiary']}; }}
    QScrollArea {{ border: none; }}
"""
