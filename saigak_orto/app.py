"""Operator workflow for local STL cranial measurements."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QInputDialog, QLabel, QListView, QMainWindow, QMenu, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from . import __version__
from .automation import load_model, suggest
from .atlas_model import installed_path
from .caliper_landmarks import CALIPER_MODEL_VERSION, predict_caliper_landmarks
from .demo import CASES, is_teaching_mesh, make_auto_case, make_case
from .geometry import (GeometryError, LANDMARKS, LATERAL_TITLES, PROTOCOL_TITLES,
                       SECTION_TITLES, anatomical_frame, caliper_width_preview, load_stl, measure, measure_supraaural)
from .occipital_profile import propose_posterior_points
from .reports import Report, export_pair
from .regional_volumes import measure_regions
from .review_ui import ReviewActions
from .surface_panel import SurfacePanel
from .vault_quality import crown_warning
from .storage import annotation_path, data_root, load_annotation, save_annotation
from .viewer import SurfaceView


LANDMARK_DETAILS = {
    "Se": "Впадина корня носа",
    "TrL": "Левый tragion",
    "TrR": "Правый tragion",
}
SOURCE_TITLES = {"manual": "Вручную", "suggested": "Предложено", "estimated": "Оценка по форме",
                 "corrected": "Исправлено"}
METRIC_LABELS = {
    "CI_pct": ("CI", "%"),
    "CVA_mm": ("CVA", "мм"),
    "CVAI_pct": ("CVAI", "%"),
    "length_mm": ("Длина L", "мм"),
    "width_mm": ("Ширина W", "мм"),
    "diagonal_1_mm": ("Диагональ D1", "мм"),
    "diagonal_2_mm": ("Диагональ D2", "мм"),
    "section_perimeter_mm": ("Периметр", "мм"),
}
DEFAULT_SECTION = "above"
DEFAULT_PROTOCOL = "section"
CAMERA_VIEWS = {
    "perspective": ("Общий вид", "Общий вид"),
    "front": ("Вид +Y", "Спереди"),
    "left": ("Вид −X", "Слева"),
    "right": ("Вид +X", "Справа"),
    "top": ("Вид +Z", "Сверху"),
}

STYLE = """
QMainWindow, QWidget#workspace { background: #edf2f4; color: #142a33; }
QLabel { color: #17313a; font-size: 13px; }
QLabel#brand { font-size: 26px; font-weight: 700; color: #102b33; }
QLabel#subtitle { color: #526a74; }
QLabel#paneTitle { font-size: 16px; font-weight: 700; color: #16333c; }
QLabel#caption { color: #536b73; font-size: 12px; }
QLabel#viewportHint { color: #ccdee4; padding: 6px 2px; }
QFrame#card { background: #ffffff; border: 1px solid #d4e0e3; border-radius: 10px; }
QFrame#viewerFrame { background: #142630; border: 1px solid #142630; border-radius: 10px; }
QWidget#controls, QScrollArea { border: none; background: #edf2f4; }
QPushButton { color: #17313a; background: #ffffff; border: 1px solid #bfd0d6;
              border-radius: 6px; padding: 6px 10px; font-weight: 600; min-height: 19px; }
QPushButton:hover { border-color: #007467; background: #eaf8f5; }
QPushButton:focus, QDoubleSpinBox:focus { border: 1px solid #007467; }
QPushButton:disabled { color: #687b84; background: #eef3f4; border-color: #dae4e7; }
QPushButton#primary { background: #006b5f; border-color: #006b5f; color: #ffffff; }
QPushButton#primary:hover { background: #00584f; }
QPushButton#primary:disabled { background: #dce7e8; border-color: #dce7e8; color: #657a82; }
QPushButton#viewerButton { background: #203946; border-color: #3f5d6d; color: #e2f0f2; }
QPushButton#viewerButton:hover { background: #304d5d; }
QPushButton#viewerButton:disabled { background: #203039; border-color: #314650; color: #a3b8c1; }
QPushButton#landmark { text-align: left; padding-left: 10px; }
QPushButton#landmark:checked { background: #e2f6ef; border-color: #007467; }
QLabel#status { background: #edf3f4; color: #203e49; border-radius: 6px; padding: 7px; }
QLabel#status[ready="true"] { background: #e0f5ee; color: #005348; }
QLabel#status[ready="false"] { background: #fff1da; color: #66400a; }
QLabel#metric { color: #006457; font-weight: 700; }
QDoubleSpinBox, QComboBox { color: #17313a; background: #ffffff; border: 1px solid #bfd0d6;
                 border-radius: 6px; min-height: 27px; padding-left: 6px; }
QComboBox#sectionChoice { min-width: 198px; min-height: 32px; font-size: 14px; font-weight: 600; }
QComboBox#regionChoice { min-width: 110px; min-height: 32px; font-size: 14px; font-weight: 600; }
QComboBox#sectionChoice:focus, QComboBox#protocolChoice:focus, QComboBox#regionChoice:focus { border-color: #007467; }
QComboBox#protocolChoice { min-width: 260px; min-height: 32px; font-size: 14px; font-weight: 600; }
QAbstractItemView#sectionOptions, QAbstractItemView#protocolOptions, QAbstractItemView#regionOptions {
    background-color: #ffffff; color: #142a33; border: 1px solid #617581;
    font-size: 14px; font-weight: 600; outline: none;
    selection-background-color: #00665c; selection-color: #ffffff;
}
QAbstractItemView#sectionOptions::item, QAbstractItemView#protocolOptions::item, QAbstractItemView#regionOptions::item {
    min-height: 32px; padding: 0 8px;
    background-color: #ffffff; color: #142a33; }
QAbstractItemView#sectionOptions::item:selected, QAbstractItemView#sectionOptions::item:hover,
QAbstractItemView#protocolOptions::item:selected, QAbstractItemView#protocolOptions::item:hover,
QAbstractItemView#regionOptions::item:selected, QAbstractItemView#regionOptions::item:hover {
    background-color: #00665c; color: #ffffff;
}
QCheckBox { color: #203e49; spacing: 6px; }
QCheckBox:disabled { color: #687b84; }
QCheckBox#overlayToggle { color: #d2e5ec; }
QStatusBar { color: #314c55; background: #edf2f4; }
"""


def label(text="", name=None, wrap=False):
    widget = QLabel(text)
    if name is not None:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


def button(text, name=None):
    widget = QPushButton(text)
    if name is not None:
        widget.setObjectName(name)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    return widget


def card(title):
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(7)
    layout.addWidget(label(title, "paneTitle"))
    return frame, layout


class SuggestionSignals(QObject):
    done = Signal(int, object, str)


class SuggestionJob(QRunnable):
    def __init__(self, revision, mesh, model, replace):
        super().__init__()
        self.revision, self.mesh, self.model = revision, mesh, model
        self.replace = replace
        self.signals = SuggestionSignals()

    def run(self):
        try:
            proposal = suggest(self.mesh, self.model)
        except MemoryError:
            self.signals.done.emit(self.revision, None, "Недостаточно памяти для авторазметки.")
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.signals.done.emit(self.revision, None, str(exc))
        else:
            self.signals.done.emit(self.revision, proposal, "")


class CaliperJob(QRunnable):
    def __init__(self, revision, mesh, orientation, reviewed_model=None):
        super().__init__()
        self.revision, self.mesh, self.orientation = revision, mesh, orientation
        self.reviewed_model = reviewed_model
        self.signals = SuggestionSignals()

    def run(self):
        try:
            if self.reviewed_model is None:
                points = predict_caliper_landmarks(self.mesh, orientation=self.orientation)
            else:
                from .reviewed_caliper import predict_reviewed_caliper
                points = predict_reviewed_caliper(self.mesh, self.reviewed_model, orientation=self.orientation)
        except MemoryError:
            self.signals.done.emit(self.revision, None, "Недостаточно памяти для поиска краниометрических ориентиров.")
        except (GeometryError, OSError, RuntimeError, TypeError, ValueError) as exc:
            message = str(exc).replace("циркуля", "линейной краниометрии")
            self.signals.done.emit(self.revision, None, message)
        else:
            self.signals.done.emit(self.revision, points, "")


class Workbench(QMainWindow):
    def __init__(self, model=None):
        super().__init__()
        self.setWindowTitle("Saigak-Orto · Краниометрия")
        self.resize(1280, 835)
        self.setMinimumSize(870, 600)
        self.model = model
        self.reviewed_caliper_model = None
        self.regional = self.regional_key = None
        self.regional_reason = ""
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.jobs = {}
        self.revision = 0
        self.mesh = None
        self.opened = False
        self.scan_id = ""
        self.scan_path = None
        self.local_annotation = None
        self.synthetic = False
        self.load_error = ""
        self.operator_rejection = ""
        self.proposal_reason = ""
        self.face_anchors = {}
        self.face_orientation = None
        self.points = {}
        self.sources = {}
        self.lateral_points = {}
        self.lateral_sources = {}
        self.caliper_model_version = None
        self.auto_suggest_enabled = True
        self._caliper_camera_pending = False
        self.posterior_points = {}
        self.posterior_sources = {}
        self.posterior_attempted = False
        self.section_cache = {}
        self.mm_per_unit = None
        self.confirmed = False
        self.physician_reviewed = False
        self.model_version = "Ручная разметка"
        self.last_pdf = None
        self.suggestion_active = False
        self.measurement = None
        self._caliper_frame_valid = False
        self.status = "review_required"
        self.reason = ""
        self._dirty = False
        self._recovery = None
        self.reviews = ReviewActions(self)
        self._build()
        self.refresh()

    def _build(self):
        controls = QWidget()
        controls.setObjectName("workspace")
        self.setCentralWidget(controls)
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(15, 11, 15, 13)
        layout.setSpacing(10)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label("Saigak-Orto", "brand"))
        self.case_label = label("Краниометрия по 3D-скану", "subtitle")
        titles.addWidget(self.case_label)
        header.addLayout(titles, 1)
        self.open_button = button("Открыть STL", "primary")
        self.open_button.clicked.connect(self.select_scan)
        header.addWidget(self.open_button)
        queue_button = button("Очередь эксперта")
        queue_button.clicked.connect(self.reviews.browse)
        header.addWidget(queue_button)
        self.restore_button = button("Вернуться к прежнему скану")
        self.restore_button.clicked.connect(self.restore_previous)
        self.restore_button.setVisible(False)
        header.addWidget(self.restore_button)
        demo_button = button("Демо ▾")
        demo_menu = QMenu(demo_button)
        auto_demo = demo_menu.addAction("Авторазметка · учебный STL")
        auto_demo.triggered.connect(lambda: self.open_demo("auto"))
        for case, (_scan_id, title) in CASES.items():
            action = QAction(title, demo_menu)
            action.triggered.connect(lambda checked=False, case=case: self.open_demo(case))
            demo_menu.addAction(action)
        demo_button.setMenu(demo_menu)
        header.addWidget(demo_button)
        layout.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(12)
        layout.addLayout(body, 1)
        left = QFrame()
        left.setObjectName("viewerFrame")
        viewer_layout = QVBoxLayout(left)
        viewer_layout.setContentsMargins(9, 7, 9, 5)
        viewer_layout.setSpacing(5)
        modes = QHBoxLayout()
        modes.setSpacing(6)
        self.camera_buttons = {}
        for mode, (native, _anatomical) in CAMERA_VIEWS.items():
            control = button(native, "viewerButton")
            control.clicked.connect(lambda checked=False, mode=mode: self.view.set_view(mode))
            self.camera_buttons[mode] = control
            modes.addWidget(control)
        modes.addStretch()
        viewer_layout.addLayout(modes)
        protocol_row = QHBoxLayout()
        protocol_row.addWidget(label("Методика", "viewportHint"))
        self.protocol_choice = QComboBox()
        self.protocol_choice.setObjectName("protocolChoice")
        protocol_options = QListView()
        protocol_options.setObjectName("protocolOptions")
        self.protocol_choice.setView(protocol_options)
        self.protocol_choice.setAccessibleName("Методика разметки")
        for key, title in PROTOCOL_TITLES.items():
            self.protocol_choice.addItem(title, key)
        self.protocol_choice.setCurrentIndex(self.protocol_choice.findData(DEFAULT_PROTOCOL))
        self.protocol_choice.currentIndexChanged.connect(self.change_protocol)
        protocol_row.addWidget(self.protocol_choice)
        protocol_row.addStretch()
        viewer_layout.addLayout(protocol_row)
        section_row = QHBoxLayout()
        self.section_row = QWidget()
        self.section_row.setLayout(section_row)
        section_row.addWidget(label("Сечение", "viewportHint"))
        self.section_choice = QComboBox()
        self.section_choice.setObjectName("sectionChoice")
        section_options = QListView()
        section_options.setObjectName("sectionOptions")
        self.section_choice.setView(section_options)
        self.section_choice.setAccessibleName("Измерительное сечение")
        self.section_choice.addItem("Level 3 · 30% высоты", "level3")
        for mode in ("above", "through"):
            self.section_choice.addItem(SECTION_TITLES[mode], mode)
        self.section_choice.setCurrentIndex(self.section_choice.findData(DEFAULT_SECTION))
        self.section_choice.currentIndexChanged.connect(self.change_section)
        section_row.addWidget(self.section_choice)
        section_row.addStretch()
        viewer_layout.addWidget(self.section_row)
        self.view = SurfaceView()
        self.view.setMinimumSize(390, 335)
        self.view.point_picked.connect(self.on_pick)
        self.view.pick_missed.connect(lambda: self.note("Кликните по поверхности модели."))
        self.surface_panel = SurfacePanel(self.view, self.pool)
        viewer_layout.addWidget(self.surface_panel)
        viewer_layout.addWidget(self.view, 1)
        footer = QHBoxLayout()
        self.viewport_hint = label("Откройте STL или выберите синтетический пример.", "viewportHint")
        footer.addWidget(self.viewport_hint, 1)
        self.planes_toggle = QCheckBox("Плоскости")
        self.lines_toggle = QCheckBox("Линии")
        self.face_toggle = QCheckBox("Опоры лица")
        self.face_toggle.setToolTip("Показать области глаз, носа и рта, по которым определено положение лица")
        self.face_toggle.setObjectName("overlayToggle")
        self.face_toggle.setEnabled(False)
        self.face_toggle.toggled.connect(self.refresh_overlays)
        footer.addWidget(self.face_toggle)
        for control in (self.planes_toggle, self.lines_toggle):
            control.setObjectName("overlayToggle")
            control.setChecked(True)
            control.toggled.connect(self.refresh_overlays)
            footer.addWidget(control)
        viewer_layout.addLayout(footer)
        body.addWidget(left, 1)

        right = QWidget()
        right.setFixedWidth(367)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(7)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar = QWidget()
        sidebar.setObjectName("controls")
        sidebar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 4, 0)
        side.setSpacing(8)
        scroll.setWidget(sidebar)
        right_layout.addWidget(scroll, 1)
        body.addWidget(right)

        scan_card, scan_layout = card("Качество и масштаб")
        self.quality_label = label("STL ещё не загружен", "caption", True)
        scan_layout.addWidget(self.quality_label)
        scale_row = QHBoxLayout()
        self.scale_input = QDoubleSpinBox()
        self.scale_input.setDecimals(6)
        self.scale_input.setRange(0.000001, 10000)
        self.scale_input.setSingleStep(0.1)
        self.scale_input.setValue(1)
        self.scale_input.setSuffix(" мм/ед.")
        self.scale_input.setAccessibleName("Миллиметров на единицу STL")
        self.scale_input.valueChanged.connect(self.invalidate_scale)
        self.scale_button = button("Применить")
        self.scale_button.clicked.connect(self.confirm_scale)
        scale_row.addWidget(self.scale_input, 1)
        scale_row.addWidget(self.scale_button)
        scan_layout.addLayout(scale_row)
        self.scale_state = label("", "caption", True)
        scan_layout.addWidget(self.scale_state)
        self.reject_button = button("Отклонить скан")
        self.reject_button.clicked.connect(self.toggle_rejection)
        scan_layout.addWidget(self.reject_button)
        side.addWidget(scan_card)

        landmarks, point_layout = card("Анатомические ориентиры")
        self.lateral_guide = label(
            "Проверьте EuL и EuR сбоку. Обе метки должны лежать на теменной поверхности в области "
            "максимальной ширины головы. Если метка попала на край ушной раковины, передвиньте её на темя. "
            "Стороны указаны для пациента.\n"
            "G — межбровье, Op — самая задняя точка головы. Ft — у наружного края брови, "
            "Ld — на затылке в проекции ламбдовидного шва.", "caption", True,
        )
        point_layout.addWidget(self.lateral_guide)
        self.point_buttons = {}
        self.point_states = {}
        point_grid = QGridLayout()
        point_grid.setColumnStretch(0, 1)
        point_grid.setHorizontalSpacing(8)
        for key in LANDMARKS:
            control = button(f"{key}   {LANDMARK_DETAILS[key]}", "landmark")
            control.setToolTip(
                "Наиболее глубокая точка мягкотканной впадины корня носа." if key == "Se"
                else f"Верхний край козелка {'левого' if key == 'TrL' else 'правого'} уха пациента."
            )
            self.point_buttons[key] = control
        self.posterior_buttons = {
            "occiput": button("Отметить бугор", "landmark"),
            "above": button("Отметить точку выше", "landmark"),
        }
        self.lateral_buttons = {key: button(title, "landmark") for key, title in LATERAL_TITLES.items()}
        for row, (key, control) in enumerate((self.point_buttons | self.posterior_buttons | self.lateral_buttons).items()):
            control.setCheckable(True)
            control.clicked.connect(lambda checked=False, key=key: self.arm_pick(key, checked))
            point_grid.addWidget(control, row, 0)
            self.point_states[key] = label("—", "caption")
            self.point_states[key].setMinimumWidth(70)
            point_grid.addWidget(self.point_states[key], row, 1)
        point_layout.addLayout(point_grid)
        self.suggestion_text = label("", "caption", True)
        point_layout.addWidget(self.suggestion_text)
        row = QHBoxLayout()
        self.suggest_button = button("Предложить точки")
        self.suggest_button.clicked.connect(self.repeat_suggestion)
        self.save_annotation_button = button("Сохранить разметку")
        self.save_annotation_button.clicked.connect(self.store_annotation)
        row.addWidget(self.suggest_button)
        row.addWidget(self.save_annotation_button)
        point_layout.addLayout(row)
        self.confirm_button = button("Подтвердить ориентиры и сечение")
        self.confirm_button.clicked.connect(self.confirm_points)
        point_layout.addWidget(self.confirm_button)
        side.addWidget(landmarks)

        results, result_layout = card("Измерения сечения")
        self.results_title = result_layout.itemAt(0).widget()
        self.status_label = label("", "status", True)
        result_layout.addWidget(self.status_label)
        metric_grid = QGridLayout()
        metric_grid.setHorizontalSpacing(7)
        metric_grid.setColumnStretch(0, 1)
        metric_grid.setColumnStretch(2, 1)
        self.metric_values = {}
        self.metric_labels = []
        for index, (key, (name, _unit)) in enumerate(METRIC_LABELS.items()):
            row, pair = divmod(index, 2)
            column = pair * 2
            metric_label = label(name)
            self.metric_labels.append(metric_label)
            metric_grid.addWidget(metric_label, row, column)
            self.metric_values[key] = label("—", "metric")
            self.metric_values[key].setMinimumWidth(65)
            metric_grid.addWidget(self.metric_values[key], row, column + 1, Qt.AlignmentFlag.AlignRight)
        result_layout.addLayout(metric_grid)
        self.method_text = label(
            "CI = 100 × W/L  ·  CVA = |D1 − D2|\n"
            "CVAI = 100 × CVA/max(D1, D2)\n"
            "Пороги CVAI, %  ·  3,5 / 6,25 / 8,75 / 11",
            "caption", True,
        )
        result_layout.addWidget(self.method_text)
        self.section_description = label("", "caption", True)
        result_layout.addWidget(self.section_description)
        self.regional_label = label("", "caption", True)
        self.regional_label.setToolTip("ASR и PSR сравнивают объёмы левых и правых квадрантов между уровнями 2 и 8.")
        result_layout.addWidget(self.regional_label)
        self.review_box = QCheckBox("Проверено врачом")
        self.review_box.toggled.connect(self.review_toggled)
        side.addWidget(results)
        side.addStretch()
        export_card = QFrame()
        export_card.setObjectName("card")
        export_layout = QVBoxLayout(export_card)
        export_layout.setContentsMargins(10, 8, 10, 8)
        export_layout.setSpacing(6)
        export_layout.addWidget(self.review_box)
        review_row = QHBoxLayout()
        self.submit_review = button("Направить эксперту")
        self.submit_review.clicked.connect(self.reviews.submit)
        self.decide_review = button("Записать заключение")
        self.decide_review.clicked.connect(self.reviews.decide)
        review_row.addWidget(self.submit_review)
        review_row.addWidget(self.decide_review)
        export_layout.addLayout(review_row)
        export_row = QHBoxLayout()
        self.export_button = button("Экспорт PDF и CSV", "primary")
        self.export_button.clicked.connect(self.choose_export)
        self.open_pdf_button = button("Открыть PDF")
        self.open_pdf_button.clicked.connect(self.open_pdf)
        export_row.addWidget(self.export_button)
        export_row.addWidget(self.open_pdf_button)
        export_layout.addLayout(export_row)
        right_layout.addWidget(export_card)
        self.statusBar().showMessage("Обработка выполняется на этом компьютере")
        self.escape = QShortcut(QKeySequence("Esc"), self)
        self.escape.activated.connect(lambda: self.arm_pick(None, False))
        self.open_shortcut = QShortcut(QKeySequence.StandardKey.Open, self)
        self.open_shortcut.activated.connect(self.select_scan)

    def note(self, message):
        self.statusBar().showMessage(message, 9000)

    def closeEvent(self, event):
        if self.mesh is not None and self._dirty and not self.store_annotation():
            event.ignore()
            return
        self.revision += 1
        self.suggestion_active = False
        self.surface_panel.shutdown()
        super().closeEvent(event)

    @property
    def section_mode(self):
        return self.section_choice.currentData()

    @property
    def protocol(self):
        return self.protocol_choice.currentData()

    def change_protocol(self):
        if not self._leave_review(self.protocol_choice, "protocol"):
            return
        self._dirty = True
        self.arm_pick(None, False)
        if self.suggestion_active:
            self.revision += 1
            self.suggestion_active = False
            self.suggestion_text.setText("Поиск ориентиров прерван при смене методики.")
        self.confirmed = self.physician_reviewed = False
        self.last_pdf = None
        self._caliper_camera_pending = (
            self.protocol == "supraaural" and set(self.lateral_points) == set(LATERAL_TITLES))
        self.refresh()
        if (self.protocol == "section" and self.mesh is not None and not self.operator_rejection
                and set(self.points) != set(LANDMARKS)):
            self.start_suggestion()
        elif self.protocol == "supraaural" and self.auto_suggest_enabled:
            self.start_caliper_suggestion()

    def change_section(self):
        if not self._leave_review(self.section_choice, "section_mode"):
            return
        self._dirty = True
        self.arm_pick(None, False)
        self.confirmed = self.physician_reviewed = False
        self.last_pdf = None
        self.refresh(show_section_profile=True)

    def _leave_review(self, choice, field):
        row = self.reviews.active
        if not row or row[field] == choice.currentData():
            return True
        target = choice.currentIndex()
        choice.blockSignals(True)
        try:
            choice.setCurrentIndex(choice.findData(row[field]))
            if self.mesh is not None and self._dirty and not self.store_annotation():
                return False
            self.reviews.active = None
            choice.setCurrentIndex(target)
        finally:
            choice.blockSignals(False)
        return True

    def select_scan(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Открыть скан", "", "Сетка STL (*.stl);;Все файлы (*)")
        if filename:
            self.open_scan(Path(filename))

    def open_demo(self, case):
        if case == "auto":
            path, _ = make_auto_case(data_root() / "demo")
            self.open_scan(path, synthetic=True, allow_saved=False)
            return
        path, points = make_case(data_root() / "demo", case)
        if not self.open_scan(path, synthetic=True, auto_suggest=False, allow_saved=False):
            return
        self.points = points
        self.sources = dict.fromkeys(points, "manual")
        self.confirmed = True
        self.mm_per_unit = 1.0
        self.suggestion_text.setText("Учебные ориентиры уже поставлены. Выберите точку для коррекции.")
        self._dirty = True
        self.refresh()
        self.view.set_view("perspective")

    def open_scan(self, path, *, synthetic=False, annotation=None, auto_suggest=True, allow_saved=True):
        path = Path(path)
        # Validate the incoming scan and its sidecar before touching the current workspace.
        incoming_mesh = None
        incoming_data = None
        incoming_error = ""
        try:
            incoming_mesh = load_stl(path)
            incoming_synthetic = synthetic or is_teaching_mesh(path)
            known_demo_ids = {"demo-auto-anatomical", *(scan_id for scan_id, _title in CASES.values())}
            incoming_id = (path.stem if incoming_synthetic and path.stem in known_demo_ids
                           else f"scan-{incoming_mesh.sha256[:12]}")
            saved = Path(annotation) if annotation is not None else annotation_path(incoming_id)
            if annotation is not None or (allow_saved and saved.is_file()):
                incoming_data = load_annotation(saved, expected_sha256=incoming_mesh.sha256)
        except (GeometryError, OSError, ValueError, MemoryError) as exc:
            incoming_error = str(exc) if isinstance(exc, (GeometryError, ValueError)) else (
                "Недостаточно памяти для открытия STL." if isinstance(exc, MemoryError)
                else "Не удалось прочитать STL или разметку.")
        if self.mesh is not None and self._dirty:
            if not self.store_annotation():
                self.note("Текущую разметку не удалось сохранить. Открытие отменено.")
                return False
            if not incoming_error and annotation is None and allow_saved and saved == self.local_annotation:
                try:
                    incoming_data = load_annotation(saved, expected_sha256=incoming_mesh.sha256)
                except (OSError, ValueError, MemoryError) as exc:
                    incoming_error = (str(exc) if isinstance(exc, ValueError) else
                                      "Недостаточно памяти для чтения разметки." if isinstance(exc, MemoryError)
                                      else "Не удалось прочитать разметку.")
        previous = self._workspace_snapshot() if self.mesh is not None else self._recovery
        previous_protocol = self.protocol if self.mesh is not None else DEFAULT_PROTOCOL
        self.reviews.active = None
        self.scan_path = path.resolve()
        self.revision += 1
        self.suggestion_active = False
        self.mesh = None
        self.local_annotation = None
        self.opened = True
        self.synthetic = synthetic or (not incoming_error and incoming_synthetic)
        self.proposal_reason = ""
        self.face_anchors = {}
        self.face_orientation = None
        self.face_toggle.setEnabled(False)
        self.load_error = ""
        self.operator_rejection = ""
        self.points, self.sources = {}, {}
        self.lateral_points = {}
        self.lateral_sources = {}
        self.caliper_model_version = None
        self.auto_suggest_enabled = auto_suggest
        self._caliper_camera_pending = False
        self.posterior_points = {}
        self.posterior_sources = {}
        self.posterior_attempted = False
        self.section_cache = {}
        self.section_choice.blockSignals(True)
        self.section_choice.setCurrentIndex(self.section_choice.findData(DEFAULT_SECTION))
        self.protocol_choice.blockSignals(True)
        self.protocol_choice.setCurrentIndex(self.protocol_choice.findData(
            DEFAULT_PROTOCOL if incoming_data is not None else previous_protocol))
        self.mm_per_unit = None
        self.confirmed = self.physician_reviewed = False
        self.model_version = "Ручная разметка"
        self.last_pdf = None
        self.suggestion_text.setText("")
        self.scale_input.blockSignals(True)
        self.scale_input.setValue(1.0)
        self.scale_input.blockSignals(False)
        discarded_stale_points = False
        if incoming_error:
            self.scan_id = f"scan-{uuid4().hex[:12]}"
            self.load_error = incoming_error
            self._recovery = previous
            self.restore_button.setVisible(previous is not None)
        else:
            self.mesh = incoming_mesh
            if any(
                folder.name.casefold() in {"сканы для обучения", "сканы для проверки"}
                for folder in path.resolve().parents
            ):
                self.mm_per_unit = 1.0
            self.scan_id = incoming_id
            self.local_annotation = annotation_path(incoming_id)
            if incoming_data is not None:
                data = incoming_data
                self.scan_id = data["scan_id"]
                self.points, self.sources = data["points"], data["sources"]
                self.lateral_points = data.get("lateral_points", {})
                self.lateral_sources = data.get("lateral_sources", dict.fromkeys(self.lateral_points, "manual"))
                self.caliper_model_version = data.get("caliper_model_version")
                self.posterior_points = {key: data[key] for key in ("occiput", "above") if data.get(key) is not None}
                self.posterior_sources = data["posterior_sources"]
                self.section_choice.setCurrentIndex(self.section_choice.findData(data.get("section_mode", "level3")))
                self.protocol_choice.setCurrentIndex(self.protocol_choice.findData(data.get("protocol", DEFAULT_PROTOCOL)))
                self.mm_per_unit = data["mm_per_unit"]
                self.confirmed, self.physician_reviewed = data["landmarks_confirmed"], data["physician_reviewed"]
                self.model_version = data["model_version"]
                self.operator_rejection = data["operator_rejection"]
                if (auto_suggest and not self.operator_rejection and self.model and "atlas_id" in self.model
                        and self.model_version != self.model["atlas_id"] and not self.confirmed
                        and not self.physician_reviewed):
                    for name in tuple(self.points):
                        if self.sources.get(name) in {"suggested", "estimated"}:
                            del self.points[name], self.sources[name]
                            discarded_stale_points = True
                            self._clear_posterior_estimates()
                self.synthetic = self.synthetic or data["synthetic"]
                if self.mm_per_unit is not None:
                    self.scale_input.blockSignals(True)
                    self.scale_input.setValue(self.mm_per_unit)
                    self.scale_input.blockSignals(False)
                self.suggestion_text.setText("Сохранённая разметка загружена.")
            self._recovery = None
            self.restore_button.setVisible(False)
        self.section_choice.blockSignals(False)
        self.protocol_choice.blockSignals(False)
        self._caliper_camera_pending = (
            self.protocol == "supraaural" and set(self.lateral_points) == set(LATERAL_TITLES))
        self.case_label.setText(self.scan_id + ("  ·  Синтетический пример" if self.synthetic else ""))
        try:
            self.view.set_mesh(self.mesh)
        except (MemoryError, RuntimeError) as exc:
            self.mesh = None
            self.load_error = "Недостаточно памяти для отображения STL." if isinstance(
                exc, MemoryError) else f"Не удалось отобразить STL: {exc}"
            self._recovery = previous
            self.restore_button.setVisible(previous is not None)
        self.arm_pick(None, False)
        self.refresh()
        self._dirty = discarded_stale_points
        if (self.mesh is not None and auto_suggest and self.protocol == "section"
                and not self.operator_rejection and set(self.points) != set(LANDMARKS)):
            self.start_suggestion()
        elif self.mesh is not None and auto_suggest and self.protocol == "supraaural":
            self.start_caliper_suggestion()
        return self.mesh is not None

    def _workspace_snapshot(self):
        names = ("mesh", "opened", "scan_id", "scan_path", "local_annotation", "synthetic", "load_error", "operator_rejection",
                 "proposal_reason", "face_anchors", "face_orientation", "points", "sources",
                 "lateral_points", "lateral_sources",
                 "caliper_model_version", "auto_suggest_enabled", "_caliper_camera_pending", "posterior_points",
                 "posterior_sources", "posterior_attempted", "section_cache", "mm_per_unit",
                 "confirmed", "physician_reviewed", "model_version", "last_pdf", "_dirty")
        return {**{name: getattr(self, name) for name in names},
                "section_mode": self.section_mode, "protocol": self.protocol,
                "expert_case": self.reviews.active, "suggestion_text": self.suggestion_text.text(),
                "scale_value": self.scale_input.value()}

    def restore_previous(self):
        if self._recovery is None:
            return
        snapshot = self._recovery
        try:
            self.view.set_mesh(snapshot["mesh"])
        except (MemoryError, RuntimeError):
            self.note("Не удалось восстановить поверхность. Освободите память и повторите возврат.")
            return
        self.revision += 1
        self.suggestion_active = False
        for name, value in snapshot.items():
            if name not in {"section_mode", "protocol", "expert_case", "suggestion_text", "scale_value"}:
                setattr(self, name, value)
        self.reviews.active = snapshot["expert_case"]
        self.section_choice.blockSignals(True)
        self.section_choice.setCurrentIndex(self.section_choice.findData(snapshot["section_mode"]))
        self.section_choice.blockSignals(False)
        self.protocol_choice.blockSignals(True)
        self.protocol_choice.setCurrentIndex(self.protocol_choice.findData(snapshot["protocol"]))
        self.protocol_choice.blockSignals(False)
        self.scale_input.blockSignals(True)
        self.scale_input.setValue(snapshot["scale_value"])
        self.scale_input.blockSignals(False)
        self.suggestion_text.setText(snapshot["suggestion_text"])
        if self.suggestion_text.text() == "Поиск ориентации и ориентиров…":
            self.suggestion_text.setText("Поиск прерван. Можно запустить его снова.")
        self.case_label.setText(self.scan_id + ("  ·  Синтетический пример" if self.synthetic else ""))
        self._recovery = None
        self.restore_button.setVisible(False)
        self.face_toggle.setEnabled(bool(self.face_anchors))
        self.arm_pick(None, False)
        self.refresh()
        if self.auto_suggest_enabled and self.mesh is not None:
            if self.protocol == "supraaural":
                self.start_caliper_suggestion()
            elif set(self.points) != set(LANDMARKS) and not self.operator_rejection:
                self.start_suggestion()

    def repeat_suggestion(self):
        if self.protocol == "supraaural":
            self.start_caliper_suggestion()
        else:
            self.start_suggestion(replace=True)

    def start_caliper_suggestion(self):
        if (self.mesh is None or self.protocol != "supraaural" or self.suggestion_active
                or self.operator_rejection or set(self.lateral_points) == set(LATERAL_TITLES)):
            return
        self.revision += 1
        self.suggestion_active = True
        self.suggestion_text.setText("Поиск восьми краниометрических ориентиров…")
        self.suggest_button.setEnabled(False)
        orientation = None
        if self.face_orientation is not None and self.face_anchors:
            orientation = dict(self.face_orientation)
            orientation["face_anchors"] = self.face_anchors.copy()
            if set(self.points) == set(LANDMARKS):
                orientation["section_points"] = self.points.copy()
        job = CaliperJob(self.revision, self.mesh, orientation, self.reviewed_caliper_model)
        self.jobs[self.revision] = job
        job.signals.done.connect(self.caliper_suggestion_done, Qt.ConnectionType.QueuedConnection)
        self.pool.start(job)

    @Slot(int, object, str)
    def caliper_suggestion_done(self, revision, proposal, error):
        job = self.jobs.pop(revision, None)
        if revision != self.revision or job is None or self.protocol != "supraaural" or self.mesh is None:
            return
        self.suggestion_active = False
        if proposal:
            additions = {key: point for key, point in proposal.items()
                         if key in LATERAL_TITLES and key not in self.lateral_points}
            if additions:
                self.lateral_points.update(additions)
                self.lateral_sources.update(dict.fromkeys(additions, "estimated"))
                self.caliper_model_version = (self.reviewed_caliper_model["model_id"] if self.reviewed_caliper_model
                                              is not None else CALIPER_MODEL_VERSION)
                self._caliper_camera_pending = set(self.lateral_points) == set(LATERAL_TITLES)
                self.confirmed = self.physician_reviewed = False
                self.last_pdf = None
                self._dirty = True
            self.suggestion_text.setText(
                f"Предложено {len(additions)} ориентиров. Проверьте стороны пациента и уточните точки на модели."
                if additions else "Сохранённые ориентиры сохранены без изменений."
            )
        else:
            self.suggestion_text.setText(f"Авторазметка не выполнена: {error} Разметьте точки вручную.")
        self.refresh()

    def start_suggestion(self, replace=False):
        if self.mesh is None or self.suggestion_active or self.protocol != "section":
            return
        if replace and self.points:
            decision = QMessageBox.question(
                self, "Предложить новую разметку", "Заменить текущие ориентиры, если найдены новые?",
            )
            if decision != QMessageBox.StandardButton.Yes:
                return
        self.revision += 1
        self.suggestion_active = True
        self.suggestion_text.setText("Поиск ориентации и ориентиров…")
        self.suggest_button.setEnabled(False)
        model = self.model
        if model and model.get("synthetic_only") and not self.synthetic:
            model = None
        job = SuggestionJob(self.revision, self.mesh, model, replace)
        self.jobs[self.revision] = job
        job.signals.done.connect(self.suggestion_done, Qt.ConnectionType.QueuedConnection)
        self.pool.start(job)

    @Slot(int, object, str)
    def suggestion_done(self, revision, proposal, error):
        job = self.jobs.pop(revision, None)
        if revision != self.revision or job is None:
            return
        self.suggestion_active = False
        if proposal is not None:
            self.face_anchors = proposal.face_anchors or {}
            self.face_orientation = (dict(proposal.orientation)
                                     if proposal.orientation and self.face_anchors else None)
            self.face_toggle.setEnabled(bool(self.face_anchors))
            if proposal.orientation and self.face_anchors:
                self.view.frame = proposal.orientation
                self.view.set_view("front" if self.section_mode == "level3" else "left", render=False)
        if proposal is not None and (not self.points or (self._dirty and not job.replace)):
            self.model_version = proposal.version
        if proposal is not None and proposal.points:
            additions = {name: point for name, point in proposal.points.items()
                         if job.replace or name not in self.points}
            if additions:
                self._clear_posterior_estimates()
            self.points.update(additions)
            if additions:
                self._dirty = True
            estimated = set(proposal.estimated)
            self.sources.update({name: "estimated" if name in estimated else "suggested"
                                 for name in additions})
            self.model_version = proposal.version
            self.confirmed = self.physician_reviewed = False
            self.last_pdf = None
            self.view.frame = proposal.orientation
            if not self.face_anchors:
                self.view.set_view("perspective" if self.section_mode == "level3" else "left", render=False)
        explanation = proposal.reason if proposal is not None else f"Нужна ручная разметка. {error}"
        self.proposal_reason = "" if proposal is not None and proposal.points else explanation
        self.suggestion_text.setText(explanation)
        self.refresh()

    def arm_pick(self, key, checked):
        allowed = (set(self.lateral_buttons) if self.protocol == "supraaural" else
                   set(self.point_buttons) | set(self.posterior_buttons))
        active = key if checked and self.mesh is not None and key in allowed else None
        if active and self.suggestion_active:
            self.revision += 1
            self.suggestion_active = False
            self.suggestion_text.setText("Ручная разметка начата.")
            self.suggest_button.setEnabled(True)
        self.view.active_point = active
        for name, control in (self.point_buttons | self.posterior_buttons | self.lateral_buttons).items():
            control.setChecked(name == active)
        if active in self.posterior_buttons:
            self.view.set_view("back")
        elif active in ("TrL", "TrR") and self.view.frame is not None:
            self.view.set_view("left" if active == "TrL" else "right", focus=self.points.get(active))
        elif active in self.lateral_buttons and self.view.frame is not None:
            if active.endswith("L"):
                self.view.set_view("left")
            elif active.endswith("R"):
                self.view.set_view("right")
            elif active == "Glabella":
                self.view.set_view("front")
            elif active == "Opisthocranion":
                self.view.set_view("back")
        target = {"TrL": "выемку у верхнего края левого козелка", "TrR": "выемку у верхнего края правого козелка",
                  "occiput": "затылочный бугор", "above": "уровень измерения выше бугра",
                  "AboveEarL": "самую выступающую влево точку теменной области пациента (EuL)",
                  "AboveEarR": "самую выступающую вправо точку теменной области пациента (EuR)"}.get(active, LATERAL_TITLES.get(active, active))
        text = f"Выберите на поверхности {target}. Esc — отмена." if active else (
            "ЛКМ · вращение    Средняя кнопка · сдвиг    Колесо · масштаб" if self.mesh is not None
            else "Откройте STL или выберите синтетический пример."
        )
        self.viewport_hint.setText(text)

    def on_pick(self, key, position):
        if key in self.lateral_buttons:
            if self.protocol != "supraaural":
                return
        elif self.protocol == "supraaural":
            return
        elif key not in self.point_buttons and key not in self.posterior_buttons:
            return
        if self.suggestion_active:
            self.revision += 1
            self.suggestion_active = False
        self._dirty = True
        if key in self.lateral_buttons:
            old_source = self.lateral_sources.get(key)
            self.lateral_points[key] = position
            self.lateral_sources[key] = "corrected" if old_source is not None else "manual"
            self.suggestion_text.setText("Краниометрический ориентир уточнён вручную.")
        elif key in self.posterior_buttons:
            self.posterior_points[key] = position
            self.posterior_sources[key] = "manual"
            if key == "occiput":
                self._clear_posterior_estimates()
        else:
            self._clear_posterior_estimates()
            old_source = self.sources.get(key)
            self.proposal_reason = ""
            self.points[key] = position
            self.sources[key] = "corrected" if old_source is not None else "manual"
        self.confirmed = self.physician_reviewed = False
        self.last_pdf = None
        self.arm_pick(None, False)
        self.refresh()

    def invalidate_scale(self):
        if self.mm_per_unit is not None:
            self._dirty = True
            self.mm_per_unit = None
            self.confirmed = False
            self.physician_reviewed = False
            self.last_pdf = None
            self.refresh()

    def confirm_scale(self):
        current = self.scale_input.value()
        if current != self.mm_per_unit:
            self._dirty = True
            self.mm_per_unit = current
            self.confirmed = False
            self.physician_reviewed = False
            self.last_pdf = None
        self.refresh()

    def confirm_points(self):
        if (self.measurement is not None and
                (self.protocol == "supraaural" or set(self.points) == set(LANDMARKS))):
            self._dirty = True
            self.confirmed = True
            self.refresh()

    def review_toggled(self, checked):
        self._dirty = True
        self.physician_reviewed = bool(checked and self.status == "ok")
        self.last_pdf = None
        self.open_pdf_button.setEnabled(False)

    def toggle_rejection(self):
        if self.operator_rejection:
            self.operator_rejection = ""
        else:
            reason, accepted = QInputDialog.getText(self, "Отклонить скан", "Причина отказа")
            if not accepted or not reason.strip():
                return
            self.operator_rejection = reason.strip()
        if self.suggestion_active:
            self.revision += 1
            self.suggestion_active = False
        self._dirty = True
        self.physician_reviewed = False
        self.last_pdf = None
        self.refresh()

    def _clear_posterior_estimates(self):
        for name, source in tuple(self.posterior_sources.items()):
            if source == "estimated":
                del self.posterior_points[name], self.posterior_sources[name]
        self.posterior_attempted = False

    def active_posterior_points(self):
        if self.protocol == "supraaural" or self.section_mode == "level3":
            return {}
        return {key: point for key, point in self.posterior_points.items()
                if key == "occiput" or self.section_mode == "above"}

    def refresh_overlays(self):
        if self.protocol == "supraaural":
            self.view.update_overlays(
                self.lateral_points, self.measurement, False, self.lines_toggle.isChecked(),
            )
            return
        self.view.update_overlays(
            self.points, self.measurement, self.planes_toggle.isChecked(), self.lines_toggle.isChecked(),
            self.face_anchors if self.face_toggle.isChecked() else None, posterior_points=self.active_posterior_points(),
        )

    def _calculate(self):
        self.measurement = None
        self._caliper_frame_valid = False
        if not self.opened:
            return "review_required", "Загрузите STL."
        if self.load_error or self.operator_rejection:
            return "rejected", self.load_error or self.operator_rejection
        if self.protocol == "supraaural":
            # Existing section landmarks may orient the camera, but they are not
            # inputs to this manual caliper protocol.
            if set(self.points) == set(LANDMARKS):
                try:
                    self.view.frame = anatomical_frame(self.points)
                except GeometryError:
                    self.view.frame = None
            if self.mm_per_unit is None:
                if set(self.lateral_points) == set(LATERAL_TITLES):
                    try:
                        self.view.frame = measure_supraaural(self.mesh, 1.0, self.lateral_points).frame
                        self._caliper_frame_valid = True
                    except GeometryError:
                        pass
                return "review_required", "Подтвердите масштаб STL."
            missing = [key for key in LATERAL_TITLES if key not in self.lateral_points]
            if missing:
                if self.suggestion_active:
                    return "review_required", "Идёт поиск восьми краниометрических ориентиров."
                return "review_required", f"Отметьте точки методики: {len(missing)} из {len(LATERAL_TITLES)} осталось."
            signature = (self.mm_per_unit, {name: tuple(point) for name, point in self.lateral_points.items()})
            try:
                entry = self.section_cache.get("supraaural")
                if entry is None or entry[0] != signature:
                    entry = signature, measure_supraaural(self.mesh, self.mm_per_unit, self.lateral_points)
                    self.section_cache["supraaural"] = entry
                self.measurement = entry[1]
                self.view.frame = self.measurement.frame
                self._caliper_frame_valid = True
            except MemoryError:
                return "rejected", "Недостаточно памяти для расчёта измерений."
            except GeometryError as exc:
                return ("rejected" if self.confirmed else "review_required"), str(exc)
            if not self.confirmed:
                return "review_required", "Проверьте восемь ориентиров и стороны пациента."
            return "ok", ""
        if set(self.points) == set(LANDMARKS):
            try:
                self.view.frame = anatomical_frame(self.points)
            except GeometryError as exc:
                self.view.frame = None
                return "review_required", str(exc)
        if self.mm_per_unit is None:
            return "review_required", "Подтвердите масштаб STL."
        if set(self.points) != set(LANDMARKS):
            if self.suggestion_active:
                return "review_required", "Идёт поиск Se, TrL и TrR. Измерения появятся после разметки."
            return "review_required", self.proposal_reason or "Поставьте Se, TrL и TrR."
        crown_key = tuple(tuple(self.points[k]) for k in LANDMARKS)
        entry = self.section_cache.get("crown_warning")
        if entry is None or entry[0] != crown_key:
            entry = crown_key, crown_warning(self.mesh, self.points)
            self.section_cache["crown_warning"] = entry
        crown = entry[1]
        if crown:
            return "review_required", crown
        mode = self.section_mode
        if mode != "level3":
            required = ("occiput", "above") if mode == "above" else ("occiput",)
            if not self.posterior_attempted and any(name not in self.posterior_points for name in required):
                self.posterior_attempted = True
                try:
                    proposed = propose_posterior_points(
                        self.mesh, self.view.frame, occiput=self.posterior_points.get("occiput"),
                    )
                except MemoryError:
                    return "rejected", "Недостаточно памяти для анализа затылка."
                for name, position in proposed.items():
                    if name not in self.posterior_points:
                        self._dirty = True
                        self.posterior_points[name] = position
                        self.posterior_sources[name] = "estimated"
            if "occiput" not in self.posterior_points:
                return "review_required", "Не удалось определить бугор по форме затылка. Отметьте бугор на модели."
            if mode == "above" and "above" not in self.posterior_points:
                return "review_required", "Не удалось определить верхнюю точку по форме затылка. Отметьте точку выше бугра."
        posterior = self.active_posterior_points()
        coordinates = {name: tuple(point) for name, point in (self.points | posterior).items()}
        signature = (self.mm_per_unit, coordinates)
        try:
            entry = self.section_cache.get(mode)
            if entry is None or entry[0] != signature:
                entry = signature, measure(self.mesh, self.points, self.mm_per_unit, section_mode=mode, **posterior)
                self.section_cache[mode] = entry
            self.measurement = entry[1]
        except MemoryError:
            return "rejected", "Недостаточно памяти для расчёта сечения."
        except GeometryError as exc:
            if self.section_mode != "level3" and not self.confirmed:
                return "review_required", str(exc)
            if not self.confirmed and {"suggested", "estimated"}.intersection(self.sources.values()):
                return "review_required", f"Проверьте предложенные точки. {exc}"
            return "rejected", str(exc)
        if not self.confirmed:
            return "review_required", "Проверьте ориентиры, стороны пациента и положение сечения."
        return "ok", ""

    def refresh(self, *, show_section_profile=False):
        self.status, self.reason = self._calculate()
        mode = self.section_mode
        lateral = self.protocol == "supraaural"
        regional_ready = self.status == "ok" and not lateral
        map_frame = None
        map_basis = "Se, TrL, TrR · система измерения по сечению"
        if self.mesh is not None and self.mm_per_unit is not None and not self.operator_rejection:
            if set(self.points) == set(LANDMARKS):
                try:
                    map_frame = anatomical_frame(self.points)
                except GeometryError:
                    pass
            if map_frame is None and lateral and self._caliper_frame_valid and self.measurement is not None:
                map_frame = self.measurement.frame
                map_basis = "8 краниометрических меток · система линейной методики"
        map_reason = ("Откройте пригодный STL." if self.mesh is None else
                      "Снимите отказ от скана." if self.operator_rejection else
                      "Примените масштаб STL." if self.mm_per_unit is None else
                      "Для карты нужны пригодные ориентиры текущей методики.")
        self.surface_panel.sync(self.mesh, map_frame, self.mm_per_unit, map_frame is not None,
                                map_reason, selectable=self.mesh is not None and not self.operator_rejection,
                                basis=map_basis)
        regional_key = ((id(self.mesh), self.mm_per_unit, tuple(tuple(self.points[k]) for k in LANDMARKS))
                        if regional_ready else None)
        if regional_key != self.regional_key:
            self.regional_key, self.regional, self.regional_reason = regional_key, None, ""
            if regional_ready:
                try:
                    self.regional = measure_regions(self.mesh, self.points, self.mm_per_unit)
                except (GeometryError, MemoryError) as exc:
                    self.regional_reason = str(exc) or "Недостаточно памяти для сравнения объёмов."
        self.regional_label.setVisible(regional_ready)
        self.regional_label.setText(
            f"Объёмная симметрия · уровни 2–8\nЛоб (ASR) {self.regional.asr_pct:.1f}%   "
            f"Затылок (PSR) {self.regional.psr_pct:.1f}%" if self.regional else self.regional_reason)
        self.submit_review.setEnabled(self.scan_path is not None)
        self.decide_review.setVisible(self.reviews.matches())
        if show_section_profile and not lateral and mode != "level3" and self.measurement is not None:
            direction = self.view.renderer.GetActiveCamera().GetDirectionOfProjection()
            if abs(self.measurement.frame.anterior @ direction) > 0.9:
                self.view.set_view("left", render=False)
        self.section_row.setVisible(not lateral)
        self.section_choice.setEnabled(self.mesh is not None)
        description = "Level 3 · параллельно Level 0 на высоте 0,3H"
        if lateral:
            description = (
                "Прямые расстояния между метками: W = EuL–EuR, L = G–Op, "
                "D1 = FtL–LdR, D2 = FtR–LdL. "
                "Пороговая шкала тяжести для этой методики не задана."
            )
        elif mode != "level3":
            description = f"{SECTION_TITLES[mode]}. Передняя точка остаётся на лбу на уровне Level 3."
            anchor = "above" if mode == "above" else "occiput"
            if self.posterior_sources.get(anchor) == "estimated":
                description += " Задняя точка предложена по форме затылка."
        self.section_description.setText(description)
        self.lateral_guide.setVisible(lateral)
        self.lateral_guide.setText(
            "Проверьте EuL и EuR в левом и правом видах. Если точка попала на край ушной раковины, "
            "перенесите её на теменную поверхность в области максимальной ширины. EuL–EuR задаёт ширину, G–Op — длину, "
            "FtL–LdR и FtR–LdL — диагонали."
        )
        self.results_title.setText(PROTOCOL_TITLES["supraaural"] if lateral else "Измерения сечения")
        self.method_text.setVisible(not lateral)
        for key, widget in zip(METRIC_LABELS, self.metric_labels):
            visible = not lateral or key != "section_perimeter_mm"
            widget.setVisible(visible)
            self.metric_values[key].setVisible(visible)
        self.planes_toggle.setVisible(not lateral)
        self.face_toggle.setVisible(not lateral)
        self.suggest_button.setVisible(True)
        self.suggest_button.setText("Найти недостающие точки" if lateral else "Предложить точки")
        self.suggestion_text.setVisible(True)
        for key, control in self.point_buttons.items():
            control.setVisible(not lateral)
            self.point_states[key].setVisible(not lateral)
        for key, control in self.posterior_buttons.items():
            visible = not lateral and (mode == "above" or (mode == "through" and key == "occiput"))
            control.setVisible(visible)
            self.point_states[key].setVisible(visible)
            control.setEnabled(self.mesh is not None and not self.suggestion_active
                               and set(self.points) == set(LANDMARKS) and self.view.frame is not None
                               and (key == "occiput" or "occiput" in self.posterior_points))
            action = {"estimated": "Уточнить", "manual": "Исправить"}.get(self.posterior_sources.get(key), "Отметить")
            control.setText(f"{action} бугор" if key == "occiput" else f"{action} точку выше")
        for key, control in self.lateral_buttons.items():
            control.setVisible(lateral)
            self.point_states[key].setVisible(lateral)
            control.setEnabled(lateral and self.mesh is not None)
            action = ("Уточнить" if self.lateral_sources.get(key) in {"suggested", "estimated"}
                      else "Исправить" if key in self.lateral_points else "Отметить")
            control.setText(f"{action}: {LATERAL_TITLES[key]}")
        if self.mesh is not None:
            warning = " · ".join(self.mesh.warnings)
            count = f"{len(self.mesh.faces):,}".replace(",", " ")
            self.quality_label.setText(f"{count} граней в основной поверхности" + (f"\n{warning}" if warning else ""))
        else:
            self.quality_label.setText("Сетка недоступна" if self.opened else "STL ещё не загружен")
        if self.mesh is None:
            self.scale_state.clear()
        elif self.mm_per_unit is None:
            self.scale_state.setText("Укажите масштаб по данным сканера и нажмите «Применить».")
        else:
            self.scale_state.setText(f"Принят масштаб {self.mm_per_unit:g} мм на единицу STL.")
        for mode, control in self.camera_buttons.items():
            native, anatomical = CAMERA_VIEWS[mode]
            control.setText(anatomical if self.view.frame is not None else native)
        for control in [*self.camera_buttons.values(), *self.point_buttons.values(), self.scale_input,
                        self.save_annotation_button, self.reject_button]:
            control.setEnabled(self.mesh is not None)
        self.scale_button.setEnabled(self.mesh is not None and self.mm_per_unit is None)
        self.reject_button.setText("Снять отказ" if self.operator_rejection else "Отклонить скан")
        self.suggest_button.setEnabled(
            self.mesh is not None and not self.suggestion_active and not self.operator_rejection
            and (not lateral or set(self.lateral_points) != set(LATERAL_TITLES)))
        self.confirm_button.setEnabled(self.measurement is not None and not self.confirmed)
        self.confirm_button.setText(
            ("Линейные измерения подтверждены" if self.confirmed else "Проверить точки и подтвердить измерения")
            if lateral else
            ("Ориентиры и сечение подтверждены" if self.confirmed else "Подтвердить ориентиры и сечение")
        )
        sources = self.sources | self.posterior_sources | self.lateral_sources
        points = self.points | self.posterior_points | self.lateral_points
        for key, state in self.point_states.items():
            state.setText(SOURCE_TITLES.get(sources.get(key), "—"))
            xyz = points.get(key)
            state.setToolTip("XYZ STL  " + "  ".join(f"{float(v):.5g}" for v in xyz) if xyz is not None else "")
        for key, control in self.metric_values.items():
            value = self.measurement.values.get(key) if self.measurement is not None else None
            unit = METRIC_LABELS[key][1]
            control.setText(f"{value:.2f} {unit}".replace(".", ",") if value is not None else "—")
        if (lateral and self.status != "rejected" and self.measurement is None
                and self.mm_per_unit is not None and self.mesh is not None
                and "AboveEarL" in self.lateral_points and "AboveEarR" in self.lateral_points):
            try:
                width = caliper_width_preview(self.mesh, self.lateral_points, self.mm_per_unit)
            except GeometryError:
                self.metric_values["width_mm"].setText("—")
            else:
                self.metric_values["width_mm"].setText(f"≈{width:.2f} мм".replace(".", ","))
        if self.status == "ok":
            message = self.measurement.category
        elif self.measurement is not None:
            message = f"Предварительные измерения. {self.reason}"
        elif self.status == "rejected":
            message = f"Отказ. {self.reason}"
        else:
            message = self.reason
        self.status_label.setText(message)
        self.status_label.setProperty("ready", "true" if self.status == "ok" else "false")
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        self.review_box.blockSignals(True)
        self.review_box.setEnabled(self.status == "ok")
        self.review_box.setChecked(self.physician_reviewed and self.status == "ok")
        self.review_box.blockSignals(False)
        self.export_button.setEnabled(self.opened)
        self.open_pdf_button.setEnabled(self.last_pdf is not None)
        self.refresh_overlays()
        if lateral and self._caliper_camera_pending and self._caliper_frame_valid:
            self._caliper_camera_pending = False
            self.view.set_view("perspective")

    def _write_annotation(self, path):
        save_annotation(
            path, scan_id=self.scan_id, sha256=self.mesh.sha256, points=self.points, sources=self.sources,
            mm_per_unit=self.mm_per_unit, physician_reviewed=self.physician_reviewed,
            landmarks_confirmed=self.confirmed, model_version=self.model_version, synthetic=self.synthetic,
            section_mode=self.section_mode, posterior_sources=self.posterior_sources,
            protocol=self.protocol, lateral_points=self.lateral_points,
            lateral_sources=self.lateral_sources, caliper_model_version=self.caliper_model_version,
            operator_rejection=self.operator_rejection, **self.posterior_points,
        )

    def store_annotation(self):
        if self.mesh is None:
            return False
        path = self.local_annotation
        try:
            if self._dirty and self.reviews.matches():
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as directory:
                    staged = Path(directory) / "annotation.json"
                    self._write_annotation(staged)
                    self.reviews.save_draft(staged)
                    staged.replace(path)
            else:
                self._write_annotation(path)
        except (OSError, ValueError, MemoryError) as exc:
            QMessageBox.warning(self, "Разметка не сохранена", str(exc))
            return False
        else:
            self._dirty = False
            self.note(f"Разметка сохранена для {self.scan_id}.")
            return True

    def _capture_report_image(self):
        if self.mesh is None:
            return None
        if self.protocol != "supraaural":
            try:
                return self.view.capture()
            except Exception:
                return None
        try:
            current = self.view.capture()
        except Exception:
            current = None
        if not self.view.ready:
            return ({"Текущий 3D-вид поверхности и отмеченных ориентиров.": current}
                    if current is not None else None)
        try:
            camera = self.view.renderer.GetActiveCamera()
            saved = camera.NewInstance()
            saved.DeepCopy(camera)
        except Exception:
            return ({"Текущий 3D-вид поверхности и отмеченных ориентиров.": current}
                    if current is not None else None)
        try:
            self.view.set_view("top")
            top = self.view.capture()
        except Exception:
            top = None
        finally:
            camera.DeepCopy(saved)
            try:
                self.view.render()
            except Exception:
                pass
        images = {}
        if top is not None:
            caption = "Вид сверху поверхности STL с отмеченными ориентирами"
            if self.lines_toggle.isChecked():
                caption += " и измерительными линиями"
            images[caption + "."] = top
        if current is not None:
            images["Текущий 3D-вид той же поверхности и разметки."] = current
        return images or None

    def report(self, include_image=True):
        posterior = self.active_posterior_points()
        return Report(
            scan_id=self.scan_id, status=self.status, reason=self.reason,
            warnings=self.mesh.warnings if self.mesh is not None else (),
            points=self.points, sources=self.sources, mm_per_unit=self.mm_per_unit,
            measurement=self.measurement if self.status == "ok" else None,
            model_version=self.model_version, physician_reviewed=self.physician_reviewed and self.status == "ok",
            synthetic=self.synthetic, image=self._capture_report_image() if include_image else None,
            section_mode=self.section_mode, posterior_sources={key: self.posterior_sources[key] for key in posterior},
            protocol=self.protocol, lateral_points=self.lateral_points,
            lateral_sources=self.lateral_sources, caliper_model_version=self.caliper_model_version,
            regional=self.regional, regional_reason=self.regional_reason,
            surface_map_note=self.surface_panel.report_note() if include_image else "",
            source_sha256=self.mesh.sha256 if self.mesh is not None else None,
            **posterior,
        )

    def export(self, pdf):
        pdf = pdf.with_suffix(".pdf")
        if not self.synthetic and pdf.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
            raise ValueError("Сохраните отчёт по реальному скану вне папки исходного кода.")
        report = self.report()
        export_pair(pdf, report)
        self.last_pdf = pdf
        self.open_pdf_button.setEnabled(True)
        self.note(f"Отчёт и CSV сохранены для {self.scan_id}.")
        return pdf

    def choose_export(self):
        directory = data_root() / "reports"
        directory.mkdir(parents=True, exist_ok=True)
        filename, _ = QFileDialog.getSaveFileName(
            self, "Сохранить PDF и CSV", str(directory / f"{self.scan_id}.pdf"), "PDF (*.pdf)",
        )
        if not filename:
            return
        pdf = Path(filename).with_suffix(".pdf")
        if pdf.with_suffix(".csv").exists():
            decision = QMessageBox.question(self, "Заменить таблицу", "Одноимённый CSV уже есть. Заменить его?")
            if decision != QMessageBox.StandardButton.Yes:
                return
        try:
            self.export(pdf)
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, "Экспорт не завершён", str(exc))

    def open_pdf(self):
        if self.last_pdf and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_pdf.resolve()))):
            self.note("Не удалось открыть PDF. Проверьте приложение для PDF в Windows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--scan", type=Path)
    selection.add_argument("--demo", choices=("auto", *CASES))
    parser.add_argument("--annotation", type=Path)
    parser.add_argument("--model", type=Path, help="Local .npz atlas or trusted Extra Trees artifact")
    parser.add_argument("--caliper-model", type=Path, help="Local reviewed eight-landmark JSON model")
    args = parser.parse_args()
    if args.annotation is not None and args.scan is None:
        parser.error("--annotation requires --scan")
    app = QApplication([])
    app.setApplicationName("Saigak-Orto")
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Workbench()
    if args.caliper_model is not None:
        from .reviewed_caliper import load_reviewed_caliper_model
        try:
            window.reviewed_caliper_model = load_reviewed_caliper_model(args.caliper_model)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    window.show()

    def start():
        window.view.start()
        model_path = args.model if args.model is not None else installed_path()
        if model_path is not None:
            try:
                window.model = load_model(model_path)
            except (OSError, ValueError, RuntimeError, ImportError, EOFError) as exc:
                QMessageBox.warning(window, "Модель не загружена", f"{exc}\nДоступен базовый алгоритм.")
        if args.demo is not None:
            window.open_demo(args.demo)
        elif args.scan is not None:
            window.open_scan(args.scan, annotation=args.annotation)

    QTimer.singleShot(0, start)
    return app.exec()

