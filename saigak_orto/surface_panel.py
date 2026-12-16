"""Viewer controls for the optional surface comparison."""
from PySide6.QtCore import QObject, QRunnable, Qt, Signal, Slot
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QListView, QVBoxLayout, QWidget

from .geometry import Frame


class MapSignals(QObject):
    finished = Signal(int, object, str)


class MapJob(QRunnable):
    def __init__(self, serial, mesh, points, scale):
        super().__init__()
        self.serial, self.mesh, self.points, self.scale = serial, mesh, points, scale
        self.signals = MapSignals()

    def run(self):
        from .asymmetry import compute_asymmetry_map

        try:
            result = compute_asymmetry_map(self.mesh, self.points, self.scale)
        except (ValueError, MemoryError, RuntimeError, ArithmeticError) as error:
            self.signals.finished.emit(self.serial, None, str(error) or "Недостаточно памяти.")
        else:
            self.signals.finished.emit(self.serial, result, "")


class SurfacePanel(QWidget):
    def __init__(self, view, pool):
        super().__init__()
        self.view, self.pool = view, pool
        self.signature = self.request = self.result = None
        self.workers = {}
        self.mesh_identity = None
        self.wait_reason = ""
        self.basis = ""
        self.serial = 0
        self.failure = ""
        self.disposed = False
        self.toggle = QCheckBox("Карта асимметрии")
        self.toggle.setObjectName("overlayToggle")
        self.toggle.setToolTip("Включить предварительную геометрическую карту; для расчёта нужны ориентиры и масштаб STL.")
        self.regions = QComboBox()
        self.regions.setObjectName("regionChoice")
        region_options = QListView()
        region_options.setObjectName("regionOptions")
        self.regions.setView(region_options)
        self.regions.setAccessibleName("Область карты поверхности")
        for name, key in (("Весь свод", "all"), ("Лоб", "frontal"), ("Затылок", "occipital")):
            self.regions.addItem(name, key)
        self.caption = QLabel()
        self.caption.setObjectName("viewportHint")
        self.caption.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.toggle)
        row.addWidget(self.regions)
        row.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(row)
        layout.addWidget(self.caption)
        self.toggle.toggled.connect(self._toggle_changed)
        self.regions.currentIndexChanged.connect(self.change_region)
        self.show_map()

    def change_region(self):
        area = self.regions.currentData()
        if self.signature and self.toggle.isChecked() and area in ("frontal", "occipital"):
            self.view.set_view("front" if area == "frontal" else "back", render=False)
        self.show_map()

    def report_note(self):
        if self.result is None or not self.toggle.isChecked() or not self.signature:
            return ""
        return f"Карта асимметрии, {self.regions.currentText().lower()}. {self.caption.text()} Серый — нет парного измерения."

    def sync(self, mesh, points, scale, enabled, reason="", *, selectable=None, basis=""):
        selectable = bool(mesh is not None) if selectable is None else bool(selectable)
        mesh_identity = id(mesh) if mesh is not None else None
        if mesh_identity != self.mesh_identity or not selectable:
            self.toggle.blockSignals(True)
            self.toggle.setChecked(False)
            self.toggle.blockSignals(False)
        self.mesh_identity = mesh_identity
        self.wait_reason = reason
        basis_changed = basis != self.basis
        self.basis = basis
        if enabled:
            vectors = ((points.origin, points.left, points.anterior, points.superior)
                       if isinstance(points, Frame) else (points[k] for k in ("Se", "TrL", "TrR")))
            geometry = tuple(tuple(vector) for vector in vectors)
            signature = (id(mesh), scale, geometry)
        else:
            signature = None
        self.toggle.setEnabled(selectable)
        self.toggle.setToolTip("Предварительная геометрическая карта. " +
                               (basis if enabled else reason))
        if signature == self.signature:
            if not enabled or basis_changed:
                self.show_map()
            return
        self.signature = signature
        self.serial += 1
        self.failure = ""
        if self.result is not None:
            self.view.set_asymmetry_map(None)
        self.result = None
        self.request = None
        if enabled:
            snapshot = points if isinstance(points, Frame) else {k: tuple(v) for k, v in points.items()}
            self.request = (mesh, snapshot, scale)
        self.show_map()

    def _toggle_changed(self, checked):
        if checked and self.failure:
            self.failure = ""
        self.show_map()

    def show_map(self, *_):
        selected = bool(self.toggle.isChecked() and self.toggle.isEnabled() and not self.disposed)
        ready = bool(selected and self.signature)
        self.regions.setVisible(ready)
        self.caption.setVisible(selected or not self.toggle.isEnabled())
        if not selected:
            if self.result is not None:
                self.view.set_asymmetry_visible(False)
            if not self.toggle.isEnabled():
                self.caption.setText(self.wait_reason)
            return
        if not ready:
            self.caption.setText("Карта включена. Ожидание: " + self.wait_reason)
            return
        if self.result is not None:
            area = self.regions.currentData()
            self.view.set_asymmetry_map(self.result, region=area)
            fraction = self.result.coverage if area == "all" else self.result.region_coverage[area]
            self.caption.setText(f"Предварительная геометрическая карта ({self.basis}). "
                                 f"Сопоставлено {fraction:.0%} области. Плюс — поверхность этой стороны "
                                 "выступает дальше. Не клиническая оценка.")
        elif self.failure:
            self.caption.setText(f"Ошибка карты: {self.failure} Выключите и включите карту для повтора.")
        else:
            self.caption.setText("Сравниваем парные участки поверхности…")
            if self.serial not in self.workers:
                worker = MapJob(self.serial, *self.request)
                self.workers[self.serial] = worker
                worker.signals.finished.connect(self.done, Qt.ConnectionType.QueuedConnection)
                self.pool.start(worker)

    @Slot(int, object, str)
    def done(self, serial, result, error):
        self.workers.pop(serial, None)
        if self.disposed:
            return
        if serial == self.serial:
            self.result, self.failure = result, error
            self.show_map()

    def shutdown(self):
        self.disposed = True
        self.serial += 1
