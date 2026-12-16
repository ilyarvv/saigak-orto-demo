"""Offline UTF-8 CSV and Cyrillic A4 reports (Qt PDF backend)."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any

from .geometry import CALIPER_PAIRS, LATERAL_TITLES, PROTOCOL_TITLES, SECTION_TITLES

CSV_FIELDS = ("scan_id", "status", "reason", "CI_pct", "CVA_mm", "CVAI_pct", "length_mm",
              "width_mm", "diagonal_1_mm", "diagonal_2_mm", "section_perimeter_mm")
LABELS = {
    "CI_pct": "CI, %", "CVA_mm": "CVA, мм", "CVAI_pct": "CVAI, %",
    "length_mm": "Длина, мм", "width_mm": "Ширина, мм",
    "diagonal_1_mm": "Диагональ 1, мм", "diagonal_2_mm": "Диагональ 2, мм",
    "section_perimeter_mm": "Периметр выбранного сечения, мм",
}
SOURCE_LABELS = {"manual": "вручную", "suggested": "предложено моделью",
                 "estimated": "оценка по форме", "corrected": "исправлено вручную"}
POSTERIOR_SOURCE_LABELS = {"manual": "поставлено оператором",
                           "estimated": "оценено по геометрии"}
_QT_APPLICATION = None


@dataclass(kw_only=True)
class Report:
    scan_id: str
    status: str
    reason: str = ""
    warnings: tuple[str, ...] = ()
    points: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    mm_per_unit: float | None = None
    measurement: Any = None
    model_version: str = "—"
    physician_reviewed: bool = False
    synthetic: bool = False
    image: Any = None
    section_mode: str = "level3"
    occiput: Any = None
    above: Any = None
    posterior_sources: dict = field(default_factory=dict)
    protocol: str = "section"
    lateral_points: dict = field(default_factory=dict)
    lateral_sources: dict = field(default_factory=dict)
    caliper_model_version: str | None = None
    regional: Any = None
    regional_reason: str = ""
    surface_map_note: str = ""
    source_sha256: str | None = None


def _values(report: Report) -> dict:
    if report.status != "ok" or report.measurement is None:
        return {}
    if (report.protocol == "supraaural") != (getattr(report.measurement, "section_mode", None) == "supraaural"):
        return {}
    return report.measurement.values


def export_csv(path: str | Path, report: Report) -> None:
    """Write exactly one header and one scan row; refused scans have no measurements."""
    values = _values(report)
    reason = report.reason
    if report.protocol == "supraaural":
        method = PROTOCOL_TITLES["supraaural"]
        reason = f"{reason} · {method}" if reason else method
    elif report.section_mode != "level3":
        method = f"Сечение «{SECTION_TITLES[report.section_mode]}»"
        reason = f"{reason} · {method}" if reason else method
    status = "review_required" if report.status == "ok" and not values else report.status
    row = {"scan_id": report.scan_id, "status": status, "reason": reason}
    for key in CSV_FIELDS[3:]:
        value = "" if report.protocol == "supraaural" and key == "section_perimeter_mm" else values.get(key, "")
        row[key] = format(float(value), ".10g") if value != "" and value is not None else ""
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerow(row)


class _PdfLayout:
    def __init__(self, path: str | Path):
        from PySide6.QtCore import QMarginsF
        from PySide6.QtGui import QColor, QFont, QFontDatabase, QPageLayout, QPageSize, QPainter, QPdfWriter
        from PySide6.QtWidgets import QApplication
        global _QT_APPLICATION
        if QApplication.instance() is None:
            _QT_APPLICATION = QApplication([])
        # Qt's offscreen Windows backend has no system font discovery. Register
        # installed TrueType faces explicitly so headless exports embed Cyrillic.
        import os
        font_directory = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for candidate in (font_directory / "arial.ttf", font_directory / "arialbd.ttf",
                          Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
            if candidate.is_file():
                QFontDatabase.addApplicationFont(str(candidate))
        self.writer = QPdfWriter(str(path))
        self.writer.setResolution(72)
        self.writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        self.writer.setPageMargins(QMarginsF(15, 15, 15, 15), QPageLayout.Unit.Millimeter)
        self.writer.setTitle("Сайгак-Орто · Протокол измерения")
        self.writer.setCreator("Saigak-Orto · offline MVP")
        self.painter = QPainter(self.writer)
        if not self.painter.isActive():
            raise OSError(f"Не удалось создать PDF: {path}")
        self.width, self.height = self.writer.width(), self.writer.height()
        self.y, self.page = 0.0, 1
        self.ink = QColor("#193344")
        self.muted = QColor("#536977")
        self.font = QFont("Arial" if "Arial" in QFontDatabase.families() else "DejaVu Sans")
        self.footer()

    def set_font(self, size=10, bold=False):
        self.font.setPixelSize(size)
        self.font.setBold(bold)
        self.painter.setFont(self.font)

    def footer(self):
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor
        self.painter.fillRect(QRectF(0, 0, self.width, self.height), QColor("white"))
        self.set_font(8)
        self.painter.setPen(QColor("#7b8e97"))
        self.painter.drawText(QRectF(0, self.height - 12, self.width, 12), Qt.AlignmentFlag.AlignLeft,
                              "Сайгак-Орто · прототип · требуется проверка врача")
        self.painter.drawText(QRectF(0, self.height - 12, self.width, 12), Qt.AlignmentFlag.AlignRight,
                              str(self.page))

    def ensure(self, height):
        if self.y + height > self.height - 30:
            self.writer.newPage()
            self.y = 0
            self.page += 1
            self.footer()

    def text(self, text, *, size=10, bold=False, color=None, gap=5):
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QFontMetricsF
        self.set_font(size, bold)
        metrics = QFontMetricsF(self.font, self.writer)
        # Explicit word wrapping, including long identifiers and refusal messages.
        lines = []
        for paragraph in str(text).split("\n"):
            line = ""
            for word in paragraph.split(" "):
                if metrics.horizontalAdvance((line + " " + word).strip()) > self.width and line:
                    lines.append(line)
                    line = ""
                for char in word:
                    if metrics.horizontalAdvance(line + char) > self.width and line:
                        lines.append(line)
                        line = ""
                    line += char
                line += " "
            lines.append(line.rstrip())
        line_height = metrics.height() + 2
        for line in lines:
            self.ensure(line_height)
            self.painter.setPen(color or self.ink)
            self.painter.drawText(QRectF(0, self.y, self.width, line_height), Qt.AlignmentFlag.AlignLeft, line)
            self.y += line_height
        self.y += gap

    def section(self, title):
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor
        self.ensure(45)
        self.y += 8
        self.painter.fillRect(QRectF(0, self.y, self.width, 24), QColor("#e9f2f3"))
        self.y += 4
        self.text(title, size=12, bold=True, gap=7)

    def table_row(self, left, right, *, bold=False):
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor
        self.ensure(23)
        self.set_font(10, bold)
        self.painter.setPen(self.ink)
        self.painter.drawText(QRectF(6, self.y, self.width * .77, 18), Qt.AlignmentFlag.AlignLeft, left)
        self.painter.drawText(QRectF(self.width * .78, self.y, self.width * .21 - 6, 18),
                              Qt.AlignmentFlag.AlignRight, right)
        self.y += 22
        self.painter.setPen(QColor("#dce5e7"))
        self.painter.drawLine(0, int(self.y - 4), self.width, int(self.y - 4))

    def image(self, image, caption, limit=230.0):
        from PySide6.QtCore import QRectF
        if image is None or image.isNull():
            return
        height = min(limit, self.width * image.height() / max(1, image.width()))
        width = height * image.width() / max(1, image.height())
        self.ensure(height + 35)
        self.painter.drawImage(QRectF((self.width - width) / 2, self.y, width, height), image)
        self.y += height + 5
        self.text(caption, size=9, color=self.muted)

    def finish(self):
        self.painter.end()


def _section_image(measurement):
    """Project the actual world-space section and chord endpoints onto the measurement frame."""
    import numpy as np
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
    frame = getattr(measurement, "section_frame", None) or measurement.frame
    contour = np.asarray(measurement.contour, dtype=float)
    origin = np.asarray(frame.origin, dtype=float)
    left, anterior = np.asarray(frame.left), np.asarray(frame.anterior)

    def project(vertices):
        relative = np.asarray(vertices, dtype=float) - origin
        return np.column_stack((-(relative @ left), relative @ anterior))

    projected = project(contour)
    low, high = projected.min(axis=0), projected.max(axis=0)
    extent = np.maximum(high - low, 1e-9)
    scale = min(500 / extent[0], 350 / extent[1])
    center = (high + low) / 2

    def screen(xy):
        return QPointF(350 + (xy[0] - center[0]) * scale, 230 - (xy[1] - center[1]) * scale)

    image = QImage(700, 460, QImage.Format.Format_ARGB32)
    image.fill(QColor("#f5f9fa"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath(screen(projected[0]))
    for xy in projected[1:]:
        path.lineTo(screen(xy))
    path.closeSubpath()
    painter.setPen(QPen(QColor("#183c51"), 3))
    painter.setBrush(QColor("#e5eff1"))
    painter.drawPath(path)
    colors = {"length": "#2376b3", "width": "#1b9276", "diagonal_1": "#d28525", "diagonal_2": "#9d57a0"}
    names = {"length": "L", "width": "W", "diagonal_1": "D1", "diagonal_2": "D2"}
    font = QFont("Arial")
    font.setPixelSize(18)
    painter.setFont(font)
    for index, (name, color) in enumerate(colors.items()):
        endpoints = project(measurement.chords[name])
        painter.setPen(QPen(QColor(color), 3))
        painter.drawLine(screen(endpoints[0]), screen(endpoints[1]))
        painter.drawText(QRectF(18 + index * 170, 426, 165, 25), names[name])
    painter.setPen(QColor("#193344"))
    painter.drawText(QRectF(0, 8, 700, 24), Qt.AlignmentFlag.AlignCenter, "Вперёд (anterior) ↑")
    painter.drawText(QRectF(12, 205, 80, 55), "Влево\n(L)")
    painter.drawText(QRectF(610, 205, 80, 55), Qt.AlignmentFlag.AlignRight, "Вправо\n(R)")
    painter.end()
    return image


def _coordinate(value):
    return "(" + "; ".join(f"{0.0 if abs(float(v)) < 1e-6 else float(v):.6g}" for v in value) + ")"


def _supraaural_image(report: Report):
    """Plot the recorded landmarks and measured chords in the anatomical top view.

    This is a projection for identifying endpoints, not a source of distances.
    All four displayed spans come from the original 3D measurement.
    """
    import numpy as np
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

    names = tuple(LATERAL_TITLES)
    picks = {}
    for name in names:
        if name in report.lateral_points:
            point = np.asarray(report.lateral_points[name], dtype=float)
            if point.shape == (3,) and np.isfinite(point).all():
                picks[name] = point
    if len(picks) < 2:
        return None
    measured = _values(report)
    frame = getattr(report.measurement, "frame", None) if measured else None
    if frame is None:
        # A pending annotation has no confirmed anatomical frame. The raw STL
        # XY plane is shown explicitly rather than being labelled anatomical.
        projected = {name: point[:2] for name, point in picks.items()}
        axes = "Проекция XY исходного STL"
    else:
        origin = np.asarray(frame.origin, dtype=float)
        left, anterior = np.asarray(frame.left), np.asarray(frame.anterior)
        projected = {name: np.array([-(point - origin) @ left,
                                     (point - origin) @ anterior]) for name, point in picks.items()}
        axes = "Вид сверху: левая сторона пациента слева, лоб вверху"
    image = QImage(960, 560, QImage.Format.Format_ARGB32)
    image.fill(QColor("#f5f9fa"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    font = QFont("Arial")
    font.setPixelSize(17)
    painter.setFont(font)
    painter.setPen(QColor("#193344"))
    painter.drawText(QRectF(28, 18, 900, 28), axes)
    painter.setPen(QPen(QColor("#dbe7ea"), 2))
    painter.setBrush(QColor("white"))
    painter.drawRoundedRect(QRectF(22, 58, 615, 465), 12, 12)
    painter.drawRoundedRect(QRectF(653, 58, 284, 465), 12, 12)
    coordinates = np.stack(tuple(projected.values()))
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    center = (low + high) / 2
    extent = np.maximum(high - low, 1e-9)
    scale = min(495 / extent[0], 365 / extent[1])

    def screen(name):
        xy = projected[name]
        return QPointF(330 + (xy[0] - center[0]) * scale,
                       293 - (xy[1] - center[1]) * scale)

    colors = {"width": "#1b9276", "length": "#2376b3",
              "diagonal_1": "#d28525", "diagonal_2": "#9d57a0"}
    labels = {"width": "W", "length": "L", "diagonal_1": "D1", "diagonal_2": "D2"}
    if measured:
        for name, (start, end) in CALIPER_PAIRS.items():
            if start in picks and end in picks:
                painter.setPen(QPen(QColor(colors[name]), 4))
                painter.drawLine(screen(start), screen(end))
    for index, name in enumerate(names, 1):
        if name not in picks:
            continue
        point = screen(name)
        painter.setPen(QPen(QColor("white"), 2))
        painter.setBrush(QColor("#193344"))
        painter.drawEllipse(point, 14, 14)
        painter.setPen(QColor("white"))
        painter.drawText(QRectF(point.x() - 14, point.y() - 12, 28, 25),
                         Qt.AlignmentFlag.AlignCenter, str(index))
    painter.setPen(QColor("#193344"))
    painter.drawText(QRectF(676, 74, 240, 26), "Ориентиры")
    short = ("EuL", "EuR", "G", "Op", "FtL", "FtR", "LdL", "LdR")
    for index, (name, label) in enumerate(zip(names, short), 1):
        color = "#193344" if name in picks else "#9caab0"
        painter.setPen(QColor(color))
        painter.drawText(QRectF(678, 104 + (index - 1) * 33, 235, 27),
                         f"{index}  {label}  " + ("есть" if name in picks else "нет"))
    painter.setPen(QColor("#193344"))
    painter.drawText(QRectF(676, 386, 240, 24), "3D расстояния")
    for index, name in enumerate(("width", "length", "diagonal_1", "diagonal_2")):
        painter.setPen(QColor(colors[name]))
        value = measured.get(name + "_mm")
        number = f"{value:.2f} мм" if value is not None else "—"
        painter.drawText(QRectF(678, 413 + index * 28, 235, 25),
                         f"{labels[name]}  {number}")
    painter.end()
    return image


def _supraaural_pdf(document: _PdfLayout, report: Report) -> None:
    """Keep the experimental method distinct from standard section reporting."""
    title = PROTOCOL_TITLES["supraaural"]
    document.text("САЙГАК-ОРТО", size=23, bold=True)
    document.text(f"Протокол измерения · {title} (надушная)", size=15)
    document.text(f"Скан: {report.scan_id}", size=11, bold=True)
    document.text(f"Сформирован локально: {datetime.now():%d.%m.%Y %H:%M}", size=9,
                  color=document.muted)
    if report.synthetic:
        document.text("СИНТЕТИЧЕСКИЙ ПРИМЕР · НЕ ДАННЫЕ ПАЦИЕНТА", size=12, bold=True)
    document.section("Статус и контроль качества")
    values = _values(report)
    status = "review_required" if report.status == "ok" and not values else report.status
    document.text("Измерение выполнено" if values else f"ИЗМЕРЕНИЕ НЕ ВЫДАНО · {status}", bold=True)
    document.text("Клиническая степень деформации этим протоколом не определяется. Результат требует проверки врачом; точность без экспертных контрольных измерений не подтверждена.")
    document.text("Источник каждой антропометрической точки приведён ниже. Автоматически предложенные точки требуют проверки оператором.")
    document.text("Проверка врачом: " + ("отмечена оператором" if report.physician_reviewed else "НЕ ВЫПОЛНЕНА"), bold=True)
    if report.reason:
        document.text(f"Примечание: {report.reason}")
    for warning in report.warnings:
        document.text(f"Предупреждение: {warning}")
    if report.source_sha256:
        document.text(f"SHA-256 исходного STL: {report.source_sha256}", size=9)
    if values:
        document.section("Результаты антропометрии")
        for key in CSV_FIELDS[3:-1]:
            value = values.get(key)
            document.table_row(LABELS[key], f"{float(value):.2f}" if value is not None and math.isfinite(float(value)) else "—")
    else:
        document.text("Численные показатели не выдаются до завершения разметки и измерения.")
    document.section("Анатомические ориентиры")
    document.text("Координаты XYZ приведены в исходной системе STL. Единицы координат — исходные единицы файла.", size=9)
    scale = "не задан" if report.mm_per_unit is None else f"{report.mm_per_unit:g} мм / единицу STL"
    document.text(f"Масштаб: {scale}")
    if not report.lateral_points:
        document.text("Антропометрические точки не заданы.")
    for name, xyz in report.lateral_points.items():
        source = SOURCE_LABELS.get(report.lateral_sources.get(name, "manual"), "не указан")
        document.text(f"{name}: {_coordinate(xyz)} · {LATERAL_TITLES[name]} · источник: {source}", size=9)
    if report.caliper_model_version:
        document.text(f"Версия модели антропометрических точек: {report.caliper_model_version}", size=9)
    document.text("Источник точки не означает проверку врачом.", size=9)
    diagram = _supraaural_image(report)
    if diagram is not None:
        document.section("Схема ориентиров и измерений")
        document.image(diagram, "Номера соответствуют ориентирам справа. Линии показывают проекции фактических 3D отрезков; численные расстояния вычислены в 3D. При неподтверждённой разметке линии и результаты не выдаются.", 290)
    document.section("Методика 3D-антропометрии")
    document.text("Ширина W — прямое расстояние между EuL и EuR. Для постановки этих точек ищут максимальную ширину в области теменных выступов. Длина L — от межбровья (G) до задней точки головы (Op).")
    document.text("Диагональ D1: левая лобно-височная точка (FtL) — правая ламбдовидная точка (LdR). Диагональ D2: правая лобно-височная точка (FtR) — левая ламбдовидная точка (LdL).")
    if values:
        document.text("CI = 100 × W / L (%). CVA = |D1 − D2| (мм). CVAI = 100 × |D1 − D2| / min(D1, D2) (%).")
    document.text("Методические ориентиры: Wilbrand et al., J Craniofac Surg, 2016. DOI 10.1097/SCS.0000000000002167.", size=9)
    if report.image is not None:
        document.ensure(285)
        document.section("3D-вид и ориентиры")
        if isinstance(report.image, dict):
            for caption, img in report.image.items():
                note = f" {report.surface_map_note}" if report.surface_map_note else ""
                document.image(img, str(caption) + note)
        else:
            document.image(report.image,
                           report.surface_map_note or "3D-вид поверхности с анатомическими ориентирами и измерительными линиями")


def export_pdf(path: str | Path, report: Report) -> None:
    """Create a reproducible report; numerical results are omitted on any refusal."""
    document = _PdfLayout(path)
    try:
        if report.protocol == "supraaural":
            _supraaural_pdf(document, report)
            return
        document.text("САЙГАК-ОРТО", size=23, bold=True)
        section_title = SECTION_TITLES[report.section_mode]
        document.text(f"Протокол краниометрии · {section_title}", size=15)
        document.text(f"Скан: {report.scan_id}", size=11, bold=True)
        document.text(f"Сформирован локально: {datetime.now():%d.%m.%Y %H:%M}", size=9, color=document.muted)
        if report.synthetic:
            document.text("СИНТЕТИЧЕСКИЙ ПРИМЕР · НЕ ДАННЫЕ ПАЦИЕНТА", size=12, bold=True)
        document.section("Статус и контроль качества")
        values = _values(report)
        status = "review_required" if report.status == "ok" and not values else report.status
        document.text("Измерение выполнено" if values else f"ИЗМЕРЕНИЕ НЕ ВЫДАНО · {status}", bold=True)
        if report.reason:
            document.text(f"Причина: {report.reason}")
        document.text("Проверка врачом: " + ("отмечена оператором" if report.physician_reviewed else "НЕ ВЫПОЛНЕНА"), bold=True)
        document.text("Результат предназначен для проверки врачом. Прототип не ставит диагноз и не определяет лечение. Без экспертных контрольных измерений точность не подтверждена.")
        for warning in report.warnings:
            document.text(f"Предупреждение: {warning}")
        if values:
            document.section("Результаты выбранного сечения")
            for key in CSV_FIELDS[3:]:
                value = values.get(key)
                document.table_row(LABELS[key], f"{float(value):.2f}" if value is not None and math.isfinite(float(value)) else "—")
            document.text(f"Категория по CVAI: {report.measurement.category}", bold=True, gap=8)
            if report.regional is not None:
                document.section("Объёмная симметрия лба и затылка")
                document.text("ASR и PSR рассчитаны по объёмам квадрантов между уровнями 2–8. Значение 100% означает равные объёмы в паре. Это исследовательские показатели без клинической категории.")
                document.table_row("ASR, %", f"{report.regional.asr_pct:.2f}")
                document.table_row("PSR, %", f"{report.regional.psr_pct:.2f}")
                for name in ("Q1", "Q2", "Q3", "Q4"):
                    document.table_row(f"{name}, мл", f"{report.regional.volumes_ml[name]:.2f}")
                document.text("ASR = 100 × min(Q1, Q2) / max(Q1, Q2); PSR = 100 × min(Q3, Q4) / max(Q3, Q4). Метод: Children 2022, DOI 10.3390/children9060788.", size=9)
            elif report.regional_reason:
                document.section("Объёмная симметрия лба и затылка")
                document.text(f"Расчёт не выдан: {report.regional_reason}")
        else:
            document.text("Численные показатели и категория не выдаются при отказе измерения.")
        document.section("Анатомические ориентиры и масштаб")
        document.text("Координаты XYZ приведены в исходной системе STL, до преобразования ориентации. Единицы координат - исходные единицы файла.", size=9)
        scale = "не подтверждён" if report.mm_per_unit is None else f"{report.mm_per_unit:g} мм / единицу STL"
        document.text(f"Масштаб: {scale}")
        if not report.points:
            document.text("Ориентиры не заданы.")
        for name, xyz in report.points.items():
            source = SOURCE_LABELS.get(report.sources.get(name), str(report.sources.get(name, "не указан")))
            document.text(f"{name}: {_coordinate(xyz)} · источник: {source}", size=9)
        if report.occiput is not None:
            source = POSTERIOR_SOURCE_LABELS.get(report.posterior_sources.get("occiput", "manual"), "не указан")
            document.text(f"Затылочный бугор: {_coordinate(report.occiput)} · источник: {source}", size=9)
        if report.above is not None:
            source = POSTERIOR_SOURCE_LABELS.get(report.posterior_sources.get("above", "manual"), "не указан")
            document.text(f"Точка выше затылочного бугра: {_coordinate(report.above)} · источник: {source}", size=9)
        document.text(f"Выбранное сечение: {section_title}.")
        if values:
            measurement = report.measurement
            document.text(f"Начало базовой плоскости: {_coordinate(measurement.frame.origin)}", size=9)
            if report.section_mode == "level3":
                document.text(f"Центр сечения: {_coordinate(measurement.center)}; полная высота H над базовой плоскостью: {measurement.height:g} ед. STL; уровень сечения: 0.3 × H", size=9)
            else:
                document.text(f"Центр выбранного сечения: {_coordinate(measurement.center)}; полная высота H над базовой плоскостью: {measurement.height:g} ед. STL", size=9)
        figure_limit = 169.0 if report.image is not None and values else 230.0
        if report.image is not None:
            document.ensure(figure_limit + 46)
            document.section("3D-вид и ориентиры")
            if isinstance(report.image, dict):
                for caption, img in report.image.items():
                    document.image(img, str(caption), figure_limit)
            else:
                document.image(report.image, report.surface_map_note or "3D-вид с анатомическими ориентирами", figure_limit)
        if values:
            document.ensure(figure_limit + 76)
            document.section(f"{section_title} · контур и измерительные хорды")
            document.image(_section_image(report.measurement), "Проекция фактического контура сечения. L - длина; W - ширина; D1/D2 - диагонали ±30° от переднезадней оси. Рисунок масштабирован для страницы.", figure_limit)
        document.section("Методика и интерпретация")
        document.text("Saigak-Orto 1.0. Проектная методика: базовая плоскость проходит через sellion (Se) и левый/правый tragion (TrL/TrR). Начало координат - середина TrL/TrR; переднее направление задаёт Se. H - максимальная высота поверхности над базовой плоскостью. Level 3 - параллельное сечение на 30% H.")
        if report.section_mode == "level3":
            document.text("Выбрано стандартное сечение Level 3. Длина, ширина и диагонали проходят через проекцию начала координат, диагонали под ±30° к переднезадней оси. Положение ориентиров и плоскости требует проверки специалистом.")
        else:
            selected = "точку выше затылочного бугра" if report.section_mode == "above" else "точку затылочного бугра"
            document.text(f"Выбрано сечение «{section_title}». Передний конец сечения закреплён на уровне Level 3; плоскость проходит через выбранную сзади {selected} и остаётся параллельной поперечной оси. Длина, ширина, диагонали и периметр пересчитаны для выбранного сечения. Положение точек и плоскости требует проверки специалистом.")
        document.text("CI = 100 × W / L (%). CVA = |D1 - D2| (мм). CVAI = 100 × |D1 - D2| / max(D1, D2) (%). Периметр - сумма длин сегментов выбранного замкнутого сечения.")
        document.text("Пороговые интервалы CVAI (%): <3.5 - ниже порога; [3.5; 6.25) - лёгкая; [6.25; 8.75) - умеренная; [8.75; 11) - тяжёлая; ≥11 - очень тяжёлая. Нижняя граница включена, верхняя исключена. Категория описывает CVAI и не заменяет диагноз.")
        document.text(f"Версия модели ориентиров: {report.model_version}. Предложенные моделью точки требуют подтверждения оператором. Источник точки сохранён отдельно от отметки проверки врачом.")
        document.text("Основания для отказа: непригодная поверхность, несогласованные ориентиры, неподтверждённый масштаб, неоднозначный или незамкнутый контур, невозможность получить необходимые хорды. Конкретная причина приведена в статусе.", size=9)
    finally:
        document.finish()


def export_pair(pdf_path: str | Path, report: Report) -> None:
    """Render both files before publication, and roll back CSV if PDF replacement fails."""
    pdf_path = Path(pdf_path)
    csv_path = pdf_path.with_suffix(".csv")
    with TemporaryDirectory(prefix=".saigak-export-", dir=pdf_path.parent) as directory:
        stage = Path(directory)
        staged_pdf, staged_csv, previous_csv = (stage / name for name in ("report.pdf", "report.csv", "previous.csv"))
        export_pdf(staged_pdf, report)
        export_csv(staged_csv, report)
        if csv_path.exists():
            shutil.copyfile(csv_path, previous_csv)
        staged_csv.replace(csv_path)
        try:
            staged_pdf.replace(pdf_path)
        except OSError:
            if previous_csv.exists():
                previous_csv.replace(csv_path)
            else:
                csv_path.unlink()
            raise
