"""Connect the local expert queue to the existing landmark editor."""
import hashlib
from pathlib import Path

from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox,
                               QHeaderView, QInputDialog, QMessageBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from .expert_queue import ExpertQueue
from .geometry import PROTOCOL_TITLES, SECTION_TITLES

STATES = {"pending": "Ожидает проверки", "in_review": "На проверке", "needs_changes": "На доработку",
          "approved": "Принято", "rejected": "Отклонено"}


class ReviewActions:
    def __init__(self, window):
        self.window = window
        self.queue = ExpertQueue()
        self.active = None

    def matches(self):
        w, row = self.window, self.active
        return bool(row and w.scan_path == Path(row["scan_path"]) and w.protocol == row["protocol"]
                    and (w.protocol != "section" or w.section_mode == row["section_mode"]))

    def save_draft(self, path):
        if self.matches():
            row = self.active
            self.active = self.queue.save_draft(row["case_id"], path, expected_revision=row["revision"])

    def submit(self):
        w = self.window
        reason, ok = QInputDialog.getText(w, "Направить эксперту", "Причина направления", text=w.reason)
        if not ok or not reason.strip():
            return
        try:
            if w.mesh is not None and not w.store_annotation():
                return
            current = self.active if self.matches() else None
            self.active = self.queue.submit_case(
                w.scan_path, scan_id=w.scan_id, protocol=w.protocol, section_mode=w.section_mode,
                reason=reason.strip(), status=w.status, annotation=w.local_annotation if w.mesh else None,
                synthetic=w.synthetic, expected_revision=current["revision"] if current else None)
            w.refresh()
            w.note("Случай сохранён в очереди эксперта.")
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(w, "Случай не сохранён", str(exc))

    def browse(self):
        w = self.window
        dialog = QDialog(w)
        dialog.setWindowTitle("Очередь эксперта")
        dialog.resize(820, 380)
        layout = QVBoxLayout(dialog)
        filters = QComboBox()
        filters.addItem("Все статусы", None)
        for key, title in STATES.items():
            filters.addItem(title, key)
        layout.addWidget(filters)
        table = QTableWidget(0, 4)
        table.setHorizontalHeaderLabels(("Скан", "Методика", "Состояние", "Причина"))
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Open).setText("Открыть случай")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Закрыть")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        table.cellDoubleClicked.connect(lambda *_: dialog.accept())
        layout.addWidget(buttons)
        rows = []

        def reload_rows():
            try:
                rows[:] = self.queue.list_cases(status=filters.currentData())
            except (OSError, ValueError) as exc:
                rows.clear()
                QMessageBox.warning(dialog, "Очередь недоступна", str(exc))
            table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                method = (SECTION_TITLES[row["section_mode"]] if row["protocol"] == "section"
                          else PROTOCOL_TITLES[row["protocol"]])
                for j, value in enumerate((row["scan_id"], method, STATES[row["status"]], row["reason"])):
                    table.setItem(i, j, QTableWidgetItem(value))
            buttons.button(QDialogButtonBox.StandardButton.Open).setEnabled(bool(rows))
            if rows:
                table.selectRow(0)

        filters.currentIndexChanged.connect(reload_rows)
        reload_rows()
        if dialog.exec() == QDialog.DialogCode.Accepted and table.currentRow() >= 0:
            try:
                self.open_case(rows[table.currentRow()])
            except (OSError, ValueError, RuntimeError) as exc:
                QMessageBox.warning(w, "Случай не открыт", str(exc))

    def open_case(self, row):
        w = self.window
        path = Path(row["scan_path"])
        if row.get("sha256"):
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError("Содержимое STL изменилось с момента направления.")
        if w._dirty and w.mesh is not None and not w.store_annotation():
            return
        row = self.queue.get_case(row["case_id"])
        editable = row["status"] in {"pending", "needs_changes"}
        opened = w.open_scan(path, annotation=self.queue.annotation_path(row["case_id"]),
                             synthetic=row["synthetic"], allow_saved=False, auto_suggest=False)
        if not opened and (w.scan_path != path or not w.load_error):
            return
        w.protocol_choice.setCurrentIndex(w.protocol_choice.findData(row["protocol"]))
        if row["protocol"] == "section":
            w.section_choice.setCurrentIndex(w.section_choice.findData(row["section_mode"]))
        if editable:
            row = self.queue.set_status(row["case_id"], "in_review", reason=row["reason"],
                                        expected_revision=row["revision"])
        self.active = row
        w.refresh()
        w.note(f"Случай открыт. {row['reason']}")

    def decide(self):
        w = self.window
        if not self.matches():
            return
        decisions = ["На доработку", "Отклонить"]
        if w.status == "ok":
            decisions.insert(0, "Принять разметку")
        action, ok = QInputDialog.getItem(w, "Заключение эксперта", "Решение", decisions, 0, False)
        if not ok:
            return
        reviewer, ok = QInputDialog.getText(w, "Заключение эксперта", "Рабочий код эксперта")
        if not ok or not reviewer.strip():
            return
        try:
            if w.mesh is not None and w._dirty and not w.store_annotation():
                return
            row = self.active
            if action == "Принять разметку":
                accepted = self.queue.confirm_case(
                    row["case_id"], reviewer_id=reviewer.strip(), expected_revision=row["revision"],
                    points=w.points if w.protocol == "section" else w.lateral_points,
                    mm_per_unit=w.mm_per_unit, section_mode=row["section_mode"],
                    posterior_points=w.active_posterior_points())
                self.active = None
                w.physician_reviewed = w._dirty = True
                w.last_pdf = None
                if not w.store_annotation():
                    w.note(f"Заключение записано в очереди, ревизия {accepted['revision']}.")
            else:
                reason, ok = QInputDialog.getText(w, "Заключение эксперта", "Основание решения")
                if not ok or not reason.strip():
                    return
                self.queue.set_status(row["case_id"], "rejected" if action == "Отклонить" else "needs_changes",
                                      reason=reason.strip(), reviewer_id=reviewer, expected_revision=row["revision"])
                self.active = None
                w.confirmed = w.physician_reviewed = False
                w.operator_rejection = reason.strip() if action == "Отклонить" else ""
                w._dirty = w.mesh is not None
                w.last_pdf = None
                if w.mesh is not None:
                    w.store_annotation()
            w.refresh()
            w.note("Решение эксперта записано в очередь.")
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(w, "Заключение не записано", str(exc))
