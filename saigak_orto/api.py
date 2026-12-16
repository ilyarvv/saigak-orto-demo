"""Versioned, offline Python API for one STL scan.

No automatic landmark proposal is promoted to a confirmed measurement.  The
validated annotation sidecar is the only source of operator confirmation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path

from .geometry import GeometryError, LANDMARKS, LATERAL_TITLES, anatomical_frame, load_stl, measure, measure_supraaural
from .reports import Report, export_pair
from .storage import load_annotation, save_annotation

API_VERSION = "1.0"


@dataclass(frozen=True)
class AnalysisResult:
    api_version: str
    source: Path
    sha256: str | None
    report: Report
    draft_path: Path | None = None
    suggestion_reason: str = ""

    @property
    def status(self) -> str:
        return self.report.status

    @property
    def reason(self) -> str:
        return self.report.reason

    @property
    def values(self) -> dict[str, float]:
        return dict(self.report.measurement.values) if self.status == "ok" else {}

    @property
    def regional_values(self) -> dict:
        region = self.report.regional
        if self.status != "ok" or region is None:
            return {}
        return {"ASR_pct": region.asr_pct, "PSR_pct": region.psr_pct,
                "volumes_ml": dict(region.volumes_ml), "method": "levels-2-8"}


def _failed(path: Path, reason: str, *, sha256: str | None = None, warnings=()) -> AnalysisResult:
    # Invalid input has no mesh hash.  Use the path name for a stable technical ID.
    digest = hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:12]
    scan_id = f"scan-{sha256[:12]}" if sha256 else f"invalid-{digest}"
    return AnalysisResult(API_VERSION, path, sha256,
                          Report(scan_id=scan_id, status="rejected", reason=reason,
                                 warnings=tuple(warnings)))


def analyze_scan(stl: str | Path, *, annotation: str | Path | None = None,
                 suggest: bool = False, mm_per_unit: float | None = None,
                 protocol: str = "section", section_mode: str = "above",
                 draft_path: str | Path | None = None,
                 model_path: str | Path | None = None) -> AnalysisResult:
    """Validate and measure one STL using an optional confirmed sidecar.

    An absent/unconfirmed annotation yields ``review_required`` with no public
    numeric results. Invalid STL, annotation, or confirmed geometry yields
    ``rejected``. Input coordinates and scale retain the GUI's semantics.
    """
    path = Path(stl)
    if suggest:
        if annotation is not None or draft_path is None:
            raise ValueError("Для предложений задайте draft_path без готовой разметки")
        if (isinstance(mm_per_unit, bool) or not isinstance(mm_per_unit, (int, float))
                or not math.isfinite(mm_per_unit) or mm_per_unit <= 0):
            raise ValueError("Для предложений нужен положительный масштаб mm_per_unit")
        if protocol not in ("section", "supraaural") or section_mode not in ("level3", "above", "through"):
            raise ValueError("Неизвестный протокол или режим сечения")
    try:
        mesh = load_stl(path)
    except (GeometryError, OSError, MemoryError) as exc:
        return _failed(path, "Не удалось прочитать STL." if isinstance(exc, OSError) else
                       "Недостаточно памяти для открытия STL." if isinstance(exc, MemoryError)
                       else str(exc))
    if suggest:
        suggested, suggestion_reason = _suggest_draft(mesh, path, float(mm_per_unit),
                                                        protocol, section_mode, model_path)
        draft = Path(draft_path)
        if draft.exists():
            raise FileExistsError(f"Черновик уже существует: {draft}")
        save_annotation(draft, **suggested)
        result = analyze_scan(path, annotation=draft)
        if result.status == "review_required" and suggestion_reason and not suggested["points"] and not suggested["lateral_points"]:
            result.report.reason = suggestion_reason
        return replace(result, draft_path=draft, suggestion_reason=suggestion_reason)
    data = None
    if annotation is not None:
        try:
            data = load_annotation(annotation, expected_sha256=mesh.sha256)
        except (OSError, ValueError, MemoryError) as exc:
            return _failed(path, "Не удалось прочитать разметку." if isinstance(exc, OSError) else
                           "Недостаточно памяти для чтения разметки." if isinstance(exc, MemoryError)
                           else str(exc),
                           sha256=mesh.sha256, warnings=mesh.warnings)
    if data is None:
        data = dict(scan_id=f"scan-{mesh.sha256[:12]}", points={}, sources={},
                    mm_per_unit=None, landmarks_confirmed=False, physician_reviewed=False,
                    model_version="Ручная разметка", synthetic=False, section_mode="above",
                    occiput=None, above=None, posterior_sources={}, operator_rejection="",
                    protocol="section", lateral_points={}, lateral_sources={},
                    caliper_model_version=None)
    protocol = data["protocol"]
    mode = data["section_mode"]
    points = data["points"]
    lateral = data["lateral_points"]
    scale = data["mm_per_unit"]
    confirmed = data["landmarks_confirmed"]
    posterior = {key: data[key] for key in ("occiput", "above") if data[key] is not None}
    status, reason, measurement = "review_required", "", None
    if data["operator_rejection"]:
        status, reason = "rejected", data["operator_rejection"]
    elif scale is None:
        status, reason = "review_required", "Подтвердите масштаб STL."
    elif protocol == "supraaural":
        missing = set(LATERAL_TITLES) - set(lateral)
        if missing:
            status, reason = "review_required", f"Отметьте точки методики: {len(missing)} из {len(LATERAL_TITLES)} осталось."
        else:
            try:
                candidate = measure_supraaural(mesh, scale, lateral)
            except (GeometryError, MemoryError) as exc:
                status = "rejected" if confirmed or isinstance(exc, MemoryError) else "review_required"
                reason = str(exc) if not isinstance(exc, MemoryError) else "Недостаточно памяти для расчёта измерений."
            else:
                status, reason = ("ok", "") if confirmed else ("review_required", "Проверьте восемь ориентиров и стороны пациента.")
                measurement = candidate if status == "ok" else None
    elif set(points) != set(LANDMARKS):
        status, reason = "review_required", "Поставьте Se, TrL и TrR."
    elif quality_reason := _crown_warning(mesh, points):
        status, reason = "review_required", quality_reason
    elif mode != "level3" and ("occiput" not in posterior or mode == "above" and "above" not in posterior):
        status, reason = "review_required", ("Не удалось определить бугор по форме затылка. Отметьте бугор на модели."
                                                if "occiput" not in posterior else
                                                "Не удалось определить верхнюю точку по форме затылка. Отметьте точку выше бугра.")
    else:
        try:
            candidate = measure(mesh, points, scale, section_mode=mode, **posterior)
        except (GeometryError, MemoryError) as exc:
            status = "rejected" if confirmed or isinstance(exc, MemoryError) else "review_required"
            reason = str(exc) if not isinstance(exc, MemoryError) else "Недостаточно памяти для расчёта сечения."
            if status == "review_required" and {"suggested", "estimated"}.intersection(data["sources"].values()) and mode == "level3":
                reason = f"Проверьте предложенные точки. {reason}"
        else:
            status, reason = ("ok", "") if confirmed else ("review_required", "Проверьте ориентиры, стороны пациента и положение сечения.")
            measurement = candidate if status == "ok" else None
    regional, regional_reason = None, ""
    if status == "ok" and protocol == "section":
        try:
            from .regional_volumes import measure_regions
            regional = measure_regions(mesh, points, scale)
        except (GeometryError, MemoryError) as exc:
            regional_reason = str(exc) if not isinstance(exc, MemoryError) else "Недостаточно памяти для регионального расчёта."
    report = Report(scan_id=data["scan_id"], status=status, reason=reason,
                    warnings=mesh.warnings, points=points, sources=data["sources"],
                    mm_per_unit=scale, measurement=measurement,
                    model_version=data["model_version"],
                    physician_reviewed=data["physician_reviewed"] and status == "ok",
                    synthetic=data["synthetic"], section_mode=mode,
                    occiput=data["occiput"], above=data["above"],
                    posterior_sources=data["posterior_sources"], protocol=protocol,
                    lateral_points=lateral, lateral_sources=data["lateral_sources"],
                    caliper_model_version=data["caliper_model_version"],
                    regional=regional, regional_reason=regional_reason,
                    source_sha256=mesh.sha256)
    return AnalysisResult(API_VERSION, path, mesh.sha256, report)


def _crown_warning(mesh, points) -> str:
    from .vault_quality import crown_warning
    return crown_warning(mesh, points)


def _suggest_draft(mesh, path: Path, scale: float, protocol: str,
                   section_mode: str, model_path: str | Path | None) -> tuple[dict, str]:
    from .demo import is_teaching_mesh
    if protocol == "supraaural":
        section_mode = "level3"
    points, sources, lateral, lateral_sources = {}, {}, {}, {}
    posterior, posterior_sources = {}, {}
    version, reason = "Ручная разметка", ""
    if protocol == "section":
        from .automation import load_model, suggest as suggest_points
        from .atlas_model import installed_path
        from .occipital_profile import propose_posterior_points
        try:
            selected_model = Path(model_path) if model_path is not None else installed_path()
            model = load_model(selected_model) if selected_model is not None else None
            proposal = suggest_points(mesh, model)
            points = proposal.points
            sources = {name: "estimated" if name in proposal.estimated else "suggested" for name in points}
            version, reason = proposal.version, proposal.reason
            if set(points) == set(LANDMARKS) and section_mode != "level3":
                posterior = propose_posterior_points(mesh, anatomical_frame(points))
                posterior_sources = dict.fromkeys(posterior, "estimated")
        except (GeometryError, OSError, ValueError, RuntimeError, MemoryError) as exc:
            reason = "Не удалось загрузить модель ориентиров." if isinstance(exc, OSError) else str(exc)
    else:
        from .caliper_landmarks import CALIPER_MODEL_VERSION, predict_caliper_landmarks
        try:
            if model_path is None:
                lateral = predict_caliper_landmarks(mesh)
                version = CALIPER_MODEL_VERSION
            else:
                from .reviewed_caliper import load_reviewed_caliper_model, predict_reviewed_caliper
                model = load_reviewed_caliper_model(model_path)
                lateral = predict_reviewed_caliper(mesh, model)
                version = model["model_id"]
            lateral_sources = dict.fromkeys(lateral, "suggested")
            reason = "Проверьте восемь предложенных ориентиров и стороны пациента."
        except (GeometryError, OSError, ValueError, RuntimeError, MemoryError) as exc:
            reason = "Не удалось загрузить модель ориентиров." if isinstance(exc, OSError) else str(exc)
    return dict(scan_id=f"scan-{mesh.sha256[:12]}", sha256=mesh.sha256,
                points=points, sources=sources, mm_per_unit=scale,
                physician_reviewed=False, landmarks_confirmed=False,
                model_version=version, synthetic=is_teaching_mesh(path), section_mode=section_mode,
                occiput=posterior.get("occiput"), above=posterior.get("above"),
                posterior_sources=posterior_sources, protocol=protocol,
                lateral_points=lateral, lateral_sources=lateral_sources,
                caliper_model_version=version if protocol == "supraaural" else None), reason


def export_report(result: AnalysisResult, pdf: str | Path) -> tuple[Path, Path]:
    """Write a PDF/CSV pair; Qt is initialized without opening the workbench."""
    from PySide6.QtWidgets import QApplication

    _application = QApplication.instance() or QApplication([])
    target = Path(pdf)
    if target.suffix.lower() != ".pdf":
        raise ValueError("Путь экспорта должен иметь расширение .pdf")
    target.parent.mkdir(parents=True, exist_ok=True)
    export_pair(target, result.report)
    return target, target.with_suffix(".csv")
