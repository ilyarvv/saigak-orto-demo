"""VTK surface picking and measurement overlays for the desktop app."""

import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtGui import QImage
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkLookupTable, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkBillboardTextActor3D,
    vtkCellPicker,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkWindowToImageFilter,
)
import vtkmodules.vtkRenderingFreeType  # Registers label rendering.
import vtkmodules.vtkRenderingOpenGL2  # Registers the OpenGL backend.

from .geometry import LATERAL_TITLES

POINT_COLORS = {
    "Se": (0.42, 0.91, 0.78),
    "TrL": (1.0, 0.69, 0.34),
    "TrR": (0.70, 0.73, 1.0),
    "AboveEarL": (0.53, 0.84, 1.0),
    "AboveEarR": (0.53, 0.84, 1.0),
    "Glabella": (0.52, 0.91, 0.78),
    "Opisthocranion": (0.52, 0.91, 0.78),
    "FrontotemporaleL": (1.0, 0.69, 0.34),
    "LambdoidR": (1.0, 0.69, 0.34),
    "FrontotemporaleR": (0.86, 0.58, 1.0),
    "LambdoidL": (0.86, 0.58, 1.0),
}
POINT_LABELS = {name: title.split(" · ")[0] for name, title in LATERAL_TITLES.items()}
POSTERIOR_MARKERS = {
    "occiput": ("Бугор", (0.95, 0.48, 0.87)),
    "above": ("Выше", (0.98, 0.82, 0.39)),
}
SECTION_LABELS = {"level3": "Level 3", "through": "По бугру", "above": "Выше бугра"}
LABEL_FONT = next((font for font in (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/arialbd.ttf",
                                      Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
                   if font.is_file()), None)
LEGEND_FONT = next((font for font in (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/arial.ttf",
                                      Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
                    if font.is_file()), None)
LINE_COLORS = {
    "length": (0.53, 0.79, 1.0),
    "width": (0.53, 0.79, 1.0),
    "diagonal_1": (1.0, 0.69, 0.34),
    "diagonal_2": (0.86, 0.58, 1.0),
}


def _polydata(vertices, faces=None, line=False):
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    points = vtkPoints()
    points.SetData(numpy_to_vtk(vertices, deep=True))
    data = vtkPolyData()
    data.SetPoints(points)
    if faces is not None:
        cells = vtkCellArray()
        corners = np.asarray(faces, dtype=np.int64)
        offsets = np.arange(len(corners) + 1, dtype=np.int64) * corners.shape[1]
        cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                      numpy_to_vtkIdTypeArray(corners.ravel(), deep=True))
        data.SetPolys(cells)
    if line:
        cells = vtkCellArray()
        cells.InsertNextCell(len(vertices))
        for index in range(len(vertices)):
            cells.InsertCellPoint(index)
        data.SetLines(cells)
    return data


def _actor(data, color, *, width=1.0, opacity=1.0):
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(data)
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.SetPickable(False)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    actor.GetProperty().SetLineWidth(width)
    return actor


class SurfaceView(QVTKRenderWindowInteractor):
    point_picked = Signal(str, object)
    pick_missed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.renderer = vtkRenderer()
        self.renderer.SetBackground(0.055, 0.082, 0.107)
        self.renderer.SetBackground2(0.106, 0.149, 0.183)
        self.renderer.GradientBackgroundOn()
        self.GetRenderWindow().SetMultiSamples(4)
        self.GetRenderWindow().AddRenderer(self.renderer)
        self.picker = vtkCellPicker()
        self.picker.PickFromListOn()
        self.picker.SetTolerance(0.0003)
        self.style = vtkInteractorStyleTrackballCamera()
        self.GetRenderWindow().GetInteractor().SetInteractorStyle(self.style)
        self.style.AddObserver("LeftButtonPressEvent", self._left_press)
        self.surface = None
        self.mesh = None
        self.frame = None
        self.overlays = []
        self.active_point = None
        self.ready = False
        self.asymmetry_result = None
        self.asymmetry_actor = None
        self.asymmetry_legend = None
        self.asymmetry_region = "all"
        self.asymmetry_visible = False

    def start(self):
        if not self.ready:
            self.Initialize()
            self.ready = True
            self.render()

    def render(self):
        if self.ready:
            self.GetRenderWindow().Render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.asymmetry_legend is not None:
            self._size_legend(self.asymmetry_legend)

    def _size_legend(self, bar):
        # QVTK reports 72 DPI per logical pixel at 100% display scaling.
        scale = self.GetRenderWindow().GetDPI() / 72
        bar.SetMaximumWidthInPixels(round(62 * scale))
        bar.SetMaximumHeightInPixels(round(164 * scale))
        bar.SetTextPad(round(5 * scale))
        bar.SetVerticalTitleSeparation(round(4 * scale))

    def set_mesh(self, mesh):
        self.renderer.RemoveAllViewProps()
        self.picker.RemoveAllLocators()
        self.picker.InitializePickList()
        self.overlays.clear()
        self.active_point = None
        self.frame = None
        self.surface = None
        self.mesh = mesh
        self.asymmetry_result = None
        self.asymmetry_actor = None
        self.asymmetry_legend = None
        self.asymmetry_visible = False
        self.asymmetry_region = "all"
        if mesh is not None:
            data = _polydata(mesh.vertices, mesh.faces)
            self.surface = _actor(data, (0.73, 0.78, 0.79), opacity=0.87)
            self.surface.GetProperty().SetSpecular(0.24)
            self.surface.GetProperty().SetSpecularPower(22)
            self.surface.SetPickable(True)
            self.renderer.AddActor(self.surface)
            self.picker.AddPickList(self.surface)
            self.locator = vtkStaticCellLocator()
            self.locator.SetDataSet(data)
            self.locator.BuildLocator()
            self.picker.AddLocator(self.locator)
            self.set_view("perspective")
        self.render()

    def set_asymmetry_map(self, result, *, visible=True, region="all"):
        """Show a geometric bilateral map on the observed scalp surface.

        `region` is a visual anatomical crop, not a clinical regional score.
        The original uncoloured actor remains the only pickable surface.
        """
        if region not in {"all", "frontal", "occipital"}:
            raise ValueError("Unknown asymmetry region")
        if self.asymmetry_actor is not None:
            self.renderer.RemoveActor(self.asymmetry_actor)
            self.asymmetry_actor = None
        if self.asymmetry_legend is not None:
            self.renderer.RemoveViewProp(self.asymmetry_legend)
            self.asymmetry_legend = None
        self.asymmetry_result = result
        self.asymmetry_region = region
        self.asymmetry_visible = bool(visible and result is not None)
        if self.mesh is None or result is None:
            self.render()
            return
        if len(result.values_mm) != len(self.mesh.vertices):
            raise ValueError("Asymmetry map does not match the active mesh")
        mask = result.valid if region == "all" else result.region_masks[region]
        faces = self.mesh.faces[np.asarray(mask, dtype=bool)[self.mesh.faces].all(axis=1)]
        if not len(faces):
            self.render()
            return
        data = _polydata(self.mesh.vertices, faces)
        scalars = numpy_to_vtk(np.ascontiguousarray(np.nan_to_num(result.values_mm), dtype=np.float64), deep=True)
        scalars.SetName("Разность латеральных радиусов, мм")
        data.GetPointData().SetScalars(scalars)
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(257)
        lut.SetRange(-result.display_limit_mm, result.display_limit_mm)
        lut.Build()
        negative = np.array((0.18, 0.43, 0.70))
        neutral = np.array((0.91, 0.91, 0.86))
        positive = np.array((0.77, 0.32, 0.17))
        for i in range(257):
            t = i / 128 - 1
            rgb = neutral * (1 - abs(t)) + (negative if t < 0 else positive) * abs(t)
            lut.SetTableValue(i, *rgb, 1.)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(data)
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(-result.display_limit_mm, result.display_limit_mm)
        mapper.SetColorModeToMapScalars()
        mapper.SetScalarModeToUsePointData()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-1., -1.)
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.SetPickable(False)
        actor.SetVisibility(self.asymmetry_visible)
        self.renderer.AddActor(actor)
        self.asymmetry_actor = actor
        bar = vtkScalarBarActor()
        bar.SetLookupTable(lut)
        bar.SetTitle("Δ, мм")
        bar.SetLabelFormat("%.0f")
        bar.SetNumberOfLabels(5)
        bar.SetPosition(.035, .12)
        bar.SetWidth(.15)
        bar.SetHeight(.41)
        bar.SetBarRatio(.17)
        self._size_legend(bar)
        bar.UnconstrainedFontSizeOn()
        for prop, size in ((bar.GetTitleTextProperty(), 14), (bar.GetLabelTextProperty(), 13)):
            prop.SetFontSize(size)
            prop.SetColor(.91, .94, .95)
            prop.BoldOff()
            prop.ItalicOff()
            prop.ShadowOff()
            if LEGEND_FONT is not None:
                prop.SetFontFamilyAsString("File")
                prop.SetFontFile(str(LEGEND_FONT))
        bar.SetPickable(False)
        bar.SetVisibility(self.asymmetry_visible)
        self.renderer.AddViewProp(bar)
        self.asymmetry_legend = bar
        self.render()

    def set_asymmetry_visible(self, visible):
        self.asymmetry_visible = bool(visible and self.asymmetry_result is not None)
        for actor in (self.asymmetry_actor, self.asymmetry_legend):
            if actor is not None:
                actor.SetVisibility(self.asymmetry_visible)
        self.render()

    def _left_press(self, style, _event):
        if not self.active_point:
            style.OnLeftButtonDown()
            return
        if self.mesh is None:
            return
        x, y = style.GetInteractor().GetEventPosition()
        if self.picker.Pick(x, y, 0, self.renderer) and self.picker.GetCellId() >= 0:
            key = self.active_point
            self.active_point = None
            # VTK accepts hits just outside triangle edges within its pick
            # tolerance. Store a point on the actual picked STL triangle.
            u, v, _ = self.picker.GetPCoords()
            weights = np.maximum([1. - u - v, u, v], 0.)
            triangle = self.mesh.vertices[self.mesh.faces[self.picker.GetCellId()]]
            self.point_picked.emit(key, (weights / weights.sum()) @ triangle)
        else:
            self.pick_missed.emit()

    def set_view(self, mode, *, render=True, focus=None):
        if self.mesh is None:
            return
        if focus is None:
            bounds = self.mesh.vertices.min(axis=0), self.mesh.vertices.max(axis=0)
        else:
            focus = np.asarray(focus, dtype=float)
            radius = self.mesh.diagonal * .12
            bounds = (focus - radius, focus + radius)
        center = (bounds[0] + bounds[1]) / 2
        if self.frame is None:
            left, anterior, superior = ((-1, 0, 0), (0, 1, 0), (0, 0, 1))
        elif isinstance(self.frame, dict):
            left, anterior, superior = (self.frame[key] for key in ("left", "anterior", "superior"))
        else:
            left, anterior, superior = self.frame.left, self.frame.anterior, self.frame.superior
        left, anterior, superior = map(np.asarray, (left, anterior, superior))
        directions = {
            "perspective": (anterior - 0.9 * left + 0.32 * superior, superior),
            "front": (anterior, superior),
            "back": (-anterior, superior),
            "left": (left, superior),
            "right": (-left, superior),
            "top": (superior, anterior),
        }
        direction, up = directions[mode]
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + direction / np.linalg.norm(direction) * self.mesh.diagonal * 2))
        camera.SetViewUp(*up)
        # Fit the actual head, not the long section planes and billboard
        # labels. Otherwise switching views can shrink the scalp map severely.
        self.renderer.ResetCamera((float(bounds[0][0]), float(bounds[1][0]),
                                   float(bounds[0][1]), float(bounds[1][1]),
                                   float(bounds[0][2]), float(bounds[1][2])))
        self.renderer.ResetCameraClippingRange()
        if render:
            self.render()

    def _add(self, actor):
        self.renderer.AddActor(actor)
        self.overlays.append(actor)

    def _label(self, name, location, color, offset=(6, 5)):
        label = vtkBillboardTextActor3D()
        label.SetInput(name)
        label.SetPosition(*location)
        label.SetDisplayOffset(*offset)
        if not name.isascii() and LABEL_FONT is not None:
            label.GetTextProperty().SetFontFamilyAsString("File")
            label.GetTextProperty().SetFontFile(str(LABEL_FONT))
        label.GetTextProperty().SetFontSize(19)
        label.GetTextProperty().SetBold(True)
        label.GetTextProperty().SetColor(*color)
        label.GetTextProperty().SetBackgroundColor(0.055, 0.082, 0.107)
        label.GetTextProperty().SetBackgroundOpacity(0.85)
        label.PickableOff()
        self._add(label)

    def update_overlays(self, points, measurement=None, show_planes=True, show_lines=True,
                        anchors=None, posterior_points=None):
        for actor in self.overlays:
            self.renderer.RemoveActor(actor)
        self.overlays.clear()
        if self.mesh is None:
            return
        self.surface.GetProperty().SetOpacity(0.37 if measurement is not None and show_lines else 0.9)
        if anchors:
            for name, position in anchors.items():
                marker = vtkSphereSource()
                marker.SetCenter(*position)
                marker.SetRadius(self.mesh.diagonal * .006)
                marker.Update()
                self._add(_actor(marker.GetOutput(), (.35, .85, 1.0)))
        for name, position in points.items():
            ball = vtkSphereSource()
            ball.SetCenter(*position)
            ball.SetRadius(self.mesh.diagonal * 0.011)
            ball.SetThetaResolution(16)
            ball.SetPhiResolution(12)
            ball.Update()
            self._add(_actor(ball.GetOutput(), POINT_COLORS[name]))
            self._label(POINT_LABELS.get(name, name), position, POINT_COLORS[name])
        if posterior_points:
            for name, (title, color) in POSTERIOR_MARKERS.items():
                if name not in posterior_points:
                    continue
                marker = vtkSphereSource()
                marker.SetCenter(*posterior_points[name])
                marker.SetRadius(self.mesh.diagonal * .008)
                marker.SetThetaResolution(16)
                marker.SetPhiResolution(12)
                marker.Update()
                self._add(_actor(marker.GetOutput(), color))
                self._label(title, posterior_points[name], color)
        if measurement is not None:
            self.frame = measurement.frame
        caliper = getattr(measurement, "section_mode", None) == "supraaural"
        if measurement is not None and not caliper:
            section_frame = getattr(measurement, "section_frame", None) or measurement.frame
            section_mode = getattr(measurement, "section_mode", "level3")
            custom_section = section_mode != "level3"
            if show_planes:
                for title, center, plane_frame, color in (
                    ("Level 0", measurement.frame.origin, measurement.frame, (0.52, 0.67, 0.85)),
                    (SECTION_LABELS.get(section_mode, "Сечение"), measurement.center,
                     section_frame, (0.83, 0.52, 0.95) if custom_section else (0.34, 0.91, 0.75)),
                ):
                    x = plane_frame.left * self.mesh.diagonal * 0.34
                    y = plane_frame.anterior * self.mesh.diagonal * 0.36
                    corners = np.array([center - x - y, center + x - y, center + x + y, center - x + y])
                    self._add(_actor(_polydata(corners, np.array([[0, 1, 2, 3]])), color, opacity=0.11))
                    self._add(_actor(_polydata(corners[[0, 1, 2, 3, 0]], line=True), color, width=1.1, opacity=0.57))
                    offset = (8, 24) if custom_section and title != "Level 0" else (6, 5)
                    self._label(title, corners[2], color, offset)
            if show_lines:
                contour_color = (0.98, 0.60, 0.97) if custom_section else (0.43, 1.0, 0.85)
                self._add(_actor(_polydata(measurement.contour, line=True), contour_color, width=4.1))
        if measurement is not None and show_lines:
            for name, endpoints in measurement.chords.items():
                color = LINE_COLORS[name]
                self._add(_actor(_polydata(endpoints, line=True), color, width=2.7))
                position = 0.25 * endpoints[0] + 0.75 * endpoints[1] if caliper else endpoints[1]
                self._label({"length": "L", "width": "W", "diagonal_1": "D1", "diagonal_2": "D2"}[name],
                            position, color)
        self.render()

    def capture(self):
        if self.mesh is None or not self.ready:
            return None
        capture = vtkWindowToImageFilter()
        capture.SetInput(self.GetRenderWindow())
        capture.ReadFrontBufferOff()
        capture.Update()
        data = capture.GetOutput()
        width, height, _ = data.GetDimensions()
        if width < 2 or height < 2:
            return None
        rgb = vtk_to_numpy(data.GetPointData().GetScalars()).reshape(height, width, 3)
        pixels = np.ascontiguousarray(rgb[::-1])
        return QImage(pixels.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()

