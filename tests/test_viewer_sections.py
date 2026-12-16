"""Posterior markers and section planes remain separate viewer geometry."""
import os
from types import SimpleNamespace

import numpy as np
from PySide6.QtWidgets import QApplication
from vtkmodules.util.numpy_support import vtk_to_numpy

from saigak_orto.geometry import Frame, Mesh
from saigak_orto.viewer import SurfaceView


def _box():
    vertices = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                         [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                      [0, 5, 1], [0, 4, 5], [1, 6, 2], [1, 5, 6],
                      [2, 7, 3], [2, 6, 7], [3, 4, 0], [3, 7, 4]])
    return Mesh(vertices, faces)


def test_back_view_and_independent_posterior_section_planes():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    application = QApplication.instance() or QApplication([])
    view = SurfaceView()
    view.set_mesh(_box())
    original = Frame(np.zeros(3), np.array([1., 0., 0.]),
                     np.array([0., 1., 0.]), np.array([0., 0., 1.]))
    active = Frame(np.array([0., 0., .3]), np.array([1., 0., 0.]),
                   np.array([0., .866, .5]), np.array([0., -.5, .866]))
    measurement = SimpleNamespace(frame=original, section_frame=active, section_mode="through",
                                  center=active.origin, contour=np.zeros((2, 3)), chords={})
    view.update_overlays({}, measurement, show_planes=True, show_lines=True,
                         posterior_points={"occiput": [0., -1., 0.], "above": [0., -1., .5]})
    assert view.overlays[1].GetInput() == "Бугор"
    assert view.overlays[3].GetInput() == "Выше"
    assert view.overlays[6].GetInput() == "Level 0"
    assert view.overlays[9].GetInput() == "По бугру"
    level0 = vtk_to_numpy(view.overlays[4].GetMapper().GetInput().GetPoints().GetData())
    active_plane = vtk_to_numpy(view.overlays[7].GetMapper().GetInput().GetPoints().GetData())
    np.testing.assert_allclose(level0[:, 2], 0.)
    np.testing.assert_allclose((active_plane - active.origin) @ active.superior, 0., atol=1e-3)
    assert view.overlays[-1].GetProperty().GetColor() == (0.98, 0.6, 0.97)
    view.set_view("back")
    camera = view.renderer.GetActiveCamera()
    direction = np.array(camera.GetPosition()) - camera.GetFocalPoint()
    assert direction @ -original.anterior > 0
    measurement.section_mode = "above"
    view.update_overlays({}, measurement, show_planes=True, show_lines=False)
    assert view.overlays[-1].GetInput() == "Выше бугра"
    view.close()
    del application
