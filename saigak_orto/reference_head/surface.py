"""Small triangle-surface adapter used by the local CraniumPy reference matcher."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass
class Surface:
    vertices: np.ndarray
    faces: np.ndarray

    @cached_property
    def triangles(self):
        return self.vertices[self.faces]

    @cached_property
    def area(self):
        t = self.triangles
        return .5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()


def read_template(path):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkIOPLY import vtkPLYReader

    reader = vtkPLYReader()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    coords = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    cells = mesh.GetPolys()
    if not np.all(np.diff(vtk_to_numpy(cells.GetOffsetsArray())) == 3):
        raise ValueError("Повреждена треугольная сетка эталонной головы.")
    return Surface(coords, vtk_to_numpy(cells.GetConnectivityArray()).reshape(-1, 3).copy())
