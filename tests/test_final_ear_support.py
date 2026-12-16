"""Review only automatic ears whose final surface coordinate lacks local support."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from saigak_orto.automation import Pose, Suggestion
from saigak_orto.ear_support import review_ear_support
from saigak_orto.geometry import Mesh


def patch(side, defect):
    axis = np.linspace(-9., 9., 61)
    y, z = np.meshgrid(axis, axis)
    # Narrow vertical trough between the tragal and upper ridges, beside a concha.
    height = 2.5 * (1 - np.exp(-.5 * (z / .9)**2)) - 3 * np.exp(-.5 * ((y + 3) / 1.2)**2)
    if defect == "smooth":
        height = y * .6 + z * .25
    vertex = np.column_stack((side * (50 + height.ravel()), y.ravel(), z.ravel()))
    grid = np.arange(len(vertex)).reshape(y.shape)
    a, b = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel()
    c, d = grid[1:, :-1].ravel(), grid[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((a, b, c)), np.column_stack((b, d, c))))
    point = vertex[grid[30, 30]].copy()
    if defect == "hole":
        centres = vertex[faces].mean(axis=1)
        faces = faces[~((centres[:, 1] < -1.) & (np.abs(centres[:, 2]) < 1.))]
    if defect == "covered":
        faces = np.vstack((faces, faces + len(vertex)))
        vertex = np.vstack((vertex, vertex + [side * 5., 0, 0]))
    return vertex, faces, point


@pytest.mark.parametrize("defect", ["smooth", "hole", "covered"])
@pytest.mark.parametrize("angle,scale", [(0., 1.), (.73, .01)])
def test_flags_only_the_affected_final_coordinate(defect, angle, scale):
    left, lf, lp = patch(1, defect)
    right, rf, rp = patch(-1, None)
    rotation = Rotation.from_rotvec(angle * np.array([.4, .7, -.3])).as_matrix()
    origin = np.array([27., -47., 19.])
    apply = lambda p: (p @ rotation.T) * scale + origin
    mesh = Mesh(apply(np.vstack((left, right))), np.vstack((lf, rf + len(left))))
    pose = Pose(origin, rotation, scale)
    proposal = Suggestion({"TrL": apply(lp), "TrR": apply(rp), "Se": origin}, "Проверьте точки.",
                          orientation=pose.as_dict())
    result = review_ear_support(mesh, proposal)
    assert result.estimated == ("TrL",)
    assert "TrL" in result.reason
    assert result.points is proposal.points
    # A prior source-quality flag on a well-resolved right fold survives review.
    proposal.estimated = ("TrR",)
    assert review_ear_support(mesh, proposal).estimated == ("TrL", "TrR")

@pytest.mark.parametrize("detail, expected", [(True, ()), (False, ("TrL", "TrR"))])
def test_reference_coordinates_on_project_anatomical_phantom(detail, expected):
    from saigak_orto.demo import anatomical_phantom

    vertices, faces, reference = anatomical_phantom(detail=detail)
    pose = Pose(np.zeros(3), np.diag([-1., 1., 1.]), 90.)
    result = review_ear_support(Mesh(vertices, faces),
                                Suggestion(reference, "", orientation=pose.as_dict()))
    assert result.estimated == expected
    assert result.points is reference
