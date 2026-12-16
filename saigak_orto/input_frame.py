"""Stable intrinsic input coordinates for rotation-equivariant STL inference.

The source loader's vertex order follows scanner xyz, and several downstream
stratified samplers follow triangle order. A rigidly rotated copy of one mesh
therefore used to draw different surface samples. This module establishes an
intrinsic PCA coordinate frame, quantizes only below STL precision, and orders
vertices and faces in that frame. Returned suggestions are mapped back to the
exact input coordinate system.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .atlas_pose import _normalise
from .geometry import Mesh


@dataclass(frozen=True)
class InputFrame:
    """Rigid transform from source STL coordinates to canonical coordinates."""

    origin: np.ndarray
    axes: np.ndarray  # right-handed orthonormal columns in source coordinates

    def to_canonical(self, points):
        return (np.asarray(points) - self.origin) @ self.axes

    def to_world(self, points):
        return np.asarray(points) @ self.axes.T + self.origin

    def restore_suggestion(self, suggestion):
        """Return a suggestion whose points, anchors, and frame use source STL axes."""
        points = {name: self.to_world(point) for name, point in suggestion.points.items()}
        anchors = (None if suggestion.face_anchors is None else
                   {name: self.to_world(point) for name, point in suggestion.face_anchors.items()})
        orientation = None
        if suggestion.orientation is not None:
            orientation = {name: (self.to_world(value) if name == "origin" else
                                  self.axes @ np.asarray(value)).tolist()
                           for name, value in suggestion.orientation.items()}
        return replace(suggestion, points=points, face_anchors=anchors, orientation=orientation)


def _canonical_axes(points: np.ndarray, axes: np.ndarray):
    """Resolve PCA signs using intrinsic odd moments, not scanner axis signs."""
    projection = points @ axes
    moments = np.mean(projection ** 3, axis=0)
    normalizer = np.mean(np.abs(projection) ** 3, axis=0)
    strength = np.abs(moments) / np.maximum(normalizer, 1e-12)
    signs = np.where(moments < 0, -1., 1.)
    directed = axes * signs
    # A proper rotation has a stable inverse. The weakest sign is usually the
    # near-symmetric left-right direction, so derive it from the other two.
    if np.linalg.det(directed) < 0:
        directed[:, int(np.argmin(strength))] *= -1
    return directed


def canonicalize_mesh(mesh: Mesh) -> tuple[Mesh, InputFrame]:
    """Order a mesh intrinsically and return the rigid inverse mapping.

    Coordinates remain in native STL units. No anatomical direction or face
    label is inferred, and no source mesh data is mutated.
    """
    origin, scale, centered, _, pca = _normalise(mesh)
    axes = _canonical_axes(centered, pca)
    frame = InputFrame(origin, axes)
    coordinates = frame.to_canonical(mesh.vertices)
    # A fixed decimal step suppresses floating residuals from rigid transforms
    # while remaining far below measured STL vertex spacing.
    step = 10. ** (int(np.floor(np.log10(scale))) - 9)
    rounded = np.rint(coordinates / step).astype(np.int64)
    # Avoid collapsing exceptionally close distinct vertices.
    for _ in range(6):
        if len(np.unique(rounded, axis=0)) == len(rounded):
            break
        step *= .1
        rounded = np.rint(coordinates / step).astype(np.int64)
    else:
        rounded, step = coordinates, 1.
    order = np.lexsort((rounded[:, 2], rounded[:, 1], rounded[:, 0]))
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.arange(len(order))
    vertices = rounded[order].astype(np.float64) * step
    faces = inverse[np.asarray(mesh.faces, dtype=np.int64)]
    if len(faces):
        shift = np.argmin(faces, axis=1)
        indices = (np.arange(3)[None, :] + shift[:, None]) % 3
        faces = np.take_along_axis(faces, indices, axis=1)
        # The three spatial bins lead the order. Under float32 STL re-export a
        # few nearly tied vertices can exchange ranks; sorting faces by their
        # own location keeps such swaps local instead of moving triangles to
        # unrelated parts of the head. The remaining keys order local ties.
        centroid = vertices[faces].mean(axis=1)
        bin_width = .0025 * scale
        bins = np.rint(centroid / bin_width).astype(np.int64)
        undirected = np.sort(faces, axis=1)
        face_order = np.lexsort((undirected[:, 2], undirected[:, 1], undirected[:, 0],
                                 centroid[:, 2], centroid[:, 1], centroid[:, 0],
                                 bins[:, 2], bins[:, 1], bins[:, 0]))
        faces = faces[face_order]
    boundary = getattr(mesh, "boundary_indices", None)
    if boundary is not None:
        boundary = inverse[boundary]
    return Mesh(vertices, faces, getattr(mesh, "sha256", ""), getattr(mesh, "warnings", ()), boundary), frame
