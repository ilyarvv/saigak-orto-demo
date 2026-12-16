"""Offline, CPU-only multiview face evidence from shaded STL geometry.

YuNet is a photographic face detector, so this module abstains unless several
nearby camera views produce geometrically consistent five-point detections.
All renderings and inference remain in this process. Returned anchors are
triangle-barycentric points on the original surface, in native STL units.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from .atlas_pose import PoseCandidate

# Original: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
# The adjacent MIT license applies to these YuNet weights. Keep the pinned
# digest when refreshing the model; no runtime network request is allowed.
SIZE = 512
MODEL = Path(__file__).with_name("models") / "face_detection_yunet_2023mar.onnx"
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def _face_detector(threshold):
    import cv2

    # OpenCV's ONNX file reader can fail on Windows paths with Cyrillic names.
    weights = np.frombuffer(MODEL.read_bytes(), dtype=np.uint8)
    return cv2.FaceDetectorYN.create(
        "onnx", weights, np.empty(0, dtype=np.uint8), (SIZE, SIZE),
        score_threshold=float(threshold), nms_threshold=.3, top_k=30,
    )


@dataclass
class RenderFaceCandidate:
    pose: PoseCandidate
    anchors: dict[str, np.ndarray]
    score: float
    evidence: dict


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def _camera_direction(pose, yaw, pitch):
    a, l, u = pose.axes[:, 1], pose.axes[:, 0], pose.axes[:, 2]
    return _unit(a * np.cos(yaw) * np.cos(pitch)
                 + l * np.sin(yaw) * np.cos(pitch) + u * np.sin(pitch))


def _surface_normals(vertices, faces):
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    center = vertices.mean(axis=0)
    outward = triangles.mean(axis=1) - center
    cross *= np.where(np.einsum("ij,ij->i", cross, outward) < 0, -1., 1.)[:, None]
    normals = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    return normals


@njit(cache=False)
def _rasterize(screen, illumination, faces):
    """Orthographic CPU z-buffer with smooth barycentric vertex lighting."""
    bgr = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    bgr[:, :, 0] = 66
    bgr[:, :, 1] = 61
    bgr[:, :, 2] = 56
    depth = np.full((SIZE, SIZE), -np.inf, dtype=np.float64)
    owner = np.full((SIZE, SIZE), -1, dtype=np.int32)
    bary = np.zeros((SIZE, SIZE, 3), dtype=np.float64)
    for fi in range(len(faces)):
        ia, ib, ic = faces[fi]
        ax, ay, az = screen[ia]
        bx, by, bz = screen[ib]
        cx, cy, cz = screen[ic]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-8:
            continue
        xlo = max(0, int(np.floor(min(ax, bx, cx) - .5)))
        xhi = min(SIZE - 1, int(np.ceil(max(ax, bx, cx) - .5)))
        ylo = max(0, int(np.floor(min(ay, by, cy) - .5)))
        yhi = min(SIZE - 1, int(np.ceil(max(ay, by, cy) - .5)))
        for y in range(ylo, yhi + 1):
            py = y + .5
            for x in range(xlo, xhi + 1):
                px = x + .5
                wa = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
                wb = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
                wc = 1. - wa - wb
                if wa < -1e-7 or wb < -1e-7 or wc < -1e-7:
                    continue
                z = wa * az + wb * bz + wc * cz
                if z <= depth[y, x]:
                    continue
                depth[y, x] = z
                owner[y, x] = fi
                bary[y, x, 0] = wa
                bary[y, x, 1] = wb
                bary[y, x, 2] = wc
                shade = min(1.15, max(.25, wa * illumination[ia] + wb * illumination[ib]
                                       + wc * illumination[ic]))
                bgr[y, x, 0] = min(255, int(171 * shade))
                bgr[y, x, 1] = min(255, int(191 * shade))
                bgr[y, x, 2] = min(255, int(215 * shade))
    return bgr, owner, bary


def render_cpu(mesh, pose, direction, normals=None):
    """Render without VTK/OpenGL; return image and exact triangle lift buffers."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    normals = _surface_normals(vertices, faces) if normals is None else normals
    direction = _unit(direction)
    right = _unit(np.cross(-direction, pose.axes[:, 2]))
    up = _unit(np.cross(direction, right))
    focal = pose.origin + pose.axes[:, 2] * (.06 * pose.scale)
    displacement = vertices - focal
    factor = SIZE / (2.7 * pose.scale)
    screen = np.column_stack((SIZE / 2 + displacement @ right * factor,
                              SIZE / 2 - displacement @ up * factor,
                              displacement @ direction))
    light1 = _unit(direction * .85 + right * .27 + up * .45)
    light2 = _unit(direction * .35 - right * .70 + up * .50)
    illumination = (.40 + .48 * np.maximum(0, normals @ light1)
                    + .24 * np.maximum(0, normals @ light2))
    return _rasterize(np.ascontiguousarray(screen), np.ascontiguousarray(illumination), faces)


def _pick(mesh, owner, bary, pixel, pose=None, direction=None):
    # YuNet landmarks have subpixel coordinates. A nearest-pixel lookup can
    # jump between facets when a tiny float32 re-export moves x across .5.
    # Intersect the continuous orthographic camera ray with only the visible
    # triangles in the surrounding z-buffer cells instead.
    if pose is not None and direction is not None:
        x, y = float(pixel[0]), float(pixel[1])
        if not (np.isfinite(x) and np.isfinite(y) and 1 <= x < SIZE - 2 and 1 <= y < SIZE - 2):
            return None
        ix, iy = int(np.floor(x)), int(np.floor(y))
        candidates = np.unique(owner[iy-1:iy+3, ix-1:ix+3])
        candidates = candidates[candidates >= 0]
        direction = _unit(direction)
        right = _unit(np.cross(-direction, pose.axes[:, 2]))
        up = _unit(np.cross(direction, right))
        focal = pose.origin + pose.axes[:, 2] * (.06 * pose.scale)
        factor = SIZE / (2.7 * pose.scale)
        best_depth, best_point = -np.inf, None
        # The rasterizer samples at integer index + .5. OpenCV reports image
        # coordinates relative to integer pixel centers, hence the offset.
        px, py = x + .5, y + .5
        for fi in candidates:
            triangle = np.asarray(mesh.vertices[mesh.faces[fi]], dtype=float)
            displacement = triangle - focal
            sx = SIZE / 2 + displacement @ right * factor
            sy = SIZE / 2 - displacement @ up * factor
            depth = displacement @ direction
            ax, bx, cx = sx
            ay, by, cy = sy
            denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(denom) < 1e-8:
                continue
            wa = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
            wb = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
            wc = 1. - wa - wb
            if min(wa, wb, wc) < -1e-6:
                continue
            z = wa * depth[0] + wb * depth[1] + wc * depth[2]
            if z > best_depth:
                best_depth = z
                best_point = wa * triangle[0] + wb * triangle[1] + wc * triangle[2]
        if best_point is not None:
            return best_point
        # A keypoint just outside a silhouette can have no intersecting local
        # facet. Preserve the bounded nearest-filled-cell fallback below.
    x, y = int(round(float(pixel[0]))), int(round(float(pixel[1])))
    if not (1 <= x < SIZE - 1 and 1 <= y < SIZE - 1):
        return None
    if owner[y, x] < 0:
        nearby = [(dx * dx + dy * dy, x + dx, y + dy)
                  for dy in range(-2, 3) for dx in range(-2, 3)
                  if 0 <= x + dx < SIZE and 0 <= y + dy < SIZE
                  and owner[y + dy, x + dx] >= 0]
        if not nearby:
            return None
        _, x, y = min(nearby)
    return bary[y, x] @ mesh.vertices[mesh.faces[owner[y, x]]]


def _parse_detection(face, mesh, owner, bary, pose, direction=None):
    # OpenCV FaceDetectorYN: box (x,y,w,h), right eye, left eye, nose,
    # right mouth corner, left mouth corner, confidence.
    if face[2] < SIZE * .18 or face[3] < SIZE * .18:
        return None
    xy = np.asarray(face[4:14], dtype=float).reshape(5, 2)
    if not (np.isfinite(xy).all() and face[14] >= .75):
        return None
    world = [_pick(mesh, owner, bary, point, pose, direction) for point in xy]
    if any(point is None for point in world):
        return None
    eyes = np.asarray(world[:2])
    mouth = np.asarray(world[3:])
    nose = world[2]
    left_axis = pose.axes[:, 0]
    left, right = sorted(eyes, key=lambda p: p @ left_axis, reverse=True)
    mouth_left, mouth_right = sorted(mouth, key=lambda p: p @ left_axis, reverse=True)
    eye_width = float(np.linalg.norm(left - right)) / pose.scale
    if not (.12 <= eye_width <= .90):
        return None
    q = (np.asarray([left, right, nose, mouth_left, mouth_right]) - pose.origin) @ pose.axes / pose.scale
    # Anatomical order in the candidate frame, with measured depth separation.
    if not (q[0, 0] > q[1, 0] and q[3, 0] > q[4, 0]
            and q[2, 2] < min(q[0, 2], q[1, 2]) + .06
            and q[2, 2] > max(q[3, 2], q[4, 2]) - .06
            and abs(q[2, 0]) < .18):
        return None
    return {"orbit_left": left, "orbit_right": right, "nose_tip": nose,
            "mouth_left": mouth_left, "mouth_right": mouth_right,
            "confidence": float(face[14]), "box": np.asarray(face[:4], dtype=float)}


def _agree(a, b, scale):
    names = ("orbit_left", "orbit_right", "nose_tip", "mouth_left", "mouth_right")
    errors = [np.linalg.norm(a[name] - b[name]) / scale for name in names]
    return max(errors) < .16 and np.median(errors) < .09


def detect_face(mesh, poses, *, max_poses=8, threshold=.75):
    """Return corroborated pose/anchor candidates, or abstain with ``[]``.

    ``poses`` are atlas_pose.PoseCandidate values. The detector does no
    downloading, training, filesystem writes, or network access at runtime.
    """

    if not MODEL.is_file():
        return []
    poses = list(poses)[:max_poses]
    if not poses or not len(mesh.faces):
        return []
    normals = _surface_normals(np.asarray(mesh.vertices, dtype=float),
                               np.asarray(mesh.faces, dtype=np.int64))
    detector = _face_detector(threshold)
    result = []
    for pose in poses:
        observations = []
        for yaw, pitch in ((0, 0), (-.28, 0), (.28, 0), (0, -.20), (0, .20)):
            direction = _camera_direction(pose, yaw, pitch)
            bgr, owner, bary = render_cpu(mesh, pose, direction, normals)
            _, faces = detector.detect(bgr)
            if faces is None:
                continue
            for face in faces[:3]:
                hit = _parse_detection(face, mesh, owner, bary, pose, direction)
                if hit is not None:
                    hit["view"] = (yaw, pitch)
                    observations.append(hit)
        for item in observations:
            group = [other for other in observations if _agree(item, other, pose.scale)]
            views = {tuple(x["view"]) for x in group}
            if len(views) < 2:
                continue
            representative = max(group, key=lambda x: x["confidence"])
            anchors = {name: representative[name] for name in
                       ("orbit_left", "orbit_right", "nose_tip", "mouth_left", "mouth_right")}
            score = float(np.mean([x["confidence"] for x in group]) * min(1., len(views) / 3))
            result.append(RenderFaceCandidate(pose, anchors, score,
                          {"method": "cpu_yunet_render_v2", "view_count": len(views),
                           "confidence": float(np.mean([x["confidence"] for x in group]))}))
            break
    result.sort(key=lambda item: item.score, reverse=True)
    return result


def _sphere_directions(basis):
    """Twenty dodecahedron vertices cover the whole viewing sphere."""
    phi = (1. + np.sqrt(5.)) / 2.
    coordinates = []
    for x in (-1., 1.):
        for y in (-1., 1.):
            for z in (-1., 1.):
                coordinates.append((x, y, z))
    for a in (-1., 1.):
        for b in (-1., 1.):
            coordinates.extend(((0., a / phi, b * phi),
                                (a / phi, b * phi, 0.),
                                (a * phi, 0., b / phi)))
    return [_unit(basis @ np.asarray(x)) for x in coordinates]


def _view_pose(origin, scale, basis, direction, quarter_turn):
    """A camera frame whose roll is independent of anatomical pose seeds."""
    reference = basis[:, int(np.argmin(np.abs(basis.T @ direction)))]
    up = _unit(reference - direction * (reference @ direction))
    right = _unit(np.cross(-direction, up))
    up = (up, right, -up, -right)[quarter_turn]
    right = _unit(np.cross(-direction, up))
    return PoseCandidate(origin, scale, np.column_stack((right, direction, up)), 0.)


def _pose_from_face(world, origin, scale, direction):
    """Infer the anatomical frame from YuNet's ordered eyes and mouth corners."""
    eyes, nose, mouth = np.asarray(world[:2]), world[2], np.asarray(world[3:])
    # In image coordinates YuNet lists the patient's right eye first. A
    # frontal view therefore places the second eye along anatomical left.
    lateral = eyes[1] - eyes[0]
    width = np.linalg.norm(lateral) / scale
    if not (.12 <= width <= .90):
        return None
    left = _unit(lateral)
    upward = eyes.mean(axis=0) - mouth.mean(axis=0)
    upward -= left * (upward @ left)
    if np.linalg.norm(upward) < .12 * scale:
        return None
    up = _unit(upward)
    anterior = np.cross(left, up)
    if anterior @ direction < .45:
        return None
    pose = PoseCandidate(origin.copy(), float(scale), np.column_stack((left, anterior, up)), 0.)
    q = (np.asarray(world) - origin) @ pose.axes / scale
    if not (q[1, 0] > q[0, 0] and q[4, 0] > q[3, 0]
            and q[2, 2] < min(q[0, 2], q[1, 2]) + .06
            and q[2, 2] > max(q[3, 2], q[4, 2]) - .06
            and abs(q[2, 0]) < .18):
        return None
    return pose


def recover_face(mesh, poses=(), *, threshold=.75, exhaustive=False):
    """Recover a corroborated facial frame by sweeping sphere and camera roll.

    This route uses the mesh's PCA axes only as a rotation-equivariant camera
    lattice. It neither trusts supplied pose candidates nor excludes directions
    based on a guessed planar cap. It abstains without matching surface evidence
    from at least three nearby views. Set ``exhaustive`` to retain distinct
    competing facial regions when resolving an ambiguous result.
    """
    from .atlas_pose import _normalise

    if not MODEL.is_file() or not len(mesh.faces):
        return []
    origin, scale, _, _, basis = _normalise(mesh)
    normals = _surface_normals(np.asarray(mesh.vertices, dtype=float),
                               np.asarray(mesh.faces, dtype=np.int64))
    detector = _face_detector(threshold)
    results = []
    for direction in _sphere_directions(basis):
        for roll in range(4):
            camera = _view_pose(origin, scale, basis, direction, roll)
            bgr, owner, bary = render_cpu(mesh, camera, direction, normals)
            _, faces = detector.detect(bgr)
            if faces is None:
                continue
            for face in faces[:3]:
                if (not np.isfinite(face[:15]).all() or face[2] < SIZE * .18
                        or face[3] < SIZE * .18 or face[14] < threshold):
                    continue
                xy = np.asarray(face[4:14], dtype=float).reshape(5, 2)
                world = [_pick(mesh, owner, bary, point, camera, direction) for point in xy]
                if any(point is None for point in world):
                    continue
                pose = _pose_from_face(world, origin, scale, direction)
                if pose is None:
                    continue
                if any(np.linalg.norm(world[2] - old.anchors["nose_tip"]) < .20 * scale
                       for old in results):
                    continue
                observations = []
                for yaw, pitch in ((0., 0.), (-.25, 0.), (.25, 0.), (0., -.18), (0., .18)):
                    near = _camera_direction(pose, yaw, pitch)
                    image, near_owner, near_bary = render_cpu(mesh, pose, near, normals)
                    _, found = detector.detect(image)
                    if found is None:
                        continue
                    for detection in found[:3]:
                        hit = _parse_detection(detection, mesh, near_owner, near_bary, pose, near)
                        if hit is not None:
                            hit["view"] = (yaw, pitch)
                            observations.append(hit)
                for item in observations:
                    group = [other for other in observations if _agree(item, other, scale)]
                    views = {tuple(x["view"]) for x in group}
                    # Searching eighty arbitrary views creates more chances
                    # for a coincidental two-view match than the local pose
                    # route. Require a third independent view here.
                    if len(views) < 3:
                        continue
                    representative = max(group, key=lambda x: x["confidence"])
                    anchors = {name: representative[name] for name in
                               ("orbit_left", "orbit_right", "nose_tip", "mouth_left", "mouth_right")}
                    score = float(np.mean([x["confidence"] for x in group]) * min(1., len(views) / 3))
                    if any(np.linalg.norm(anchors["nose_tip"] - old.anchors["nose_tip"]) < .20 * scale
                           for old in results):
                        break
                    results.append(RenderFaceCandidate(pose, anchors, score,
                                   {"method": "cpu_yunet_sphere_v1", "view_count": len(views),
                                    "confidence": float(np.mean([x["confidence"] for x in group]))}))
                    break
            if not exhaustive and any(item.score >= .85 for item in results):
                break
        if not exhaustive and any(item.score >= .85 for item in results):
            break
    results.sort(key=lambda item: item.score, reverse=True)
    return results
