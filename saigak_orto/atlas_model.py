"""A locally trained shape model for orientation and landmark search regions."""

from pathlib import Path

import numpy as np

from .geometry import GeometryError, LANDMARKS
from .storage import data_root


VERSION = "surface-atlas-v3"
GRID = 8


def default_path():
    return data_root() / "models" / "surface-atlas-v3.npz"


def installed_path():
    for path in (Path(__file__).with_name("models") / "surface-atlas-v3.npz", default_path()):
        if path.is_file():
            return path
    return None


def surface_sample(mesh):
    triangles = mesh.vertices[mesh.faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1)
    cumulative = np.cumsum(area)
    if not len(cumulative) or cumulative[-1] <= 0:
        raise GeometryError("Недостаточно поверхности для модели формы.")
    # Stratified by triangle area, independent of orientation and scanner units.
    n = min(7000, len(triangles))
    ids = cumulative.searchsorted((np.arange(n) + 0.5) * cumulative[-1] / n)
    return triangles[ids].mean(axis=1)


def descriptor(sample, pose):
    q = (sample - pose.origin) @ pose.axes / pose.scale
    lo, hi = np.quantile(q, [0.015, 0.985], axis=0)
    span = np.maximum(hi - lo, 1e-8)
    unit = np.clip((q - lo) / span, 0, 1)
    bins = np.minimum((unit * GRID).astype(int), GRID - 1)
    features = [span, lo]
    for horizontal, vertical, depth in ((0, 2, 1), (1, 2, 0), (0, 1, 2)):
        index = bins[:, horizontal] + GRID * bins[:, vertical]
        for boundary in (unit[:, depth], 1 - unit[:, depth]):
            projection = np.zeros(GRID * GRID, dtype=float)
            np.maximum.at(projection, index, 0.1 + boundary)
            features.append(projection)
    return np.concatenate(features)


def read_model(path):
    with np.load(Path(path), allow_pickle=False) as store:
        model = {key: store[key].copy() for key in store.files}
    if str(model.get("format")) != VERSION:
        raise ValueError("Несовместимая версия модели формы.")
    dims = 6 + 6 * GRID * GRID
    expected = {"mean": (dims,), "scale": (dims,), "direction": (dims,), "bias": (),
                "offset": (3, 3), "trained": (3,)}
    for key, shape in expected.items():
        if key not in model or model[key].shape != shape or not np.isfinite(model[key]).all():
            raise ValueError(f"Повреждены параметры модели формы ({key}).")
    if np.any(model["scale"] <= 0):
        raise ValueError("Некорректный масштаб признаков модели.")
    modes = model.get("modes")
    if (modes is None or modes.ndim != 2 or modes.shape[1] != dims
            or model.get("coef", np.empty(0)).shape != (3, modes.shape[0], 3)
            or not np.isfinite(modes).all() or not np.isfinite(model["coef"]).all()
            or "model_id" not in model):
        raise ValueError("Повреждены коэффициенты локализации.")
    model["atlas_id"] = "face-context-v6.4.1+" + str(model["model_id"])
    return model


def pose_scores(poses, descriptors, model):
    if not poses:
        raise GeometryError("Не удалось определить ориентацию головы.")
    features = np.clip((descriptors - model["mean"]) / model["scale"], -5, 5)
    learned = features @ model["direction"] + model["bias"]
    priors = np.array([pose.prior for pose in poses])
    relative = (priors - priors.max()) / max(np.ptp(priors), 0.18)
    # Weak classifier logits can be very large on unfamiliar head shapes.
    # Bound their contribution against the independent measured surface cues.
    scores = np.tanh(learned / 3) + 2.1 * relative
    return features, learned, scores


def rank_poses(poses, descriptors, model):
    features, learned, scores = pose_scores(poses, descriptors, model)
    best = int(np.argmax(scores))
    alternatives = [i for i, pose in enumerate(poses) if
                    min(np.diag(poses[best].axes.T @ pose.axes)) < 0.57]
    if ((learned[best] < -2 and not poses[best].strong and poses[best].prior < .45)
            or (alternatives and not poses[best].strong and
                scores[best] - max(scores[i] for i in alternatives) < 0.15)):
        raise GeometryError("Модель формы не смогла согласовать направление лица и свода.")
    return best, features[best]


def search_prior(feature, model):
    shape = model["modes"] @ feature
    prior = model["offset"] + np.einsum("i,kij->kj", shape, model["coef"])
    return np.where(model["trained"][:, None], prior, np.nan)


def constellation(pose, points, quality):
    """Score independent facial and bilateral observations in a candidate frame."""
    q = {k: (p - pose.origin) @ pose.axes / pose.scale for k, p in points.items()}
    evidence = sum(quality[k] for k in points) * .55
    if {"TrL", "TrR"} <= q.keys():
        delta = q["TrL"] - q["TrR"]
        if delta[0] <= 0:
            return -2.
        mismatch = np.linalg.norm(delta[1:]) / delta[0]
        evidence += np.clip(.75 - 3.5 * mismatch, -.7, .75)
    if "Se" in q:
        for k in ("TrL", "TrR"):
            if k in q:
                delta = q["Se"] - q[k]
                evidence += .20 if delta[1] > .30 and -.34 < delta[2] < .60 else -.6
    return evidence


def supported_pose(mesh, poses, descriptors, model):
    from .atlas_landmarks import localize

    features, learned, scores = pose_scores(poses, descriptors, model)
    candidates = []
    for index in np.argsort(-scores, kind="stable")[:8]:
        if scores[index] < scores.max() - 1.5:
            break
        pose = poses[index]
        prior = search_prior(features[index], model)
        try:
            central = localize(mesh, pose.origin, pose.axes, pose.scale, prior=prior)
        except GeometryError:
            central = ({}, {})
        score = scores[index] + constellation(pose, *central)
        candidates.append((score, int(index), prior, central))
    candidates.sort(key=lambda item: item[0], reverse=True)
    score, index, prior, central = candidates[0]
    pose = poses[index]
    alternatives = [other[0] for other in candidates[1:]
                    if min(np.diag(pose.axes.T @ poses[other[1]].axes)) < .57]
    if ((alternatives and score - max(alternatives) < .20) or
            (learned[index] < -2 and pose.prior < .45 and len(central[0]) < 3)):
        raise GeometryError("Рельеф допускает разные направления лица. Проверьте ориентиры вручную.")
    return pose, prior, central


def localized_points(mesh, pose, prior, central):
    """Search across the uncertainty of the 30-degree pitch grid and agree on raw vertices."""
    from .atlas_landmarks import localize

    observations = {name: [] for name in LANDMARKS}
    for degrees in (0, -9, 9, -17, 17):
        angle = np.deg2rad(degrees)
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if degrees == 0:
            points, quality = central
        else:
            try:
                points, quality = localize(mesh, pose.origin, pose.axes @ turn, pose.scale, prior=prior @ turn)
            except GeometryError:
                continue
        for name, vertex in points.items():
            detail = quality["evidence"][name].get("tragion_detail")
            observations[name].append((vertex, quality[name], degrees, detail))
    result = {}
    coarse_ears = []
    for name, found in observations.items():
        if len(found) < 2:
            continue
        xyz = np.array([item[0] for item in found])
        separation = np.linalg.norm(xyz[:, None] - xyz, axis=2) / pose.scale
        neighbors = separation < .12
        weights = np.array([quality / (1 + abs(deg) / 65) for _, quality, deg, _ in found])
        support = neighbors @ weights
        # Prefer an actual observed vertex near the center of the supporting set.
        center = np.argmax(support - .15 * ((np.minimum(separation, .12) / .12) @ weights))
        if neighbors[center].sum() >= 2 and support[center] > .5 * weights.sum():
            result[name] = xyz[center]
            if found[center][3] == "auricular_margin":
                coarse_ears.append(name)
    if not result:
        raise GeometryError("Положение ориентиров не подтвердилось при проверке наклона головы.")
    return result, coarse_ears


def predict_v3(mesh, model, *, prepared=None):
    from .atlas_pose import pose_candidates
    from .automation import Suggestion

    version = str(model["model_id"])
    try:
        if prepared is None:
            poses = pose_candidates(mesh)
            sample = surface_sample(mesh)
            descriptors = np.asarray([descriptor(sample, pose) for pose in poses])
        else:
            poses, descriptors = prepared
        pose, prior, central = supported_pose(mesh, poses, descriptors, model)
        points, coarse_ears = localized_points(mesh, pose, prior, central)
        axes = dict(zip(("left", "anterior", "superior"), pose.axes.T.tolist()))
        axes["origin"] = pose.origin.tolist()
        missing = [name for name in LANDMARKS if name not in points]
        reason = ("Проверьте точки модели. Поставьте вручную " + ", ".join(missing) + "." if missing
                  else "Модель формы предложила три точки. Проверьте корень носа и края козелков.")
        if coarse_ears:
            reason += " " + ", ".join(coarse_ears) + " предложены по общему краю уха. Уточните положение козелка."
        return Suggestion(points, reason, version, axes)
    except GeometryError as exc:
        return Suggestion({}, str(exc), version)


def _register_face(mesh, contexts):
    from .head_registration import fit_regions

    if not contexts:
        return None
    context = contexts[0]
    registrations = []
    for other in contexts:
        if other.score < context.score * .90:
            break
        if any(np.linalg.norm(other.anchors["nose_tip"] - existing.anchors["nose_tip"])
               < .20 * context.pose.scale for _, existing, _, _ in registrations):
            continue
        alignment, areas, scores = fit_regions(mesh, other)
        # Independently match the nasal base before resolving competing facial frames.
        confidence = other.score + 1.2 * scores.get("subnasale", 0.)
        registrations.append((confidence, other, alignment, areas))
    registrations.sort(key=lambda item: item[0], reverse=True)
    merit, context, pose, regions = registrations[0]
    if len(registrations) > 1 and merit - registrations[1][0] < .12:
        return None
    return context, pose, regions


def _observed_targets(mesh, model, sample, context, pose, regions):
    from .context_targets import ear_attachment_evidence, localize_targets
    from .surface_visibility import obscured_ear_points

    anchors = dict(context.anchors)
    anchors.update({"ear_region_" + side: regions[side] for side in ("left", "right") if side in regions})
    feature = np.clip((descriptor(sample, pose) - model["mean"]) / model["scale"], -5, 5)
    prior = search_prior(feature, model)
    if not all(side in regions for side in ("left", "right")):
        from .atlas_landmarks import localize
        try:
            regional, detail = localize(mesh, pose.origin, pose.axes, pose.scale, prior)
        except GeometryError:
            regional = {}
        for side, k in (("left", "TrL"), ("right", "TrR")):
            if side not in regions and k in regional and detail["evidence"][k]["tragion_detail"] == "compact_tragus":
                # A resolved tragal bump supplies a search region for the upper attachment.
                anchors["ear_region_" + side] = regional[k]
    points, _ = localize_targets(mesh, pose, anchors, prior)
    disputed = set()
    for side, key in (("left", "TrL"), ("right", "TrR")):
        direct = points.get(key)
        direct_relief = None
        if side + "_notch" in regions:
            registered = regions[side + "_notch"]
            chosen = registered
            if direct is not None:
                registered_relief = ear_attachment_evidence(mesh, pose, anchors, registered,
                                                            1 if side == "left" else -1)
                direct_relief = ear_attachment_evidence(mesh, pose, anchors, direct,
                                                        1 if side == "left" else -1)
                # A hole or crop next to the registered point can turn a
                # smooth skin slope into a one-row notch. Prefer an
                # independently observed fold only when all three local
                # features and the original surface around it are present.
                direct_supported = bool(
                    not _supported_ear_relief(registered_relief) and
                    _supported_ear_relief(direct_relief) and
                    not obscured_ear_points(mesh, pose, {key: direct}))
                if direct_supported:
                    separation = np.linalg.norm(direct - registered) / pose.scale
                    if separation < .10:
                        chosen = direct
                    elif separation <= .20:
                        # If registration has some local surface support, neither
                        # detector resolves the disagreement. Keep the existing
                        # estimate so it does not move the opposite ear by transfer.
                        if registered_relief is None:
                            chosen = direct
                        disputed.add(key)
                    else:
                        # Reconsider this ear using independent evidence below.
                        chosen = None
            if chosen is None:
                points.pop(key, None)
            else:
                points[key] = chosen
        elif side in regions and key in points:
            separation = np.linalg.norm(points[key] - regions[side])
            if separation > .13 * pose.scale:
                # The independent ear-patch centre is a coarse guide. A
                # nearby fold with complete ipsilateral evidence is preferable
                # to falling back to the smooth centre itself, but the small
                # disagreement still requires operator review.
                relief = ear_attachment_evidence(mesh, pose, anchors, points[key],
                                                 1 if side == "left" else -1)
                region_relief = ear_attachment_evidence(
                    mesh, pose, anchors, regions[side], 1 if side == "left" else -1)
                if (separation <= .20 * pose.scale and _supported_ear_relief(relief) and
                        (separation <= .15 * pose.scale or not _supported_ear_relief(region_relief))):
                    disputed.add(key)
                else:
                    del points[key]
        if key not in points and side + "_relief_notch" in regions:
            points[key] = regions[side + "_relief_notch"]
        if (side + "_notch" in regions and key in points and
                not _supported_ear_relief(ear_attachment_evidence(
                    mesh, pose, anchors, points[key], 1 if side == "left" else -1)) and
                (direct is None or direct_relief is None or direct_relief["coverage"] < .90)):
            # Neither the registered notch nor the independent local search
            # has enough visible tissue at this attachment. Let the regional
            # fallback offer a visibly estimated ear point instead.
            del points[key]
    if "TrL" in points and "TrR" in points:
        span = (points["TrL"] - points["TrR"]) @ pose.axes
        # Only flag gross incompatibility; true cranial asymmetry is retained.
        if span[0] <= 0 or np.linalg.norm(span[1:]) > .38 * span[0]:
            for side, key in (("left", "TrL"), ("right", "TrR")):
                if side + "_notch" not in regions:
                    del points[key]
    disputed.intersection_update(points)
    return points, anchors, disputed


def _supported_ear_relief(evidence):
    """Require a complete tragal fold, not just an atlas or cheek coordinate."""
    return bool(evidence is not None and evidence["coverage"] > .96 and
                evidence["inferior_ridge"] > .004 and
                evidence["conchal_hollow"] > .003 and
                evidence["superior_ridge"] > .002 and
                evidence.get("surface_offset", 0.) < .01)


def predict(mesh, model, *, prepared=None):
    """Localize in an intrinsic frame and return all geometry in scanner coordinates.

    An optional v3 scanner-space preparation remains accepted for compatibility.
    Sampling and pose generation must use the canonically ordered mesh here.
    """
    from .automation import Suggestion
    from .input_frame import canonicalize_mesh

    try:
        canonical, frame = canonicalize_mesh(mesh)
    except GeometryError as exc:
        return Suggestion({}, str(exc), model["atlas_id"])
    result = _predict_canonical(canonical, model)
    return frame.restore_suggestion(result)


def _corroborate_obscured(mesh, pose, anchors, context, contexts, visible, hidden):
    from .context_targets import recover_visible_notches
    from .head_registration import fit_regions
    from .view_consensus import recover_observed

    candidates = recover_visible_notches(mesh, pose, anchors, hidden)
    if not candidates:
        return {}

    def measure_other(other):
        alignment, areas, _ = fit_regions(mesh, other)
        local_anchors = dict(other.anchors)
        local_anchors.update({"ear_region_" + side: areas[side] for side in ("left", "right") if side in areas})
        return recover_visible_notches(mesh, alignment, local_anchors, hidden)

    return recover_observed(context, contexts, visible, measure_other, primary_observations=candidates)


def _complete_surface_points(mesh, pose, anchors, context, contexts, points, regions, disputed=()):
    """Fill missing targets and record points needing explicit operator review."""
    from .auricular_review import reviewed_ear
    from .regional_estimates import propose_missing
    from .render_face import RenderFaceCandidate
    from .surface_visibility import obscured_ear_points

    obscured = obscured_ear_points(mesh, pose, points)
    review_ears = set(obscured) | set(disputed)
    visible = {name: point for name, point in points.items() if name not in obscured}
    if obscured:
        hidden = {name: points[name] for name in obscured}
        recovered = _corroborate_obscured(mesh, pose, anchors, context, contexts, visible, hidden)
        for name in obscured_ear_points(mesh, pose, recovered):
            del recovered[name]
        visible.update(recovered)
        points.update(recovered)
        for name in recovered:
            del obscured[name]
    estimates = {}
    if len(points) < len(LANDMARKS) or obscured:
        fitted = RenderFaceCandidate(pose, anchors, context.score, context.evidence)
        estimates, _ = propose_missing(
            mesh, fitted, localized=visible, matched_ears=regions,
            hidden_measured={name: points[name] for name in obscured})
        hidden_estimates = obscured_ear_points(mesh, pose, estimates)
        for key in obscured.keys() & estimates.keys():
            if key in hidden_estimates:
                del estimates[key]
            else:
                del obscured[key]
        obscured.update(hidden_estimates)
        points.update(estimates)
    review_ears.update(estimates)
    for name, side, region in (("TrL", 1, "left"), ("TrR", -1, "right")):
        if name not in review_ears or name not in points:
            continue
        previous = points[name]
        candidate = reviewed_ear(mesh, pose, side, previous, regions.get(region))
        if candidate is None:
            del points[name]
            estimates.pop(name, None)
        else:
            points[name] = estimates[name] = candidate
            if not np.array_equal(candidate, previous):
                obscured.pop(name, None)
    return estimates, obscured


def _predict_canonical(mesh, model):
    from .ear_support import review_ear_support
    from .atlas_pose import pose_candidates, _cap_directions
    from .auricular_attachment import refine_auricular_attachment
    from .automation import Suggestion
    from .face_context import find_face_context
    from .head_registration import fit_regions
    from .render_face import detect_face, recover_face
    from .view_consensus import recover_observed

    version = model["atlas_id"]
    try:
        original = pose_candidates(mesh)
        if not original:
            raise GeometryError("Не удалось определить ориентацию скана.")
        normalized = (mesh.vertices - original[0].origin) / original[0].scale
        caps = _cap_directions(normalized, mesh.faces)
        poses = original
        if len(caps) == 1:
            poses = [p for p in original if p.axes[:, 2] @ caps[0] > .57] or original
        contexts = detect_face(mesh, poses)
        if not contexts and len(poses) > 8:
            contexts = detect_face(mesh, poses[8:], max_poses=16)
        if not contexts:
            contexts = find_face_context(mesh, poses)
        registered = _register_face(mesh, contexts)
        if registered is None:
            contexts = recover_face(mesh, original, exhaustive=bool(contexts))
            registered = _register_face(mesh, contexts)
        if registered is None:
            raise GeometryError("Не удалось однозначно найти лицо. Проверьте ориентацию и поставьте ориентиры вручную.")
        context, pose, regions = registered
        sample = surface_sample(mesh)
        points, anchors, disputed = _observed_targets(mesh, model, sample, context, pose, regions)

        def localize_view(other):
            alignment, areas, _ = fit_regions(mesh, other)
            other_points, _, other_disputed = _observed_targets(mesh, model, sample, other, alignment, areas)
            return {key: point for key, point in other_points.items() if key not in other_disputed}

        if len(points) < len(LANDMARKS):
            points.update(recover_observed(context, contexts, points, localize_view))
        estimates, obscured = _complete_surface_points(
            mesh, pose, anchors, context, contexts, points, regions, disputed)
        # Estimates and conflicted/occluded points use the multiview recovery.
        # The independent lateral fold search checks the remaining registered ears.
        for key, side in (("TrL", 1), ("TrR", -1)):
            if key in points and key not in estimates and key not in obscured and key not in disputed:
                alternative = refine_auricular_attachment(mesh, pose, points[key], side)
                if alternative is not None:
                    points[key] = alternative
                    disputed.add(key)
        disputed.intersection_update(points)
        review_estimates = tuple(k for k in LANDMARKS if k in points and
                                 (k in estimates or k in obscured or k in disputed))
        frame = dict(zip(("left", "anterior", "superior"), pose.axes.T.tolist()))
        frame["origin"] = pose.origin.tolist()
        reason = ("Глаза, нос и рот найдены на нескольких видах." if "mouth_left" in context.anchors else
                  "Ориентация определена по носу, глазницам и лбу.")
        if estimates:
            reason += " Проверьте точки, оценённые по форме: " + ", ".join(estimates) + "."
        if disputed:
            reason += " Методы определения расходятся для " + ", ".join(sorted(disputed)) + ". Уточните точку вручную."
        if obscured:
            reason += (" Другая складка уха закрывает " + ", ".join(obscured)
                       + " на нескольких ракурсах. Уточните верхний край козелка вручную.")
        missing = [k for k in LANDMARKS if k not in points]
        if missing:
            reason += " Недостаточно рельефа для " + ", ".join(missing) + ". Поставьте их вручную."
        elif not review_estimates:
            reason += " Проверьте впадину переносицы и верхний край обоих козелков."
        result = Suggestion(points, reason, version, frame, context.anchors, estimated=review_estimates)
        return review_ear_support(mesh, result, pose_scale=pose.scale)
    except GeometryError as exc:
        return Suggestion({}, str(exc), version)
