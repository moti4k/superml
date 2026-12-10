"""Render reproducible, non-physical clip fixtures for occupancy benchmarks."""

import numpy as np


def scene(shape, stress, rng):
    y, x = np.indices(shape)
    pattern = 108 + 15 * np.sin(y / 11) + 10 * np.cos(x / 8) + 4 * (x % 9 == 0)
    # Session-level shifts and texture are shared across clips.
    for axis, offset in enumerate(rng.integers(-2, 3, size=2)):
        pattern = np.roll(pattern, int(offset), axis=axis)
    return pattern + rng.normal(0, 4 if stress else 2.5, size=shape) + rng.uniform(-12, 12)


def render_clip(background, occupied, condition, settings, stress, rng):
    count = settings["frames_per_clip"]
    top, bottom, left, right = settings["roi"]
    image = background[None, :, :] + rng.normal(0, 3.2 if stress else 2, size=(count, *background.shape))
    image += rng.uniform(-8, 8)
    valid = np.ones(count, dtype=bool)
    truth_frames = np.zeros(count, dtype=bool)
    known_view = True

    if condition in {"lighting", "mixed"}:
        # Keep the distribution independent of the occupancy label.
        step = rng.choice((-1, 1)) * rng.uniform(35 if stress else 22, 65 if stress else 48)
        start = int(rng.integers(0, 5))
        image[start:] += step + rng.normal(0, 2, size=(count - start, 1, 1))
    if condition in {"transient", "mixed"}:
        start = int(rng.integers(0, count - 2))
        duration = int(rng.integers(1, 4))
        noise = rng.choice((0., -50., 50.), size=(bottom - top, right - left), p=(.77, .115, .115))
        image[start:start + duration, top:bottom, left:right] += noise
    if condition in {"frame_loss", "mixed"}:
        drop = int(rng.integers(3, 7 if stress else 6))
        valid[rng.choice(count, drop, replace=False)] = False
    if condition == "invalid":
        if rng.random() < .5:
            known_view = False
        else:
            valid[:] = False
            valid[rng.choice(count, settings["min_usable_frames"] - 2, replace=False)] = True
    if occupied:
        duration = int(rng.integers(3, 5) if condition == "short" else rng.integers(6, 12))
        start = int(rng.integers(1, count - duration + 1))
        truth_frames[start:start + duration] = True
        height, width = rng.integers(5, 11, size=2)
        y = int(rng.integers(top, bottom - height))
        x = int(rng.integers(left + 1, right - width - 1))
        contrast = rng.choice((-1, 1)) * rng.uniform(23 if stress else 28, 62)
        for offset in range(duration):
            x_step = min(right - width, x + offset // 4)
            image[start + offset, y:y + height, x_step:x_step + width] += contrast
    return np.clip(np.rint(image), 0, 255).astype(np.uint8), valid, known_view, truth_frames


def render_panel(name, panel, settings):
    rng = np.random.default_rng(panel["seed"])
    ids, sessions, conditions = [], [], []
    frames, valid, views, true_clips, true_frames = [], [], [], [], []
    repeats = settings["clips_per_condition"]
    for index in range(panel["sessions"]):
        session = f"{name}-{index:02d}"
        background = scene(tuple(settings["shape"]), panel["stress"], rng)
        for condition in settings["conditions"]:
            labels = rng.permutation(np.arange(repeats) % 2)
            for i, label in enumerate(labels):
                image, mask, known, frame_labels = render_clip(
                    background, label, condition, settings, panel["stress"], rng,
                )
                ids.append(f"{session}-{condition}-{i}")
                sessions.append(session)
                conditions.append(condition)
                frames.append(image)
                valid.append(mask)
                views.append(known)
                true_clips.append(-1 if condition == "invalid" and i == repeats - 1 else label)
                true_frames.append(frame_labels)
    observed = {"ids": np.array(ids), "sessions": np.array(sessions), "conditions": np.array(conditions),
                "frames": np.stack(frames), "valid": np.stack(valid), "view_known": np.array(views)}
    targets = {"ids": np.array(ids), "occupied": np.array(true_clips), "frame_occupied": np.stack(true_frames)}
    return observed, targets
