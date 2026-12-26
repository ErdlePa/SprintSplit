#!/usr/bin/env python3
"""Generates the synthetic fixture `synthetic-sprint` (detections.json, metadata.json).

A sprinter runs rightward through a side view at 120 fps while a smaller coach stands still.
The detections contain what the pipeline has to clean up: keypoint noise, uncertain ankles,
a short gap without the sprinter, a few frames with swapped body sides and two frames in
which pose detection failed.

Deterministic (fixed seed). Writes next to this script: `python3 tests/fixtures/unit/synthetic-sprint/generate.py`.
After changing it, rewrite the expected values: `UPDATE_GOLDEN=1 uv run pytest tests/golden`.
"""

import json
import math
import random
from pathlib import Path

HERE = Path(__file__).parent

FRAME_RATE = 120.0
FRAME_COUNT = 180
WIDTH, HEIGHT = 1920, 1080
# Stride frequency (one cycle = left and right step).
STRIDE_HZ = 2.2
GAP = range(70, 76)  # 0.05 s without the sprinter
SWAPPED = range(110, 113)  # left and right labels exchanged
FAILED = {30, 150}  # pose detection failed: no detections at all
STEP = 1 / (2 * STRIDE_HZ)  # seconds from one touchdown to the other foot's
CONTACT = 0.15  # seconds a foot stands on the ground
FIRST_TOUCHDOWN = 0.1  # of the left foot
GROUND = 100.0  # height of a standing ankle
THIGH, SHANK = 190.0, 185.0

rng = random.Random(20261204)


def rotate(angle_deg, length):
    """Offset of a segment `length` long, `angle_deg` from straight down, forward = +x."""
    a = math.radians(angle_deg)
    return (length * math.sin(a), -length * math.cos(a))


def add(p, d):
    return (p[0] + d[0], p[1] + d[1])


def ankle_at(t, delay):
    """A standing foot stays where it landed, below the hip in mid contact; a swinging one follows an arc to
    its next footprint. `delay`: seconds the foot's touchdowns come after the left foot's."""
    k = math.floor((t - FIRST_TOUCHDOWN - delay) / (2 * STEP))
    down = FIRST_TOUCHDOWN + delay + k * 2 * STEP
    x = 300 + 850 * (down + CONTACT / 2)
    if t - down <= CONTACT:
        return (x, GROUND)
    u = (t - down - CONTACT) / (2 * STEP - CONTACT)
    return (x + 850 * 2 * STEP * u, GROUND + 120 * math.sin(math.pi * u))


def knee_at(hip, ankle):
    """The knee from hip and ankle (thigh and shank of fixed length), pointing forward."""
    dx, dy = ankle[0] - hip[0], ankle[1] - hip[1]
    d = min(math.hypot(dx, dy), THIGH + SHANK - 0.1)
    bend = math.acos((THIGH**2 + d * d - SHANK**2) / (2 * THIGH * d))
    angle = math.atan2(dy, dx) + bend
    return (hip[0] + THIGH * math.cos(angle), hip[1] + THIGH * math.sin(angle))


def sprinter(t, frame):
    phase = 2 * math.pi * STRIDE_HZ * t
    hip = (300 + 850 * t, 450 + 8 * math.sin(2 * phase))
    joints = {"root": hip}
    for side, offset in (("left", 0.0), ("right", math.pi)):
        p = phase + offset
        ankle = ankle_at(t, 0.0 if side == "left" else STEP)
        knee = knee_at(hip, ankle)
        joints[side + "Hip"] = add(hip, (-4 if side == "left" else 4, 0))
        joints[side + "Knee"] = knee
        joints[side + "Ankle"] = ankle
        arm = -45 * math.sin(p)
        shoulder_offset = (-6 if side == "left" else 6, 0)
        joints[side + "Shoulder"] = shoulder_offset  # resolved below
        joints[side + "Elbow"] = arm
    lean = math.radians(12)
    neck = add(hip, (270 * math.sin(lean), 270 * math.cos(lean)))
    joints["neck"] = neck
    for side in ("left", "right"):
        shoulder = add(neck, add(joints[side + "Shoulder"], (-4, -12)))
        arm = joints[side + "Elbow"]
        elbow = add(shoulder, rotate(arm, 140))
        wrist = add(elbow, rotate(arm + 80, 120))
        joints[side + "Shoulder"] = shoulder
        joints[side + "Elbow"] = elbow
        joints[side + "Wrist"] = wrist
    nose = add(neck, (35, 55))
    joints["nose"] = nose
    joints["leftEye"] = add(nose, (-8, 10))
    joints["rightEye"] = add(nose, (-2, 12))
    joints["leftEar"] = add(nose, (-30, 4))
    joints["rightEar"] = add(nose, (-24, 6))

    keypoints = {}
    for name, (x, y) in joints.items():
        confidence = rng.uniform(0.6, 0.95)
        # The far-side ankle is often uncertain; below 0.3 the pipeline discards it.
        if name.endswith("Ankle") and rng.random() < 0.12:
            confidence = rng.uniform(0.1, 0.29)
        keypoints[name] = (x + rng.gauss(0, 1.5), y + rng.gauss(0, 1.5), confidence)
    if frame in SWAPPED:
        keypoints = {swap_side(name): value for name, value in keypoints.items()}
    return keypoints


def swap_side(name):
    if name.startswith("left"):
        return "right" + name[4:]
    if name.startswith("right"):
        return "left" + name[5:]
    return name


def coach(frame):
    """Stands still at the right edge, about 70 % of the sprinter's size."""
    hip = (1750, 330)
    offsets = {
        "root": (0, 0), "leftHip": (-3, 0), "rightHip": (3, 0),
        "leftKnee": (-4, -130), "rightKnee": (6, -130),
        "leftAnkle": (-6, -260), "rightAnkle": (8, -260),
        "neck": (2, 190), "leftShoulder": (-10, 180), "rightShoulder": (12, 180),
        "nose": (6, 230),
    }
    return {
        name: (hip[0] + dx + rng.gauss(0, 1), hip[1] + dy + rng.gauss(0, 1), rng.uniform(0.7, 0.9))
        for name, (dx, dy) in offsets.items()
    }


def candidate(keypoints):
    return {
        "joints": {
            name: {
                "position": {"x": round(x, 2), "y": round(y, 2)},
                "confidence": round(c, 3),
                "isInterpolated": False,
            }
            for name, (x, y, c) in sorted(keypoints.items())
        }
    }


def main():
    times, detections = [], []
    for frame in range(FRAME_COUNT):
        t = frame / FRAME_RATE
        times.append(round(t, 6))
        people = []
        if frame not in FAILED:
            if frame not in GAP:
                people.append(candidate(sprinter(t, frame)))
            people.append(candidate(coach(frame)))
            # The detector's order is arbitrary.
            if frame % 3 == 0:
                people.reverse()
        detections.append(people)

    payload = {
        "times": times,
        "detections": detections,
        "frameRate": FRAME_RATE,
        "imageWidth": float(WIDTH),
        "imageHeight": float(HEIGHT),
        "failedFrames": len(FAILED),
    }
    with open(HERE / "detections.json", "w") as f:
        json.dump({"schemaVersion": 1, "payload": payload}, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")

    metadata = {
        "formatVersion": 1,
        "pipelineVersion": 2,
        "video": {
            "nominalFrameRate": FRAME_RATE,
            "width": WIDTH,
            "height": HEIGHT,
            "duration": FRAME_COUNT / FRAME_RATE,
        },
        "slowMotionFactor": 1,
        "exportedAt": "2026-12-04T00:00:00Z",
    }
    with open(HERE / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
