"""Build an avatar from continuous video; preserve its head, body and hand frames.

Each clip should start and end in the same resting pose. No photo morphing,
limb translation, background inpainting or artificial breathing is applied.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "LiveTalking"))


def read_clip(path, output_fps=25):
    cap = cv2.VideoCapture(str(path))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"Cannot read video / frame rate: {path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = max(720 / w, 1280 / h)
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC)
        h, w = frame.shape[:2]
        frames.append(frame[(h - 1280) // 2:(h - 1280) // 2 + 1280,
                            (w - 720) // 2:(w - 720) // 2 + 720])
    cap.release()
    if len(frames) < 25:
        raise ValueError(f"Motion clip must contain at least 25 frames: {path}")
    # Resample time only: use original video frames, without synthesizing poses.
    count = max(2, round(len(frames) * output_fps / source_fps))
    indices = np.minimum(np.rint(np.arange(count) * source_fps / output_fps).astype(int), len(frames) - 1)
    return [frames[i] for i in indices], source_fps


def write_bank(frames, path, detector, source, source_fps, action):
    full_dir, face_dir = path / "full_imgs", path / "face_imgs"
    full_dir.mkdir(parents=True)
    face_dir.mkdir()
    samples = sorted(set(range(0, len(frames), 3)) | {len(frames) - 1})
    # Only the head crop enters the detector; original full video stays intact.
    x0, y0, x1, y1 = 150, 220, 570, 670
    detections = []
    for start in range(0, len(samples), 8):
        crops = np.array([frames[i][y0:y1, x0:x1] for i in samples[start:start + 8]])
        detections.extend(detector.get_detections_for_batch(crops))
    if any(box is None for box in detections):
        raise ValueError(f"Face missing in {action}; review the source video before importing")
    boxes = np.array(detections, dtype=np.float32) + np.array([x0, y0, x0, y0])
    boxes[:, 3] += 10
    boxes = np.column_stack([np.interp(np.arange(len(frames)), samples, boxes[:, col]) for col in range(4)])
    # Symmetric smoothing avoids the previous detector's forward look-ahead drift.
    boxes = np.column_stack([np.convolve(np.pad(boxes[:, col], (2, 2), mode="edge"),
                                         np.ones(5) / 5, mode="valid") for col in range(4)])
    coords = []
    for i, (frame, box) in enumerate(zip(frames, boxes)):
        xa, ya, xb, yb = np.rint(box).astype(int)
        xa, xb = max(0, xa), min(720, xb)
        ya, yb = max(0, ya), min(1280, yb)
        if xb - xa < 40 or yb - ya < 40:
            raise ValueError(f"Invalid face bounds in {action}, frame {i}")
        face = cv2.resize(frame[ya:yb, xa:xb], (256, 256), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(full_dir / f"{i:08d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 97]):
            raise OSError("Cannot write full frame")
        if not cv2.imwrite(str(face_dir / f"{i:08d}.png"), face):
            raise OSError("Cannot write face frame")
        coords.append((ya, yb, xa, xb))
    with (path / "coords.pkl").open("wb") as f:
        pickle.dump(coords, f)
    manifest = {
        "version": 1, "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_kind": "generated_video", "source_fps": source_fps, "fps": 25,
        "frames": len(frames), "playback": "forward" if action in {"neutral", "talk"} else "once",
        "complete_before_switch": action != "neutral", "shared_rest_pose": True,
        "silence_lips": action != "neutral",
    }
    (path / "motion.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"{action}: {len(frames)} frames, original continuous video motion", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avatar-id", default="real_room_video_v1")
    parser.add_argument("--clip", action="append", required=True, metavar="ACTION=VIDEO")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.avatar_id):
        parser.error("Invalid avatar ID")
    clips = {}
    for spec in args.clip:
        action, sep, source = spec.partition("=")
        if not sep or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", action) or action in clips:
            parser.error("Each clip must have a distinct ACTION=VIDEO name")
        clips[action] = Path(source).resolve()
    if "neutral" not in clips:
        parser.error("A neutral clip is required")
    avatars = ROOT / "LiveTalking" / "data" / "avatars"
    destination = avatars / args.avatar_id
    if destination.exists():
        parser.error(f"Will not overwrite existing avatar: {destination}")
    from avatars.wav2lip import face_detection

    detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device="cpu")
    with tempfile.TemporaryDirectory(prefix=".video-build-", dir=avatars) as staging:
        avatar = Path(staging) / args.avatar_id
        for action, source in clips.items():
            frames, source_fps = read_clip(source)
            bank = avatar if action == "neutral" else avatar / "expressions" / action
            write_bank(frames, bank, detector, source, source_fps, action)
            if action == "neutral":
                cv2.imwrite(str(avatar / "thumbnail.jpg"), cv2.resize(frames[0], (256, 455)))
        avatar.rename(destination)
    print(f"Ready: {destination}", flush=True)


if __name__ == "__main__":
    main()
