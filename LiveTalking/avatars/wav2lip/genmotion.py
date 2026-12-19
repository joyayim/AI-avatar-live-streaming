"""Import a short, full-frame motion clip as a Wav2Lip expression bank.

The clip must show the same avatar, camera, framing, lighting, and outfit as the
base avatar. Wav2Lip will then animate the mouth over each original full frame,
preserving the recorded head, shoulder, and hand movement.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avatars.wav2lip.genavatar import generate_avatar  # noqa: E402


SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SAFE_ACTION = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="把短动作视频导入现有形象的动作表情库（不覆盖已有动作）"
    )
    parser.add_argument("--video", required=True, type=Path, help="已获授权的动作视频")
    parser.add_argument("--avatar-id", required=True, help="data/avatars 下的形象 ID")
    parser.add_argument(
        "--action", required=True,
        help="动作库名称，例如 wave、happy、curious、heart、wink 或 shy",
    )
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--face-det-batch-size", type=int, default=4)
    parser.add_argument("--fps", type=int, default=25, help="匹配舞台输出帧率（默认 25）")
    parser.add_argument("--playback", choices=("forward", "once", "mirror"), default="forward",
                        help="连续动作默认正向播放；once 播放一次后保持最后一帧")
    parser.add_argument("--shared-rest-pose", action="store_true",
                        help="素材首尾与待机姿势相同；切换前先完成手势")
    parser.add_argument(
        "--replace", action="store_true",
        help="动作库已存在时，在新素材校验成功后替换它",
    )
    parser.add_argument(
        "--pads", nargs=4, type=int, default=[0, 10, 0, 0],
        metavar=("TOP", "BOTTOM", "LEFT", "RIGHT"),
    )
    args = parser.parse_args()

    if not SAFE_ID.fullmatch(args.avatar_id):
        parser.error("avatar-id 只能包含英文字母、数字、下划线和连字符")
    if not SAFE_ACTION.fullmatch(args.action):
        parser.error("action 必须以小写字母开头，且只包含小写字母、数字、下划线和连字符")
    video = args.video.expanduser().resolve()
    if not video.is_file():
        parser.error(f"找不到动作视频：{video}")
    if args.img_size < 96 or args.img_size > 512:
        parser.error("img-size 应在 96 到 512 之间；本项目 256 权重建议使用 256")
    if not 1 <= args.fps <= 60:
        parser.error("fps 应在 1 到 60 之间")

    avatar_dir = ROOT / "data" / "avatars" / args.avatar_id
    for required in ("coords.pkl", "full_imgs", "face_imgs"):
        if not (avatar_dir / required).exists():
            parser.error(f"基础形象不完整，缺少 {avatar_dir / required}")

    expressions_dir = avatar_dir / "expressions"
    destination = expressions_dir / args.action
    if destination.exists() and not args.replace:
        parser.error(f"动作库已存在，不会覆盖：{destination}")

    expressions_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{args.action}-import-", dir=expressions_dir) as staging:
        # Normalize time before extracting frames; video2imgs otherwise ignores
        # the source frame rate and makes 30/60 fps gestures run in slow motion.
        import av
        import cv2

        normalized = Path(staging) / "normalized.mp4"
        with av.open(str(video)) as source:
            stream = source.streams.video[0]
            if not stream.average_rate:
                parser.error("无法读取视频帧率")
            source_fps = float(stream.average_rate)
            writer = None
            source_index = 0
            output_index = 0
            try:
                for decoded in source.decode(stream):
                    image = decoded.to_ndarray(format="bgr24")
                    if writer is None:
                        height, width = image.shape[:2]
                        writer = cv2.VideoWriter(str(normalized), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
                        if not writer.isOpened():
                            raise RuntimeError("无法创建帧率归一化视频")
                    while output_index / args.fps < (source_index + 1) / source_fps:
                        writer.write(image)
                        output_index += 1
                    source_index += 1
            finally:
                if writer is not None:
                    writer.release()
        generate_avatar(
            video_path=str(normalized),
            avatar_id=args.action,
            save_path=staging,
            img_size=args.img_size,
            pads=args.pads,
            face_det_batch_size=args.face_det_batch_size,
        )
        staged = Path(staging) / args.action
        frame_count = len(list((staged / "full_imgs").glob("*.png")))
        if frame_count < 2 or not (staged / "coords.pkl").is_file():
            parser.error(f"动作库生成不完整，请检查视频与人脸检测结果：{staged}")
        (staged / "motion.json").write_text(json.dumps({
            "version": 1, "source_kind": "video", "fps": args.fps,
            "frames": frame_count, "playback": args.playback,
            "complete_before_switch": args.shared_rest_pose,
            "shared_rest_pose": args.shared_rest_pose,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        backup = Path(staging) / "previous"
        if destination.exists():
            destination.rename(backup)
        try:
            staged.rename(destination)
        except Exception:
            if backup.exists():
                backup.rename(destination)
            raise

    print(f"动作库已生成：{destination}（{frame_count} 帧）")
    print("请重启 LiveTalking 后用相应弹幕测试；动作帧在说话时会保留身体动作并同步口型。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
