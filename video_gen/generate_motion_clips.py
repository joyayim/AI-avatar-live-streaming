"""Generate matched local video banks using the already installed MLX model."""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMON = (
    "A photorealistic webcam livestream of the same woman seated behind her desk. "
    "Locked-off camera, consistent face identity, same hairstyle and cream knitted cardigan, "
    "unchanged room and lighting. Small, slow, anatomically natural movements and natural blinking. "
)
REST = (
    " A single continuous take. She starts and ends with both hands resting in her lap, "
    "facing the camera in the exact same relaxed pose as the first frame."
)
ACTIONS = {
    "happy": (73, "She gives a warm closed-mouth smile, her cheeks lift and her eyes softly narrow. "
                   "She gently tilts her head and makes a small cheerful nod, then returns to a relaxed smile. "
                   "Her hands stay in her lap. She is listening silently."),
    "curious": (81, "She briefly glances down at the screen just below the camera, gently inclines her head "
                     "a little as if reading an interesting comment, raises her eyebrows slightly and looks back "
                     "into the camera. Her lips stay softly closed and her hands stay in her lap."),
    "shy": (67, "She smiles shyly with her lips closed, glances slightly aside, slowly raises her right hand "
                 "and tucks a loose strand of hair behind her right ear with relaxed natural fingers, "
                 "then lowers her hand to her lap and looks back into the camera. Small gentle movements."),
    "heart": (84, "She smiles warmly with her lips closed, slowly raises her right hand to chest height, "
                   "gently rests her relaxed open hand over her heart for a moment in gratitude, "
                   "then lowers her hand back into her lap. Her wrist and fingers move naturally."),
    "wink": (93, "She gives a small playful smile with her lips closed, briefly closes her right eye in one "
                  "natural wink while keeping her left eye open, then relaxes both eyes and smiles softly. "
                  "A slight natural head tilt. Her hands stay in her lap."),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", nargs="+", choices=tuple(ACTIONS))
    args = parser.parse_args()
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONPATH=str(HERE / "mlx-video-src"))
    for action in args.actions:
        destination = HERE / "clips" / f"{action}.mp4"
        if destination.exists():
            print(f"Keeping existing clip: {destination.name}", flush=True)
            continue
        seed, prompt = ACTIONS[action]
        log = HERE / "clips" / f"{action}-generation.log"
        print(f"Generating {action}; log: {log}", flush=True)
        with log.open("w") as output:
            subprocess.run([
                str(HERE / ".venv" / "bin" / "python"), "-u", "generate_flf2v.py",
                "--model-dir", ".", "--image", str(HERE / "anchor_open.png"),
                "--last-image", str(HERE / "anchor_open.png"),
                "--prompt", COMMON + prompt + REST,
                "--width", "512", "--height", "896", "--num-frames", "121",
                "--seed", str(seed), "--output-path", str(destination),
            ], cwd=HERE / "Wan-Fun-5B-mlx", env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
        print(f"Generated {action}", flush=True)


if __name__ == "__main__":
    main()
