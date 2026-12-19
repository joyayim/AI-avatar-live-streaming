"""Fetch only the mlx_video Python package sources from GitHub (file by file, with retries)."""
import json
import time
import urllib.request
from pathlib import Path

REPO = "james-see/mlx-video-with-audio"
SHA = "9872c113cef5b550a0a58f1e4a19b24b91a84954"
OUT = Path(__file__).resolve().parent / "mlx-video-src"


def get(url, timeout=30, tries=6):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fetch-mlx-video"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"failed {url}: {last}")


def main():
    tree = json.loads(get(f"https://api.github.com/repos/{REPO}/git/trees/{SHA}?recursive=1"))
    wanted = []
    for node in tree["tree"]:
        p = node["path"]
        if node["type"] != "blob":
            continue
        if p in ("pyproject.toml", "setup.py", "README.md") or (
            p.startswith("mlx_video/") and (p.endswith(".py") or p.endswith(".json") or p.endswith(".txt"))
        ):
            wanted.append(p)
    print(f"{len(wanted)} files to fetch", flush=True)
    for i, p in enumerate(wanted, 1):
        dst = OUT / p
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = get(f"https://raw.githubusercontent.com/{REPO}/{SHA}/{p}")
        dst.write_bytes(data)
        if i % 20 == 0:
            print(f"  {i}/{len(wanted)}", flush=True)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
