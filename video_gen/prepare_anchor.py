from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
TARGET_W, TARGET_H = 720, 1280


def fit_720x1280(img):
    h, w = img.shape[:2]
    scale = max(TARGET_W / w, TARGET_H / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    x0 = (nw - TARGET_W) // 2
    y0 = (nh - TARGET_H) // 2
    return resized[y0:y0 + TARGET_H, x0:x0 + TARGET_W]


def main():
    src = ROOT / "scratch" / "real_host_open.png"
    dst = ROOT / "video_gen" / "anchor_open.png"
    img = cv2.imread(str(src))
    if img is None:
        raise RuntimeError(f"Cannot read {src}")
    out = fit_720x1280(img)
    cv2.imwrite(str(dst), out)
    print(f"Saved {dst}: {out.shape[1]}x{out.shape[0]}")


if __name__ == "__main__":
    main()
