"""결과 이미지들을 그리드로 합쳐 한 장으로 만듦 (발표용)
   사용 예:
       python tools/make_grid.py
       python tools/make_grid.py --cols 3 --out demo_grid.jpg
"""
import argparse
import os
import cv2
import numpy as np


COLUMNS = ["", "_dark", "_small"]              # 가로 (원본 / 저조도 / 저해상도)
ROWS = ["sample", "sample2", "sample3"]        # 세로 (이미지별)


def load(path: str, size=(480, 360)):
    img = cv2.imread(path) if os.path.exists(path) else None
    if img is None:
        img = np.full((size[1], size[0], 3), 60, dtype=np.uint8)
        cv2.putText(img, "missing", (20, size[1] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
        return img
    return cv2.resize(img, size)


def label(img, text, color=(255, 255, 255)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    return out


def main(out: str, cell_w: int, cell_h: int):
    rows = []
    for row_name in ROWS:
        cells = []
        for col_suffix in COLUMNS:
            path = f"output_{row_name}{col_suffix}.jpg"
            img = load(path, (cell_w, cell_h))
            tag = {"": "original", "_dark": "low-light (Zero-DCE++)",
                   "_small": "low-res (Real-ESRGAN)"}[col_suffix]
            img = label(img, f"{row_name}{col_suffix}  |  {tag}")
            cells.append(img)
        rows.append(np.hstack(cells))
    grid = np.vstack(rows)
    cv2.imwrite(out, grid)
    print(f"saved: {out}  ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="demo_grid.jpg")
    p.add_argument("--w", type=int, default=480)
    p.add_argument("--h", type=int, default=360)
    a = p.parse_args()
    main(a.out, a.w, a.h)
