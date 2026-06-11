"""5단 비교 시각화 — Zero-DCE++ 전/후, Real-ESRGAN 전/후 한눈에 보기
   각 칸은 다음과 같이 구성:
       [1] Original           : 원본 + YOLO 탐지
       [2] Dark (before DCE)  : 어둡게 만든 입력 + YOLO 탐지 (보정 X)
       [3] DCE (after DCE)    : [2] 에 Zero-DCE++ 적용 후 + YOLO 탐지
       [4] Small (before SR)  : 작게 만든 입력 + YOLO 탐지 (SR X)
       [5] ESRGAN (after SR)  : [4] 에 Real-ESRGAN 적용 후 + YOLO 탐지

   각 칸 상단에 탐지 개수와 평균 신뢰도가 표시되어
   "전/후" 향상이 정량으로 보입니다.

   사용 예:
       python tools/compare_pipeline.py --inputs sample.jpg sample2.jpg sample3.jpg
       python tools/compare_pipeline.py --inputs sample.jpg --out compare_sample.jpg
"""
import argparse
import os
import sys
import cv2
import numpy as np
import torch

# 루트 경로 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.detection_service import DetectionService
from services.enhancer_service import LowLightEnhancerService
from services.sr_service import SuperResolutionService


CELL_W, CELL_H = 480, 360
HEADER_H = 56

COLOR_HARDHAT = (0, 200, 0)
COLOR_NOHARDHAT = (0, 0, 255)
COLOR_OTHER = (0, 165, 255)


def _color(class_name: str):
    n = class_name.lower().replace("-", "").replace("_", "")
    if "nohardhat" in n or "nohelmet" in n:
        return COLOR_NOHARDHAT
    if "hardhat" in n or "helmet" in n:
        return COLOR_HARDHAT
    return COLOR_OTHER


def draw_detections(image, dets):
    out = image.copy()
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        c = _color(d.class_name)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        label = f"{d.class_name} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)),
                      (x1 + tw + 4, max(th + 4, y1)), c, -1)
        cv2.putText(out, label, (x1 + 2, max(th + 2, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return out


def fit_cell(image, w=CELL_W, h=CELL_H):
    ih, iw = image.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(iw * s), int(ih * s)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 30, dtype=np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def make_header(title: str, n_det: int, mean_conf: float, sub: str = "",
                w=CELL_W, h=HEADER_H):
    bar = np.full((h, w, 3), 18, dtype=np.uint8)
    cv2.putText(bar, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2)
    metric = f"n_det={n_det}   mean_conf={mean_conf:.3f}"
    cv2.putText(bar, metric, (12, 44), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (180, 220, 255), 1)
    if sub:
        (tw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(bar, sub, (w - tw - 12, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
    return bar


def make_cell(title: str, image, dets, sub: str = ""):
    confs = [d.score for d in dets]
    mc = float(np.mean(confs)) if confs else 0.0
    body = fit_cell(draw_detections(image, dets))
    head = make_header(title, len(dets), mc, sub)
    return np.vstack([head, body])


def build_row(path: str, detector: DetectionService,
              enhancer: LowLightEnhancerService,
              sr: SuperResolutionService,
              dark_factor: float = 0.25,
              small_factor: float = 3):
    img = cv2.imread(path)
    if img is None:
        return None

    # [1] Original
    base_dets = detector.infer(img)
    cell_orig = make_cell("[1] Original", img, base_dets, sub=os.path.basename(path))

    # [2] Dark (before DCE)
    dark = (img.astype(np.float32) * dark_factor).clip(0, 255).astype(np.uint8)
    dark_dets = detector.infer(dark)
    cell_dark = make_cell("[2] Low-light (before DCE)", dark, dark_dets,
                          sub=f"x{dark_factor}")

    # [3] DCE
    dced = enhancer.enhance(dark)
    dce_dets = detector.infer(dced)
    cell_dce = make_cell("[3] Zero-DCE++ (after)", dced, dce_dets,
                         sub="enhanced")

    # [4] Small (before SR)
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // small_factor, h // small_factor),
                       interpolation=cv2.INTER_AREA)
    small_dets = detector.infer(small)
    cell_small = make_cell("[4] Low-res (before SR)", small, small_dets,
                           sub=f"1/{small_factor}")

    # [5] Real-ESRGAN
    upscaled = sr.upscale(small)
    # 동일한 가시 크기로 보여주기 위해 원래 크기로 다운샘플
    upshown = cv2.resize(upscaled, (w, h), interpolation=cv2.INTER_AREA)
    sr_dets = detector.infer(upshown)
    sr_tag = "Real-ESRGAN" if sr.upsampler is not None else "bicubic (fallback)"
    cell_sr = make_cell(f"[5] {sr_tag} (after)", upshown, sr_dets, sub="upscaled")

    return np.hstack([cell_orig, cell_dark, cell_dce, cell_small, cell_sr])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="비교할 이미지들")
    ap.add_argument("--out", default="compare_pipeline.jpg",
                    help="결과 저장 경로 (입력이 여러 장이면 한 장에 세로로 합침)")
    ap.add_argument("--dark", type=float, default=0.25, help="저조도 강도 (작을수록 어두움)")
    ap.add_argument("--small", type=int, default=3, help="축소 배수")
    args = ap.parse_args()

    detector = DetectionService()
    enhancer = LowLightEnhancerService()
    sr = SuperResolutionService()
    print(f"[info] SR backend: {'Real-ESRGAN' if sr.upsampler else 'bicubic fallback'}")

    rows = []
    for path in args.inputs:
        if not os.path.exists(path):
            print(f"[skip] not found: {path}")
            continue
        print(f"[run] {path}")
        with torch.no_grad():
            row = build_row(path, detector, enhancer, sr,
                            dark_factor=args.dark, small_factor=args.small)
        if row is not None:
            rows.append(row)

    if not rows:
        print("처리된 이미지가 없습니다.")
        return

    grid = np.vstack(rows)
    cv2.imwrite(args.out, grid)
    print(f"[saved] {args.out}  ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    main()
