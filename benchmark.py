"""정량 평가 벤치마크
   4가지 처리 조건에서 YOLO 추론 결과를 비교:
       (1) Baseline      : 원본 그대로
       (2) Zero-DCE++    : 저조도 보정만
       (3) Real-ESRGAN   : 초해상도만 (전체 프레임 x4 후 원래 크기로 리사이즈)
       (4) Both          : 저조도 + SR

   GT 없이 측정 가능한 지표:
       - 평균 confidence (탐지 신뢰도)
       - 탐지된 객체 수 (recall 프록시)
       - 원본 결과 대비 IoU 매칭률 (일관성)
       - 추론 시간 (FPS 환산)

   사용 예:
       python benchmark.py --inputs sample.jpg sample2.jpg sample3.jpg
       python benchmark.py --dir eval_images
"""
import argparse
import glob
import os
import time
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
import torch

from config import CONFIG
from services.detection_service import DetectionService, Detection
from services.enhancer_service import LowLightEnhancerService
from services.sr_service import SuperResolutionService
from utils.image_quality import quality_report


# ---------- 공통 유틸 ----------

def iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-9)


def match_rate(refs: List[Detection], hyps: List[Detection], thr: float = 0.5) -> float:
    """원본(ref) 박스가 후보(hyp)와 IoU>=thr 로 매칭되는 비율 (= consistency)"""
    if not refs: return 0.0
    matched = 0
    used = set()
    for r in refs:
        best, bi = 0.0, -1
        for i, h in enumerate(hyps):
            if i in used: continue
            v = iou(r.bbox, h.bbox)
            if v > best:
                best, bi = v, i
        if best >= thr:
            matched += 1
            used.add(bi)
    return matched / len(refs)


# ---------- 4가지 조건 ----------

class ConditionalEnhancer(LowLightEnhancerService):
    """벤치마크에서는 조건 무시하고 강제 적용/미적용 가능"""
    def force(self, image, do_enhance: bool):
        if do_enhance:
            return self.enhance(image)
        return image


class WholeFrameSR(SuperResolutionService):
    """벤치마크용 - 저해상도 시뮬레이션:
       원본을 1/scale 로 축소했다가 SR로 복원 → 진짜 SR 효과 측정 가능.
       (bicubic 폴백 시에는 같은 처리가 적용되어 비교 자체가 의미를 가짐)
    """
    def whole(self, image, downscale: int = 4):
        if image.size == 0: return image
        h, w = image.shape[:2]
        small = cv2.resize(image, (max(1, w // downscale), max(1, h // downscale)),
                           interpolation=cv2.INTER_AREA)
        restored = self.upscale(small)
        # SR 결과 크기가 정확히 원본과 일치하지 않을 수 있어 강제 정렬
        if restored.shape[:2] != (h, w):
            restored = cv2.resize(restored, (w, h), interpolation=cv2.INTER_AREA)
        return restored


@dataclass
class CondResult:
    name: str
    n_det: int
    mean_conf: float
    max_conf: float
    consistency: float       # baseline 박스와의 매칭률
    elapsed_ms: float


def run_condition(name: str, image: np.ndarray,
                  detector: DetectionService,
                  baseline_dets: List[Detection] | None) -> CondResult:
    t0 = time.perf_counter()
    dets = detector.infer(image)
    dt = (time.perf_counter() - t0) * 1000
    confs = [d.score for d in dets]
    return CondResult(
        name=name,
        n_det=len(dets),
        mean_conf=float(np.mean(confs)) if confs else 0.0,
        max_conf=float(max(confs)) if confs else 0.0,
        consistency=match_rate(baseline_dets, dets) if baseline_dets is not None else 1.0,
        elapsed_ms=dt,
    )


# ---------- 메인 ----------

def benchmark_one(path: str, det: DetectionService,
                  enh: ConditionalEnhancer, sr: WholeFrameSR) -> List[CondResult]:
    img = cv2.imread(path)
    if img is None:
        print(f"[skip] cannot read {path}")
        return []

    q = quality_report(img)
    print(f"\n[{os.path.basename(path)}]  brightness={q['brightness']:.1f}  "
          f"contrast={q['contrast']:.1f}  noise={q['noise']:.4f}  "
          f"sharpness={q['sharpness']:.1f}")

    # 1) Baseline
    base = run_condition("Baseline", img, det, baseline_dets=None)
    base_dets = det.infer(img)  # consistency 비교의 기준

    # 2) Zero-DCE++ only
    img2 = enh.force(img, True)
    r2 = run_condition("Zero-DCE++", img2, det, base_dets)

    # 3) Real-ESRGAN only
    img3 = sr.whole(img)
    r3 = run_condition("Real-ESRGAN", img3, det, base_dets)
    # 디버그 - SR 결과 시각 검증용 저장
    dbg_name = f"debug_sr_{os.path.splitext(os.path.basename(path))[0]}.jpg"
    cv2.imwrite(dbg_name, img3)

    # 4) Both
    img4 = sr.whole(enh.force(img, True))
    r4 = run_condition("Both", img4, det, base_dets)

    rows = [base, r2, r3, r4]
    return rows


def print_table(image_name: str, rows: List[CondResult]):
    print(f"  {'Condition':<14}{'#Det':>6}{'MeanConf':>10}{'MaxConf':>9}"
          f"{'Consist':>9}{'Time(ms)':>10}")
    for r in rows:
        print(f"  {r.name:<14}{r.n_det:>6}{r.mean_conf:>10.3f}"
              f"{r.max_conf:>9.3f}{r.consistency:>9.3f}{r.elapsed_ms:>10.1f}")


def aggregate_and_save(all_results: dict, out_csv: str):
    import csv
    rows = []
    for img_name, rs in all_results.items():
        for r in rs:
            rows.append([img_name, r.name, r.n_det, f"{r.mean_conf:.4f}",
                         f"{r.max_conf:.4f}", f"{r.consistency:.4f}",
                         f"{r.elapsed_ms:.2f}"])
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "condition", "n_det", "mean_conf",
                    "max_conf", "consistency", "elapsed_ms"])
        w.writerows(rows)
    print(f"\n[saved] {out_csv}")

    # 조건별 평균 (전체 이미지 통합)
    print("\n========== Aggregated (mean over all images) ==========")
    conds = ["Baseline", "Zero-DCE++", "Real-ESRGAN", "Both"]
    print(f"  {'Condition':<14}{'#Det':>6}{'MeanConf':>10}{'MaxConf':>9}"
          f"{'Consist':>9}{'Time(ms)':>10}")
    for c in conds:
        ns, mc, xc, co, tm = [], [], [], [], []
        for rs in all_results.values():
            for r in rs:
                if r.name == c:
                    ns.append(r.n_det); mc.append(r.mean_conf)
                    xc.append(r.max_conf); co.append(r.consistency); tm.append(r.elapsed_ms)
        if not ns: continue
        print(f"  {c:<14}{np.mean(ns):>6.1f}{np.mean(mc):>10.3f}"
              f"{np.mean(xc):>9.3f}{np.mean(co):>9.3f}{np.mean(tm):>10.1f}")

    # 향상폭(%) 출력
    print("\n========== Improvement over Baseline (%) ==========")
    base_mc = np.mean([r.mean_conf for rs in all_results.values()
                       for r in rs if r.name == "Baseline"])
    base_nd = np.mean([r.n_det for rs in all_results.values()
                       for r in rs if r.name == "Baseline"])
    for c in conds[1:]:
        mc = np.mean([r.mean_conf for rs in all_results.values()
                      for r in rs if r.name == c])
        nd = np.mean([r.n_det for rs in all_results.values()
                      for r in rs if r.name == c])
        d_mc = (mc - base_mc) / max(base_mc, 1e-9) * 100
        d_nd = (nd - base_nd) / max(base_nd, 1e-9) * 100
        print(f"  {c:<14}  mean_conf  Δ {d_mc:+6.2f}%   "
              f"n_det Δ {d_nd:+6.2f}%")


def make_bar_chart(all_results: dict, out_png: str):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping chart (pip install matplotlib)")
        return
    conds = ["Baseline", "Zero-DCE++", "Real-ESRGAN", "Both"]
    means = []
    for c in conds:
        v = [r.mean_conf for rs in all_results.values()
             for r in rs if r.name == c]
        means.append(np.mean(v) if v else 0)
    plt.figure(figsize=(7, 4))
    bars = plt.bar(conds, means, color=["#888", "#4C9", "#49C", "#C49"])
    for b, m in zip(bars, means):
        plt.text(b.get_x() + b.get_width() / 2, m + 0.005,
                 f"{m:.3f}", ha="center", fontsize=10)
    plt.ylabel("Mean detection confidence")
    plt.title("Detection confidence by enhancement condition")
    plt.ylim(0, max(means) * 1.2 + 0.05)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140)
    print(f"[saved] {out_png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="*", help="이미지 파일들")
    p.add_argument("--dir", help="이미지가 들어있는 폴더 (jpg/png 자동 수집)")
    p.add_argument("--csv", default="benchmark.csv")
    p.add_argument("--png", default="benchmark.png")
    args = p.parse_args()

    paths = list(args.inputs or [])
    if args.dir:
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            paths.extend(glob.glob(os.path.join(args.dir, ext)))
    paths = sorted(set(paths))
    if not paths:
        # 기본값: 현재 폴더의 sample*.jpg
        paths = sorted(glob.glob("sample*.jpg"))
    if not paths:
        print("이미지를 지정하세요. --inputs 또는 --dir")
        return

    detector = DetectionService()
    enhancer = ConditionalEnhancer()
    sr = WholeFrameSR()
    print(f"[info] SR backend: {'Real-ESRGAN' if sr.upsampler else 'bicubic fallback'}")

    all_results = {}
    for path in paths:
        rows = benchmark_one(path, detector, enhancer, sr)
        if rows:
            print_table(os.path.basename(path), rows)
            all_results[os.path.basename(path)] = rows

    aggregate_and_save(all_results, args.csv)
    make_bar_chart(all_results, args.png)


if __name__ == "__main__":
    with torch.no_grad():
        main()
