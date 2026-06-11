"""GT 라벨이 있는 데이터셋에서 mAP / Precision / Recall 정량 평가
   - 4가지 조건(Baseline, Zero-DCE++, Real-ESRGAN, Both)에 대해
     데이터셋 이미지를 전처리한 사본을 만들고 ultralytics 의 val() 로 mAP 계산.

   사용 예:
       python benchmark_map.py --data hard-hat.yaml
"""
import argparse
import os
import shutil
import yaml
import cv2
from ultralytics import YOLO

from config import CONFIG
from services.enhancer_service import LowLightEnhancerService
from services.sr_service import SuperResolutionService


def preprocess_split(src_img_dir: str, src_lbl_dir: str,
                     dst_img_dir: str, dst_lbl_dir: str,
                     enh=None, sr=None):
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)
    for f in os.listdir(src_img_dir):
        if not f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        img = cv2.imread(os.path.join(src_img_dir, f))
        if img is None: continue
        if enh is not None:
            img = enh.enhance(img)
        if sr is not None:
            h, w = img.shape[:2]
            img = cv2.resize(sr.upscale(img), (w, h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(dst_img_dir, f), img)
        # 라벨은 그대로 복사 (좌표는 정규화되어 있으므로 동일하게 유효)
        lbl = os.path.splitext(f)[0] + ".txt"
        src_lbl = os.path.join(src_lbl_dir, lbl)
        if os.path.exists(src_lbl):
            shutil.copy(src_lbl, os.path.join(dst_lbl_dir, lbl))


def run_eval(weights: str, data_yaml: str, tag: str):
    model = YOLO(weights)
    metrics = model.val(data=data_yaml, imgsz=CONFIG.detection.img_size,
                        conf=CONFIG.detection.conf_threshold,
                        iou=CONFIG.detection.iou_threshold,
                        device=CONFIG.detection.device,
                        verbose=False, plots=False)
    p, r = float(metrics.box.mp), float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)
    print(f"  [{tag:<14}] P={p:.4f}  R={r:.4f}  mAP50={map50:.4f}  mAP50-95={map5095:.4f}")
    return p, r, map50, map5095


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="원본 데이터셋 yaml (ultralytics 포맷)")
    p.add_argument("--weights", default=CONFIG.detection.weights)
    p.add_argument("--workdir", default="eval_runs")
    args = p.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    base_path = d.get("path", os.path.dirname(args.data))
    val_imgs = os.path.join(base_path, d["val"])
    val_lbls = val_imgs.replace("images", "labels")

    enh = LowLightEnhancerService()
    sr = SuperResolutionService()
    print(f"[info] SR backend: {'Real-ESRGAN' if sr.upsampler else 'bicubic fallback'}")

    conditions = {
        "Baseline":    (None, None),
        "Zero-DCE++":  (enh, None),
        "Real-ESRGAN": (None, sr),
        "Both":        (enh, sr),
    }

    results = {}
    for name, (e, s) in conditions.items():
        out_root = os.path.join(args.workdir, name.replace("+", "p"))
        out_imgs = os.path.join(out_root, "images", "val")
        out_lbls = os.path.join(out_root, "labels", "val")
        preprocess_split(val_imgs, val_lbls, out_imgs, out_lbls, enh=e, sr=s)

        # 이 조건용 임시 yaml
        tmp_yaml = os.path.join(out_root, "data.yaml")
        cfg = dict(d)
        cfg["path"] = os.path.abspath(out_root)
        cfg["val"] = "images/val"
        cfg["train"] = "images/val"   # train은 평가에 안쓰임, 같은 폴더 지정
        with open(tmp_yaml, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True)

        print(f"\n=== Evaluating: {name} ===")
        results[name] = run_eval(args.weights, tmp_yaml, name)

    print("\n========== Summary (mAP) ==========")
    print(f"  {'Condition':<14}{'Precision':>11}{'Recall':>9}{'mAP50':>9}{'mAP50-95':>10}")
    for name, (p_, r_, m5, m95) in results.items():
        print(f"  {name:<14}{p_:>11.4f}{r_:>9.4f}{m5:>9.4f}{m95:>10.4f}")

    base_m5 = results["Baseline"][2]
    print("\n========== Improvement over Baseline (mAP50) ==========")
    for name in ("Zero-DCE++", "Real-ESRGAN", "Both"):
        m5 = results[name][2]
        d = (m5 - base_m5) / max(base_m5, 1e-9) * 100
        print(f"  {name:<14}  Δ {d:+6.2f}%")


if __name__ == "__main__":
    main()
