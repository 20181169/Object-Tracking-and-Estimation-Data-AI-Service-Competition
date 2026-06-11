"""원본 이미지들에서 머리 영역을 잘라 분류 라벨링용 폴더로 저장
   사용 예:
       python tools/crop_heads.py --src raw_images --dst data/train/unlabeled
   잘린 결과를 사람이 helmet_correct / helmet_incorrect / no_helmet 폴더로 분류해 옮기면 학습 데이터 완성.
"""
import argparse
import os
import cv2
from ultralytics import YOLO


def main(src: str, dst: str, model_path: str, conf: float):
    os.makedirs(dst, exist_ok=True)
    model = YOLO(model_path)
    n = 0
    for fname in os.listdir(src):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        img = cv2.imread(os.path.join(src, fname))
        if img is None:
            continue
        res = model.predict(img, conf=conf, verbose=False)[0]
        for i, box in enumerate(res.boxes):
            cls = int(box.cls[0].item())
            name = res.names.get(cls, str(cls))
            if name not in ("person", "head"):
                continue
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
            # 사람 박스의 상단 35% (머리 추정)
            if name == "person":
                y2 = y1 + int((y2 - y1) * 0.35)
            crop = img[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            out_name = f"{os.path.splitext(fname)[0]}_{i}.jpg"
            cv2.imwrite(os.path.join(dst, out_name), crop)
            n += 1
    print(f"saved {n} head crops -> {dst}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="원본 이미지 폴더")
    p.add_argument("--dst", required=True, help="크롭 저장 폴더")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.4)
    a = p.parse_args()
    main(a.src, a.dst, a.model, a.conf)
