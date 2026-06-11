"""모델 가중치 일괄 다운로드
   사용 예:
       python tools/download_weights.py

   weights/ 폴더에:
     - yolov5s_helmet.pt       (Hugging Face - keremberke/yolov8n-hard-hat-detection)
     - zero_dce_plus.pth       (Li-Chongyi/Zero-DCE_extension - Epoch99.pth)
     - RealESRGAN_x4plus.pth   (xinntao/Real-ESRGAN releases)
"""
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights"
WEIGHTS.mkdir(exist_ok=True)


def _download(url: str, dst: Path):
    print(f"[download] {dst.name}")
    urllib.request.urlretrieve(url, dst)
    print(f"           saved -> {dst}  ({dst.stat().st_size // 1024} KB)")


def get_yolo():
    dst = WEIGHTS / "yolov5s_helmet.pt"
    if dst.exists():
        print(f"[skip] {dst.name} 이미 존재")
        return
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("[info] huggingface_hub 설치 중 ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])
        from huggingface_hub import hf_hub_download
    print("[download] yolov5s_helmet.pt (Hugging Face)")
    p = hf_hub_download("keremberke/yolov8n-hard-hat-detection", "best.pt")
    shutil.copy(p, dst)
    print(f"           saved -> {dst}")


def get_real_esrgan():
    dst = WEIGHTS / "RealESRGAN_x4plus.pth"
    if dst.exists():
        print(f"[skip] {dst.name} 이미 존재")
        return
    _download(
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        dst,
    )


def get_zero_dce():
    dst = WEIGHTS / "zero_dce_plus.pth"
    if dst.exists():
        print(f"[skip] {dst.name} 이미 존재")
        return
    tmp = ROOT / "temp_zerodce"
    if tmp.exists():
        shutil.rmtree(tmp)
    print("[download] zero_dce_plus.pth (git clone)")
    subprocess.check_call([
        "git", "clone", "--depth", "1",
        "https://github.com/Li-Chongyi/Zero-DCE_extension.git",
        str(tmp),
    ])
    src = tmp / "Zero-DCE++" / "snapshots_Zero_DCE++" / "Epoch99.pth"
    shutil.copy(src, dst)
    shutil.rmtree(tmp)
    print(f"           saved -> {dst}")


def main():
    print(f"weights dir: {WEIGHTS}")
    get_yolo()
    get_real_esrgan()
    get_zero_dce()
    print("\n[done] 모든 가중치 준비 완료")


if __name__ == "__main__":
    main()
