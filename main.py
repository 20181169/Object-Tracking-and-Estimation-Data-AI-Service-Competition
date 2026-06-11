"""FastAPI 엔트리포인트 - MSA 게이트웨이 역할
   - /infer       : 단일 이미지 추론
   - /stream      : RTSP/웹캠 실시간 스트림 추론 (옵션)
   - /healthz     : 헬스체크
   사용 예:
       uvicorn main:app --host 0.0.0.0 --port 8080
"""
import io
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Query
from fastapi.responses import JSONResponse, StreamingResponse

from pipeline import HelmetSafetyPipeline
from utils.logger import get_logger

logger = get_logger("API")
app = FastAPI(title="Helmet Safety AI Service", version="1.0.0")
pipeline: HelmetSafetyPipeline | None = None


@app.on_event("startup")
def _startup():
    global pipeline
    logger.info("initializing helmet safety pipeline ...")
    pipeline = HelmetSafetyPipeline()
    logger.info("pipeline ready")


@app.get("/healthz")
def healthz():
    return {"status": "ok", "pipeline_ready": pipeline is not None}


@app.post("/infer")
async def infer(
    file: UploadFile = File(...),
    anonymize: bool = Query(True, description="얼굴 비식별 처리 여부"),
    return_image: bool = Query(False, description="시각화 이미지 반환 여부"),
):
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        return JSONResponse({"error": "invalid image"}, status_code=400)

    vis, results = pipeline.process(image, anonymize=anonymize)
    payload = {"results": [r.to_dict() for r in results]}

    if return_image:
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            return StreamingResponse(io.BytesIO(buf.tobytes()),
                                     media_type="image/jpeg",
                                     headers={"X-Helmet-Results": str(len(results))})
    return payload


@app.post("/stream")
def stream(source: str = Query("0", description="0=webcam, or RTSP URL")):
    """간단한 MJPEG 스트리밍 - 실서비스에서는 별도 워커/메시지 큐로 분리 권장"""
    src = int(source) if source.isdigit() else source

    def gen():
        cap = cv2.VideoCapture(src)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                vis, _ = pipeline.process(frame, anonymize=True)
                ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
        finally:
            cap.release()

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    # CLI 데모: python main.py <image_path>
    import sys
    if len(sys.argv) < 2:
        print("usage: python main.py <image_or_video_path> [--no-anonymize]")
        sys.exit(0)
    anonymize = "--no-anonymize" not in sys.argv
    pipeline = HelmetSafetyPipeline()
    path = sys.argv[1]
    if path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        img = cv2.imread(path)
        if img is None:
            print(f"[ERROR] 이미지를 읽을 수 없습니다: {path}")
            print("  - 파일이 존재하는지, 크기가 0이 아닌지, 경로에 한글/특수문자가 없는지 확인하세요.")
            sys.exit(1)
        vis, results = pipeline.process(img, anonymize=anonymize)
        import os
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = f"output_{stem}.jpg"
        cv2.imwrite(out_path, vis)
        print(f"[saved] {out_path}")
        for r in results:
            print(r.to_dict())
    else:
        cap = cv2.VideoCapture(path)
        writer = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vis, _ = pipeline.process(frame)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter("output.mp4",
                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                         20.0, (w, h))
            writer.write(vis)
        cap.release()
        if writer:
            writer.release()
