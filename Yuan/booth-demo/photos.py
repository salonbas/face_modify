"""Image handling shared by the host, quality metrics, and photo transformations."""


def decode(data):
    import cv2
    import numpy as np

    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or min(frame.shape[:2]) < 32 or max(frame.shape[:2]) > 1280:
        raise ValueError("無法讀取照片，或照片尺寸超出量測範圍。")
    return frame


def transform(data, condition):
    import cv2

    frame = decode(data)
    # Match the two clean-image conditions in Yeah's Baseline V2.
    if condition == "jpeg75":
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        media_type = "image/jpeg"
    elif condition == "blur1":
        frame = cv2.GaussianBlur(frame, (7, 7), 1, sigmaY=1, borderType=cv2.BORDER_REFLECT_101)
        # Preserve the blurred pixels so the preview, metrics, and inference see the same image.
        ok, encoded = cv2.imencode(".png", frame)
        media_type = "image/png"
    else:
        raise ValueError("請選擇 JPEG Q75 或高斯模糊。")
    if not ok:
        raise RuntimeError("無法建立處理後的照片。")
    return encoded.tobytes(), media_type
