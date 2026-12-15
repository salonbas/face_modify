"""Host SCRFD640 and ArcFace112 five-point alignment for S3 deployment."""
import hashlib

import cv2
import numpy as np
import onnxruntime as ort


def sha(data):
    return hashlib.sha256(data).hexdigest()


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def aligned_crop(image, detector):
    size = 640
    scale = min(size / image.shape[0], size / image.shape[1])
    width, height = int(image.shape[1] * scale), int(image.shape[0] * scale)
    padded = np.zeros((size, size, 3), dtype=np.uint8)
    padded[:height, :width] = cv2.resize(image, (width, height))
    blob = cv2.dnn.blobFromImage(padded, 1.0 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True)
    outputs = detector.run(None, {detector.get_inputs()[0].name: blob})
    assert len(outputs) == 9, "Expected SCRFD 3-level, 2-anchor, 5-landmark detector"
    all_boxes, all_scores, all_points = [], [], []
    for level, stride in enumerate((8, 16, 32)):
        centres = np.stack(np.mgrid[:size // stride, :size // stride][::-1], axis=-1).reshape(-1, 2).astype(np.float32) * stride
        centres = np.repeat(centres, 2, axis=0)
        scores = outputs[level].reshape(-1)
        distances = outputs[level + 3].reshape(-1, 4) * stride
        points = outputs[level + 6].reshape(-1, 5, 2) * stride + centres[:, None, :]
        boxes = np.column_stack((centres[:, 0] - distances[:, 0], centres[:, 1] - distances[:, 1],
                                 centres[:, 0] + distances[:, 2], centres[:, 1] + distances[:, 3]))
        keep = scores >= 0.5
        all_boxes.extend(boxes[keep] / scale)
        all_points.extend(points[keep] / scale)
        all_scores.extend(scores[keep])
    if not all_boxes:
        raise RuntimeError("No face detected")
    boxes, scores, landmarks = np.asarray(all_boxes), np.asarray(all_scores), np.asarray(all_points)
    order = np.argsort(scores)[::-1]
    keep = []
    while len(order):
        i = int(order[0])
        keep.append(i)
        remaining = order[1:]
        lt = np.maximum(boxes[i, :2], boxes[remaining, :2])
        rb = np.minimum(boxes[i, 2:], boxes[remaining, 2:])
        overlap = np.maximum(0, rb - lt + 1).prod(axis=1)
        area_i = np.maximum(0, boxes[i, 2:] - boxes[i, :2] + 1).prod()
        area_other = np.maximum(0, boxes[remaining, 2:] - boxes[remaining, :2] + 1).prod(axis=1)
        iou = overlap / np.maximum(area_i + area_other - overlap, 1e-12)
        order = remaining[iou <= 0.4]
    # InsightFace SCRFD.detect(max_num=1, metric='default'): area minus
    # twice the squared distance from the image centre.
    centre = np.array([image.shape[1] // 2, image.shape[0] // 2])
    def selection_value(i):
        area = (boxes[i, 2:] - boxes[i, :2]).prod()
        offset = (boxes[i, :2] + boxes[i, 2:]) / 2 - centre
        return area - 2 * (offset ** 2).sum()
    chosen = max(keep, key=selection_value)
    source = landmarks[chosen].astype(np.float64)
    target = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                       [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32).astype(np.float64)
    src_mean, dst_mean = source.mean(axis=0), target.mean(axis=0)
    src, dst = source - src_mean, target - dst_mean
    u, singular, vt = np.linalg.svd(dst.T @ src / 5)
    signs = np.ones(2)
    if np.linalg.det(u @ vt) < 0:
        signs[-1] = -1
    rotation = u @ np.diag(signs) @ vt
    factor = (singular * signs).sum() / ((src ** 2).sum() / 5)
    transform = np.column_stack((factor * rotation, dst_mean - factor * rotation @ src_mean))
    crop = cv2.warpAffine(image, transform, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return crop, {"status": "ok", "detected_faces": len(keep), "selected_face_score": float(scores[chosen])}
