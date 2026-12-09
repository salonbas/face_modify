import os
from pathlib import Path

# InsightFace
FACE_MODEL_NAME = "buffalo_l"
ARCFACE_ONNX_FILENAME = "w600k_r50.onnx"
DEFAULT_DET_SIZE = (640, 640)
EMBEDDING_DIM = 512

# 研究上重複使用的常數
ALIGNED_FACE_SIZE = 112
PIXEL_MIN = 0.0
PIXEL_MAX = 255.0
ARCFACE_INPUT_MEAN = 127.5
ARCFACE_INPUT_SCALE = 127.5
SIMILARITY_THRESHOLD = 0.4
# Generic embedder defaults. Formal thresholds are loaded from Calibration v2.
FACENET_SIMILARITY_THRESHOLD = None

LINF_TOLERANCE = 1.0 / 255.0
DEFAULT_ATTACK_SEED = 0


def insightface_providers() -> list[str]:
    """
    預設僅 CPU，方便 Colab / 無 NVIDIA / AMD 等環境重現。
    設環境變數 ADVFACE_PROVIDERS=cuda,cpu 可改為優先 GPU。
    """
    raw = os.environ.get("ADVFACE_PROVIDERS", "cpu").strip().lower()
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    mapping = {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
    }
    out: list[str] = []
    for p in parts:
        if p in mapping and mapping[p] not in out:
            out.append(mapping[p])
    return out or ["CPUExecutionProvider"]


def project_root() -> Path:
    """
    專案根目錄。優先順序：
      1. 環境變數 ADVFACE_ROOT
      2. 本套件檔案位置推導（advface/ 的上一層）
    不再假設一定要從 repo root 當 cwd 執行。
    """
    env = os.environ.get("ADVFACE_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    # advface/config.py → parents[1] = repository root
    return Path(__file__).resolve().parents[1]
