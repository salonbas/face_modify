"""Read-only bridge to the team's four existing V2 verification backends."""

import hashlib
import math
import os
import sys
import threading
import time
from pathlib import Path

MODELS = ("facenet", "adaface", "magface", "mobilefacenet")
WEIGHTS = {
    "facenet": (
        "models/facenet/20180402-114759-vggface2.pt",
        ".cache/torch/checkpoints/20180402-114759-vggface2.pt",
    ),
    "adaface": ("models/adaface/adaface_ir50_ms1mv2.ckpt",),
    "magface": ("models/magface/magface_iresnet100_ms1mv2.pth",),
    "mobilefacenet": ("models/insightface/buffalo_sc/w600k_mbf.onnx",),
}
DETECTOR = "models/insightface/buffalo_sc/det_500m.onnx"


def read_json(path):
    import json
    return json.loads(path.read_text(encoding="utf-8-sig"))


class SoftwareModels:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.backends = {}
        self.checked = set()
        self.lock = threading.Lock()
        self.thresholds = read_json(self.root / "configs/lfw_dev_100_baseline_v2.json")["thresholds"]
        self.manifest = read_json(self.root / "models/checkpoint_manifest.json")
        # The upstream registry uses absolute advface imports and this override.
        sys.path.insert(0, str(self.root))
        os.environ["ADVFACE_ROOT"] = str(self.root)

    def verify_file(self, path, expected):
        if path in self.checked:
            return
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError("Checkpoint checksum mismatch")
        self.checked.add(path)

    def load(self, name):
        from advface.models import load_embedder

        candidates = [self.root / path for path in WEIGHTS[name]]
        checkpoint = next((path for path in candidates if path.is_file()), candidates[0])
        self.verify_file(checkpoint, self.manifest[name]["sha256"])
        if name in {"mobilefacenet", "magface"}:
            self.verify_file(self.root / DETECTOR, self.manifest["mobilefacenet"]["detector_sha256"])
        return load_embedder(name, device="cpu")

    def run(self, reference, probe, emit):
        from advface.evaluation.similarity import cosine_similarity

        with self.lock:
            for name in MODELS:
                emit("model_start", model=name)
                try:
                    if name not in self.backends:
                        self.backends[name] = self.load(name)
                    threshold = read_json(self.root / self.thresholds[name])["far_1e-2"]["threshold"]
                    started = time.perf_counter()
                    model = self.backends[name]
                    one = model.get_embedding(reference, "reference")
                    two = model.get_embedding(probe, "probe")
                    score = cosine_similarity(one, two)
                    if not math.isfinite(score):
                        raise ValueError("Non-finite result")
                    emit("model_result", model=name, result={
                        "score": score, "threshold": threshold, "accepted": score >= threshold,
                        "ms": round((time.perf_counter() - started) * 1000, 2),
                    })
                except (FileNotFoundError, ImportError) as error:
                    print(f"{name}: {error}", file=sys.stderr, flush=True)
                    emit("model_error", model=name, error="模型資產或 Python 套件未就緒")
                except Exception as error:
                    print(f"{name}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                    emit("model_error", model=name, error="模型無法完成這組比對")
