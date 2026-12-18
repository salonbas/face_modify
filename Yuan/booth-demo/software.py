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
AUTHOR_SOURCES = {
    "adaface": "models/third_party/adaface/net.py",
    "magface": "models/third_party/magface/iresnet.py",
}


def read_json(path):
    import json
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_facenet(checkpoint):
    from advface.models.facenet import FaceNetEmbedder
    from facenet_pytorch import InceptionResnetV1, MTCNN
    import torch

    class LocalFaceNet(FaceNetEmbedder):
        def __init__(self):
            self.device = "cpu"
            self._torch = torch
            # Use V2's MTCNN settings and its embedding implementation.
            self._mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20,
                                thresholds=[0.6, 0.7, 0.7], factor=0.709,
                                post_process=True, device=self.device, keep_all=False)
            self._model = InceptionResnetV1(pretrained=None, classify=True, num_classes=8631)
            self._model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
            self._model.classify = False
            self._model.eval().requires_grad_(False)

    return LocalFaceNet()


class SoftwareModels:
    def __init__(self, root: Path, models_root: Path | None = None):
        self.root = root.resolve()
        self.models_root = models_root.resolve() if models_root else self.root
        self.backends = {}
        self.checked = set()
        self.lock = threading.Lock()
        self.thresholds = read_json(self.root / "configs/lfw_dev_100_baseline_v2.json")["thresholds"]
        self.manifest = read_json(self.root / "models/checkpoint_manifest.json")
        # The upstream registry uses absolute advface imports and this override.
        sys.path.insert(0, str(self.root))
        os.environ["ADVFACE_ROOT"] = str(self.models_root)

    def checkpoint(self, name):
        roots = (self.models_root, self.root) if name == "facenet" else (self.models_root,)
        return next((root / path for root in roots for path in WEIGHTS[name] if (root / path).is_file()), None)

    def configured(self):
        return [
            name for name in MODELS if self.checkpoint(name)
            and (name not in AUTHOR_SOURCES or (self.models_root / AUTHOR_SOURCES[name]).is_file())
        ]

    def verify_file(self, path, expected):
        if path in self.checked:
            return
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError("Checkpoint checksum mismatch")
        self.checked.add(path)

    def load(self, name):
        from advface.models import load_embedder

        checkpoint = self.checkpoint(name)
        if checkpoint is None:
            raise FileNotFoundError(name)
        self.verify_file(checkpoint, self.manifest[name]["sha256"])
        if name == "facenet":
            return load_facenet(checkpoint)
        if name in AUTHOR_SOURCES:
            self.verify_file(self.models_root / AUTHOR_SOURCES[name], self.manifest[name]["model_source_sha256"])
        if name in {"mobilefacenet", "magface"}:
            self.verify_file(self.models_root / DETECTOR, self.manifest["mobilefacenet"]["detector_sha256"])
        return load_embedder(name, device="cpu")

    def run(self, reference, probe, emit):
        with self.lock:
            for name in MODELS:
                if self.checkpoint(name) is None:
                    emit("model_error", model=name, error="模型權重尚未放入本機研究環境")
                    continue
                emit("model_start", model=name)
                try:
                    from advface.evaluation.similarity import cosine_similarity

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
                    detail = str(error).lower()
                    face_error = any(term in detail for term in ("no face", "未偵測到人臉", "alignment failed"))
                    emit("model_error", model=name, error="其中一張照片找不到臉，請正面入鏡並補光" if face_error
                         else "模型無法完成這組比對")
