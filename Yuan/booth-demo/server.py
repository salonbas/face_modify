"""Loopback-only exhibit service for the ESP32-S3 face verification demo."""
import argparse
import base64
import hashlib
import json
import math
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from photos import decode, transform
from quality import measure
from software import MODELS, SoftwareModels, read_json

ROOT = Path(__file__).resolve().parent
BOARD_PROJECT = ROOT.parent / "esp32s3-v2-dev100"
DETECTOR_SHA = "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a"
MAX_REQUEST = 15 * 1024 * 1024
MAX_IMAGE = 5 * 1024 * 1024
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class DemoError(Exception):
    pass


def elapsed(start):
    return round((time.perf_counter() - start) * 1000, 2)


def image_bytes(value):
    if not isinstance(value, str) or len(value) > ((MAX_IMAGE + 2) // 3) * 4:
        raise DemoError("照片太大，請重新拍攝或選擇較小的照片。")
    try:
        data = base64.b64decode(value, validate=True)
    except ValueError as error:
        raise DemoError("照片格式無法讀取。") from error
    if len(data) > MAX_IMAGE or not data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
        raise DemoError("照片格式無法讀取。")
    return data


class LiveDevice:
    def __init__(self, detector_path, threshold):
        sys.path.insert(0, str(BOARD_PROJECT / "scripts"))
        from board_client import Board
        from preprocessing_reference import aligned_crop, session
        from serial.tools.list_ports import comports

        class BoothBoard(Board):
            def event(self, expected, timeout=5):
                return super().event(expected, timeout)

        if hashlib.sha256(detector_path.read_bytes()).hexdigest() != DETECTOR_SHA:
            raise ValueError("det_500m.onnx SHA-256 與實測版本不符。")
        self.detector = session(detector_path)
        self.align = aligned_crop
        self.board_client, self.comports = BoothBoard, comports
        self.threshold = threshold
        self.lock = threading.Lock()

    def ports(self):
        return sorted({record.device for record in self.comports()})

    def status(self, board):
        status = board.status()
        if not (
            status.get("ready")
            and status.get("chip") == "ESP32-S3"
            and status.get("model_hash_verified")
            and status.get("model_sha256") == self.threshold["model_sha256"]
        ):
            raise DemoError("板上模型與展示版本不符，請確認韌體及模型。")
        return status

    def inspect(self, port):
        with self.lock:
            board = self.board_client(port)
            try:
                status = self.status(board)
                return {key: status[key] for key in ("chip", "runtime_mode", "model_bytes", "psram_bytes")}
            finally:
                board.close()

    def crop(self, frame, label):
        start = time.perf_counter()
        try:
            crop, info = self.align(frame, self.detector)
        except RuntimeError as error:
            if str(error) == "No face detected":
                raise DemoError(f"{label}找不到人臉，請面向鏡頭並補光。") from error
            raise
        if info["detected_faces"] != 1:
            raise DemoError(f"{label}有多張臉，請讓一位體驗者入鏡。")
        return crop.tobytes(), elapsed(start)

    def clear(self, board):
        board.send("CLEAR")
        if board.event("status").get("reference_ready") is not False:
            raise DemoError("板上註冊狀態未能清除，請重啟板子。")

    def compare(self, port, ref_crop, probe_crop, prepare_ms, emit):
        with self.lock:
            board = self.board_client(port)
            verified_board = False
            try:
                self.status(board)
                verified_board = True
                self.clear(board)
                session_id = uuid.uuid4().hex[:16]
                emit("enroll")
                ref = board.image("ENROLL", f"{session_id}_a", ref_crop)
                if ref.get("operation") != "ENROLL" or ref.get("sample_id") != f"{session_id}_a":
                    raise DemoError("板上回覆與本輪參考照不一致，請重試。")
                emit("compare")
                result = board.image("COSINE", f"{session_id}_b", probe_crop)
                if result.get("operation") != "COSINE" or result.get("sample_id") != f"{session_id}_b":
                    raise DemoError("板上回覆與本輪比對照不一致，請重試。")
            finally:
                try:
                    if verified_board:
                        self.clear(board)
                except Exception as error:
                    raise DemoError("無法確認板上註冊狀態已清除，請重新插拔 USB 或重啟板子。") from error
                finally:
                    board.close()
        score = result["cosine_similarity"]
        if not math.isfinite(score):
            raise DemoError("板子回傳的分數無效，請重試。")
        return {
            "mode": "live",
            "port": port,
            "score": score,
            "threshold": self.threshold["threshold"],
            "accepted": score >= self.threshold["threshold"],
            "host_prepare_ms": prepare_ms,
            "requests_ms": round(ref["host_round_trip_ms"] + result["host_round_trip_ms"], 2),
            "inference_ms": round(ref["inference_ms"] + result["inference_ms"], 2),
            "probe_inference_ms": result["inference_ms"],
            "probe_round_trip_ms": result["host_round_trip_ms"],
            "psram_free_bytes": result["psram_free_bytes"],
            "internal_free_bytes": result["internal_free_bytes"],
        }


class Handler(BaseHTTPRequestHandler):
    server_version = "Booth"
    timeout = 15

    def log_message(self, *_):
        # Keep participant requests, photos and results out of filesystem logs.
        pass

    def response_headers(self, status, kind, length=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; style-src 'self'; frame-ancestors 'none'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def payload(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.response_headers(status, "application/json; charset=utf-8", len(raw))
        self.wfile.write(raw)

    def allowed(self, posting=False):
        return self.headers_in_host() and (
            not posting or self.headers.get("Origin") == f"http://{self.headers.get('Host')}"
        )

    def headers_in_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def do_GET(self):
        if not self.allowed():
            return self.payload({"error": "請從本機展台網址開啟。"}, 403)
        if self.path in FILES:
            name, kind = FILES[self.path]
            raw = (ROOT / "web" / name).read_bytes()
            self.write_file(kind, raw)
        elif self.path == "/api/config":
            self.payload({
                "ports": self.server.device.ports() if self.server.device else [],
                "default_port": self.server.default_port,
                "board_available": bool(self.server.device),
                "evidence": self.server.evidence,
                "model_assets": self.server.software.configured(),
            })
        else:
            self.payload({"error": "找不到頁面。"}, 404)

    def write_file(self, kind, data):
        self.response_headers(200, kind, len(data))
        self.wfile.write(data)

    def read_payload(self):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= MAX_REQUEST:
            raise DemoError("請求大小超出限制。")
        data = json.loads(self.rfile.read(size))
        if not isinstance(data, dict):
            raise DemoError("資料格式錯誤。")
        return data

    def do_POST(self):
        if not self.allowed(posting=True):
            return self.payload({"error": "請從本機展台網址操作。"}, 403)
        if self.headers.get_content_type() != "application/json":
            return self.payload({"error": "資料格式錯誤。"}, 415)
        if self.path not in {"/api/board", "/api/verify", "/api/transform", "/api/quality"}:
            return self.payload({"error": "找不到功能。"}, 404)
        if self.path == "/api/quality":
            return self.image_quality()
        if self.path == "/api/transform":
            return self.transform_photo()
        device = self.server.device
        try:
            data = self.read_payload()
            port = data.get("port", "")
            if not isinstance(port, str) or len(port) > 256:
                raise DemoError("序列埠資料格式不正確。")
            if self.path == "/api/board":
                if not port or device is None or port not in device.ports():
                    raise DemoError("找不到這個序列埠，請重新掃描。")
                return self.payload(device.inspect(port))
            reference = image_bytes(data.get("reference"))
            probe = image_bytes(data.get("probe"))
        except DemoError as error:
            return self.payload({"error": str(error)}, 400)
        except (ValueError, OSError):
            return self.payload({"error": "讀取資料或連接板子失敗，請確認照片或 USB。"}, 400)
        except Exception:
            return self.payload({"error": "板子尚未回應，請確認展示韌體並關閉串列監看程式。"}, 503)
        if not self.server.run_lock.acquire(blocking=False):
            return self.payload({"error": "另一組照片仍在處理，請稍候再試。"}, 409)
        try:
            self.stream(lambda emit: self.verify(device, port, reference, probe, emit))
        finally:
            self.server.run_lock.release()

    def image_quality(self):
        try:
            data = self.read_payload()
            original = image_bytes(data.get("original"))
            processed = image_bytes(data.get("processed"))
        except (DemoError, ValueError, OSError):
            return self.payload({"error": "無法讀取影像品質量測需要的照片。"}, 400)
        if not self.server.quality_lock.acquire(blocking=False):
            return self.payload({"error": "影像品質仍在計算，請稍後重試。"}, 409)
        try:
            return self.payload({"metrics": measure(original, processed)})
        except ValueError as error:
            return self.payload({"error": str(error)}, 400)
        except ImportError:
            return self.payload({"metrics": {}})
        except Exception as error:
            print(f"影像品質: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            return self.payload({"error": "影像品質量測未完成。"}, 500)
        finally:
            self.server.quality_lock.release()

    def transform_photo(self):
        try:
            data = self.read_payload()
            image = image_bytes(data.get("probe"))
            processed, media_type = transform(image, data.get("condition"))
            return self.write_file(media_type, processed)
        except (DemoError, ValueError) as error:
            return self.payload({"error": str(error)}, 400)
        except ImportError:
            return self.payload({"error": "請使用已安裝 OpenCV 的展台 Python 環境。"}, 503)
        except Exception as error:
            print(f"影像處理: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            return self.payload({"error": "照片處理未完成，請重試。"}, 500)

    def stream(self, run):
        self.response_headers(200, "application/x-ndjson; charset=utf-8")
        writer = threading.Lock()
        connected = True

        def emit(stage, **fields):
            nonlocal connected
            line = (json.dumps({"stage": stage, **fields}, ensure_ascii=False, allow_nan=False) + "\n").encode()
            with writer:
                if connected:
                    try:
                        self.wfile.write(line)
                        self.wfile.flush()
                    except OSError:
                        connected = False

        try:
            run(emit)
        except DemoError as error:
            emit("error", error=str(error))
        except Exception as error:
            print(f"展台驗證失敗 ({type(error).__name__}): {error}", file=sys.stderr, flush=True)
            emit("error", error="照片處理未完成，請重新拍攝或檢查本機服務。")

    def verify(self, device, port, reference, probe, emit):
        emit("align")
        started = time.perf_counter()
        try:
            ref, test = decode(reference), decode(probe)
        except ValueError as error:
            raise DemoError(str(error)) from error
        except ImportError as error:
            raise DemoError("請使用已安裝 OpenCV 的展台 Python 環境。") from error
        emit("split", prepare_ms=elapsed(started))

        def hardware():
            if not port:
                emit("board_error", error="實板未連線")
                return
            try:
                if device is None or port not in device.ports():
                    raise DemoError("序列埠已離線")
                emit("board_align")
                ref_crop, ref_ms = device.crop(ref, "參考照")
                test_crop, test_ms = device.crop(test, "比對照")
                prepare_ms = round(ref_ms + test_ms, 2)
                result = device.compare(port, ref_crop, test_crop, prepare_ms, emit)
                emit("board_result", result=result)
            except Exception as error:
                print(f"ESP32-S3: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                emit("board_error", error=str(error) if isinstance(error, DemoError) else "連線中斷或板子未回應")

        def software():
            try:
                self.server.software.run(ref, test, emit)
            except Exception as error:
                print(f"軟體模型: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                for model in MODELS:
                    emit("model_error", model=model, error="軟體模型環境未就緒")

        with ThreadPoolExecutor(max_workers=2) as workers:
            board_job = workers.submit(hardware)
            models_job = workers.submit(software)
            board_job.result()
            models_job.result()
        emit("done")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, help="Optional checked det_500m.onnx for the ESP32-S3 path")
    parser.add_argument("--serial-port", default="")
    parser.add_argument("--research-root", type=Path, default=ROOT.parents[1] / "Yeah")
    local_models = ROOT / ".local-models"
    parser.add_argument("--models-root", type=Path, default=local_models if local_models.is_dir() else None,
                        help="Optional separate root containing models/ for model assets")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    evidence = read_json(ROOT / "evidence.json")
    try:
        device = None
        if args.detector:
            threshold = read_json(BOARD_PROJECT / "data" / "threshold_far_1pct.json")
            device = LiveDevice(args.detector, threshold)
        software = SoftwareModels(args.research_root, args.models_root)
    except Exception as error:
        parser.exit(2, f"即時模式啟動失敗：{error}\n")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.device = device
        server.software = software
        server.run_lock = threading.Lock()
        server.quality_lock = threading.Lock()
        server.default_port = args.serial_port
        server.evidence = evidence
        print(f"http://127.0.0.1:{server.server_port}/  {'本機與 ESP32-S3' if device else '本機驗證'}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
