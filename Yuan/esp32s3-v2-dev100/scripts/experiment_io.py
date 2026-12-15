"""Shared image, serial, and result-file handling used by the hardware experiment."""

import csv
import hashlib
import json
import time

import cv2
import numpy as np
from serial.tools.list_ports import comports

from board_client import Board
from preprocessing_reference import aligned_crop, session


EXPECTED_MODEL = 'b4e70c939acc44de64590707d020e5fa88df4ec279a42c4f5000644d4f71d9a6'


EXPECTED_DETECTOR = '5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a'


IMAGE_ERRORS = (OSError, ValueError, RuntimeError, cv2.error)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def prepare_crop(record, path, expected_sha, detector):
    data = path.read_bytes()
    sha = digest(data)
    if sha != expected_sha:
        raise ValueError(f'Image SHA-256 mismatch for {path}')
    record.update(image_sha256=sha, image_bytes=len(data), sha256_verified=True)
    # Exclude provenance hashing from the interactive timing.
    start = time.perf_counter_ns()
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Image decode failed')
    crop, detection = aligned_crop(image, detector)
    record.update(detection_status=detection['status'], detected_faces=detection['detected_faces'],
                  detection_confidence=detection['selected_face_score'],
                  host_read_detect_align_ms=(time.perf_counter_ns() - start) / 1e6)
    return crop.tobytes()


def verify_board(board):
    status = board.status()
    expected = {'chip': 'ESP32-S3', 'runtime_mode': 'single_core', 'ready': True,
                'model_hash_verified': True, 'model_sha256': EXPECTED_MODEL}
    if any(status.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f'Unexpected board status: {status}')
    if status.get('debug_embeddings'):
        board.debug(False)
        status = board.status()
    return status


def connect(port, wait_seconds, log):
    deadline = time.monotonic() + wait_seconds
    last_error = 'no USB serial port detected'
    while True:
        ports = comports()
        candidates = [p.device for p in ports if p.vid == 0x1A86 and p.pid == 0x55D3]
        if port in [p.device for p in ports] and port not in candidates:
            candidates.append(port)
        for candidate in candidates:
            board = None
            try:
                board = Board(candidate, log)
                board.serial.reset_input_buffer()
                board.send('STATUS')
                board.event('status', timeout=3)
                return board, candidate, verify_board(board)
            except (RuntimeError, TimeoutError, OSError) as error:
                last_error = f'{candidate}: {error}'
                if board:
                    board.close()
        if time.monotonic() >= deadline:
            raise RuntimeError(last_error)
        time.sleep(2)


def write_csv(path, records):
    fields = list(dict.fromkeys(key for record in records for key in record))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))
