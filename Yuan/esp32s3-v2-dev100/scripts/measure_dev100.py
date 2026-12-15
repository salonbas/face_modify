"""Measure the frozen V2 Development cohort on the deployed ESP32-S3."""

import argparse
import math
import subprocess
import time
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE.parent / 'data'
from experiment_io import (EXPECTED_DETECTOR, EXPECTED_MODEL, IMAGE_ERRORS, connect, digest,
                           load_csv, load_json, prepare_crop, save_json, session, write_csv)

V2 = Path('Yeah/results/transfer/lfw_dev_100_five_model_v2')
SPLIT = Path('Yeah/data/datasets/lfw/evaluation_splits/v2/development.csv')
METHODS = {'pgd': 'PGD', 'mi_fgsm': 'MI-FGSM'}


def prepare(repo, source, detector):
    recorded_inputs = load_json(DATA / 'input_audit.json')
    identities = load_csv(repo / SPLIT)
    historical = load_json(repo / V2 / 'clean_eligibility.json')
    split_sha = digest((repo / SPLIT).read_bytes())
    if (len(identities) != 100 or len({r['identity_id'] for r in identities}) != 100
            or any(row['split'] != 'development' for row in identities)
            or split_sha != historical['manifest_sha256'] or split_sha != recorded_inputs['development_manifest_sha256']):
        raise ValueError('Development 100 manifest does not match previous evaluation and official V2')
    hashes = {(r['identity_id'], r['method']): r['image_sha256'] for r in recorded_inputs['inputs']
              if r['method'] in ('reference', 'clean')}
    prepared = []
    for number, identity in enumerate(identities, 1):
        name = identity['identity_id']
        base = {'sample_id': f'DEV{number:03}', 'identity_id': name}
        originals = {}
        for kind, path_field in [('reference', 'reference_image'), ('clean', 'probe_image')]:
            file = PurePosixPath(identity[path_field]).name
            originals[kind] = (source / name / file, hashes[name, kind])
        samples = [(dict(base, method=kind, image=f'{name}/{path.name}', source_status='available'), path, sha)
                   for kind, (path, sha) in originals.items()]
        for folder, method in METHODS.items():
            formal = repo / V2 / 'formal' / folder
            image = formal / 'images' / f'{name}.png'
            evaluation_path = formal / 'evaluations' / f'{name}.json'
            evaluation = load_json(evaluation_path)
            record = dict(base, method=method, image=image.relative_to(repo).as_posix(),
                          original_evaluation_sha256=digest(evaluation_path.read_bytes()))
            if evaluation.get('identity_id') != name or evaluation.get('method') != method:
                raise ValueError(f'Wrong evaluation record for {method} {name}')
            if not image.is_file():
                if (evaluation.get('status'), evaluation.get('reason')) != ('skipped', 'arcface_clean_detection_failed'):
                    raise ValueError(f'Missing PNG without official skip: {image}')
                record.update(source_status=evaluation['reason'], detection_status='not_run')
                samples.append((record, None, None))
                continue
            artifact_path = formal / 'artifacts' / f'{name}.json'
            artifact = load_json(artifact_path)
            artifact_sha = digest(artifact_path.read_bytes())
            png_sha = artifact['output_png_sha256']
            expected = {'identity_id': name, 'method': method, 'status': 'complete', 'mask': 'none',
                        'reference_sha256': originals['reference'][1], 'probe_sha256': originals['clean'][1]}
            expected_key = {'artifact_sha256': artifact_sha, 'image_sha256': png_sha,
                            'reference_sha256': originals['reference'][1], 'probe_sha256': originals['clean'][1],
                            'thresholds': historical['thresholds'], 'model_hashes': historical['checkpoint_sha256']}
            if (any(artifact.get(key) != value for key, value in expected.items())
                    or any(evaluation['key'].get(key) != value for key, value in expected_key.items())):
                raise ValueError(f'V2 provenance mismatch for {image}')
            record.update(source_status='available', artifact_sha256=artifact_sha)
            samples.append((record, image, png_sha))
        ready = []
        for record, path, expected_sha in samples:
            crop = None
            if path is not None:
                try:
                    crop = prepare_crop(record, path, expected_sha, detector)
                except IMAGE_ERRORS as error:
                    if not record.get('sha256_verified'):
                        raise
                    record.update(detection_status='error', preflight_error=str(error))
            ready.append((record, crop))
        prepared.append(ready)
    return prepared, split_sha, historical


def measure(board, port, groups, output):
    rows = []
    started = time.perf_counter()
    for index, group in enumerate(groups, 1):
        reference_ready = False
        for record, crop in group:
            method = record['method']
            row = {**record, 'port': port, 'execution_status': 'not_run', 'execution_error': ''}
            if crop is None:
                row['execution_error'] = record.get('preflight_error', record['source_status'])
            else:
                operation = 'COSINE' if method != 'reference' and reference_ready else 'ENROLL'
                sample = f'{record["sample_id"]}_{method}'
                try:
                    response = board.image(operation, sample, crop)
                    if (response['sample_id'] != sample or response['operation'] != operation
                            or response['execution_status'] != 'ok' or response['runtime_mode'] != 'single_core'
                            or (operation == 'COSINE' and not math.isfinite(response['cosine_similarity']))):
                        raise RuntimeError('Invalid board response')
                    row.update({key: value for key, value in response.items() if key not in ('event', 'sample_id')})
                    row['read_to_result_ms'] = row['host_read_detect_align_ms'] + row['host_round_trip_ms']
                    if method == 'reference':
                        reference_ready = True
                    elif operation != 'COSINE':
                        row.update(execution_status='inference_only', execution_error='reference unavailable')
                except (KeyError, RuntimeError, TimeoutError, OSError, ValueError) as error:
                    row.update(execution_status='board_error', execution_error=str(error))
            rows.append(row)
        write_csv(output / 'board_results.csv', rows)
        if index % 5 == 0:
            print(f'{index}/100 identities, {time.perf_counter() - started:.1f} s elapsed', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--source', type=Path, required=True, help='LFW images directory containing identity folders')
    parser.add_argument('--detector', type=Path, required=True, help='SCRFD det_500m.onnx')
    parser.add_argument('--output', type=Path, required=True, help='New or empty result directory')
    parser.add_argument('--prepare-only', action='store_true', help='Verify hashes and image preparation without opening the board')
    parser.add_argument('--port', default='COM4')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('--output must be a new or empty directory')
    args.output.mkdir(parents=True, exist_ok=True)
    frozen_path = DATA / 'threshold_far_1pct.json'
    threshold = load_json(frozen_path)
    if (threshold['target_far'] != 0.01 or threshold['threshold'] != 0.18536346591811334
            or threshold['model_sha256'] != EXPECTED_MODEL or digest(args.detector.read_bytes()) != EXPECTED_DETECTOR):
        raise ValueError('Frozen threshold, model or detector mismatch')
    prepared, split_sha, historical = prepare(args.repo, args.source, session(args.detector))
    inputs = [record for group in prepared for record, _ in group]
    source_counts = {m: sum(r['method'] == m and r['source_status'] == 'available' for r in inputs) for m in METHODS.values()}
    for folder, method in METHODS.items():
        formal_count = load_json(args.repo / V2 / 'formal' / folder / 'summary.json')['attacked']
        if source_counts[method] != formal_count:
            raise ValueError(f'{method} PNG count differs from official V2 summary')
    save_json(args.output / 'input_audit.json', {
        'git_commit': subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip(),
        'development_manifest_sha256': split_sha, 'detector_sha256': EXPECTED_DETECTOR,
        'model_sha256': EXPECTED_MODEL, 'threshold': threshold['threshold'],
        'threshold_sha256': digest(frozen_path.read_bytes()), 'original_thresholds': historical['thresholds'],
        'attack_images_verified': source_counts, 'inputs': inputs,
    })
    print(f'Input audit complete: {source_counts}, {sum(r["detection_status"] == "ok" for r in inputs)} successful crops', flush=True)
    if args.prepare_only:
        return
    with (args.output / 'serial.jsonl').open('w', encoding='utf-8') as log:
        board, port, status = connect(args.port, 20, log)
        try:
            save_json(args.output / 'board_status.json', status)
            print(f'Connected to {port}, model hash verified', flush=True)
            rows = measure(board, port, prepared, args.output)
            save_json(args.output / 'board_status_after.json', board.status())
        finally:
            board.close()
    save_json(args.output / 'run_summary.json', {'rows': len(rows), 'successful': sum(r['execution_status'] == 'ok' for r in rows)})


if __name__ == '__main__':
    main()
