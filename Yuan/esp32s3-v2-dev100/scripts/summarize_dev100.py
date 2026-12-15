"""Verify and summarize V2 hardware scores against the official five models."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from experiment_io import load_csv, load_json, write_csv
from measure_dev100 import DATA, METHODS, ROOT, V2

BOARD = 'mobilefacenet_esp32s3_int8'
MODELS = ('arcface', 'facenet', 'adaface', 'mobilefacenet', 'magface', BOARD)
METHOD_NAMES = tuple(METHODS.values())
LATENCIES = ('inference_ms', 'host_round_trip_ms', 'read_to_result_ms')


def optional_score(value):
    if value == '' or value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Invalid cosine')
    return result


def thresholds_data(audit, data_dir):
    frozen = load_json(DATA / 'threshold_far_1pct.json')
    status = load_json(data_dir / 'board_status.json')
    if (frozen['target_far'] != 0.01 or audit['threshold'] != frozen['threshold']
            or audit['model_sha256'] != status['model_sha256'] or status['model_sha256'] != frozen['model_sha256']
            or not status['model_hash_verified'] or status['runtime_mode'] != 'single_core'):
        raise ValueError('Board/calibration mismatch')
    return {**audit['original_thresholds'], BOARD: frozen['threshold']}, frozen


def checked_board_rows(audit, data_dir):
    rows = load_csv(data_dir / 'board_results.csv')
    indexed = {(r['identity_id'], r['method']): r for r in rows}
    if len(rows) != 400 or len(indexed) != 400 or len(audit['inputs']) != 400:
        raise ValueError('Expected exactly four records for each of the 100 identities')
    for item in audit['inputs']:
        row = indexed[item['identity_id'], item['method']]
        if row.get('image_sha256', '') != item.get('image_sha256', ''):
            raise ValueError('Input SHA-256 does not match audit')
    results = []
    first_timestamp = None
    with (data_dir / 'serial.jsonl').open(encoding='utf-8') as handle:
        for raw in handle:
            message = json.loads(raw)
            if first_timestamp is None:
                first_timestamp = message['host_time_ns']
            line = message['line']
            if line.startswith('{'):
                event = json.loads(line)
                if event.get('event') == 'result':
                    results.append(event)
    successful = [r for r in rows if r['execution_status'] in ('ok', 'inference_only')]
    if len(results) != len(successful):
        raise ValueError(f'Serial result count mismatch: {len(results)} vs {len(successful)}')
    for row, result in zip(successful, results, strict=True):
        if (result['sample_id'] != f'{row["sample_id"]}_{row["method"]}'
                or result['image_crc32'] != int(row['image_crc32'])
                or result['inference_ms'] != float(row['inference_ms'])
                or result.get('cosine_similarity') != optional_score(row['cosine_similarity'])):
            raise ValueError(f'Serial log differs from CSV for {result["sample_id"]}')
    timestamp = datetime.fromtimestamp(first_timestamp / 1e9, timezone(timedelta(hours=8)))
    return rows, indexed, timestamp.date().isoformat()


def score_record(identity, method, model, threshold, clean, attack, status):
    return {'identity_id': identity, 'method': method, 'model': model, 'threshold': threshold,
            'execution_status': status, 'clean_cosine': clean, 'adv_cosine': attack,
            'cosine_drop': clean - attack if clean is not None and attack is not None else None,
            'clean_accepted': clean >= threshold if clean is not None else None,
            'adv_accepted': attack >= threshold if attack is not None else None,
            'success': clean >= threshold > attack if clean is not None and attack is not None else None}


def combine_scores(official, hardware, thresholds):
    combined = []
    for row in official:
        identity, method, model = (row[key] for key in ('identity_id', 'method', 'model'))
        current = score_record(identity, method, model, thresholds[model], optional_score(row['clean_cosine']),
                               optional_score(row['adv_cosine']), row['status'])
        if current['success'] is not None and current['success'] != (row['success'] == 'True'):
            raise ValueError(f'Official success flag mismatch for {identity} {method} {model}')
        combined.append(current)
    identities = sorted({r['identity_id'] for r in official})
    if len(identities) != 100 or len(official) != 100 * 2 * 5:
        raise ValueError('Official comparison cohort is incomplete')
    for method in METHOD_NAMES:
        for identity in identities:
            reference = hardware[identity, 'reference']
            clean = hardware[identity, 'clean']
            attack = hardware[identity, method]
            row = score_record(identity, method, BOARD, thresholds[BOARD], optional_score(clean.get('cosine_similarity')),
                               optional_score(attack.get('cosine_similarity')), attack['execution_status'])
            row.update(attack_png_status=attack['source_status'], attack_detection_status=attack['detection_status'],
                       reference_detection_status=reference['detection_status'], clean_detection_status=clean['detection_status'],
                       attack_error=attack['execution_error'], **{key: attack.get(key, '') for key in LATENCIES})
            combined.append(row)
    return combined


def average(values):
    return float(np.mean(values)) if values else None


def metrics(rows):
    evaluable = [r for r in rows if r['success'] is not None]
    clean_pass = [r for r in evaluable if r['clean_accepted']]
    successes = sum(r['success'] for r in evaluable)
    return {'cohort_n': len(rows), 'evaluable_n': len(evaluable), 'clean_pass_n': len(clean_pass), 'success_n': successes,
            'evaluable_asr': successes / len(evaluable) if evaluable else None,
            'conditional_asr': successes / len(clean_pass) if clean_pass else None,
            **{key + '_mean': average([r[key] for r in evaluable]) for key in ('clean_cosine', 'adv_cosine', 'cosine_drop')}}


def latency_table(rows):
    summaries = []
    for method in ('reference', 'clean', *METHOD_NAMES):
        measured = [r for r in rows if r['method'] == method and r['execution_status'] in ('ok', 'inference_only')]
        for metric in LATENCIES:
            values = np.array([float(r[metric]) for r in measured])
            if not len(values):
                continue
            summaries.append({'method': method, 'metric': metric, 'unit': 'ms', 'n': len(values),
                              'mean': float(values.mean()), 'p50': float(np.median(values)),
                              'p95': float(np.percentile(values, 95)), 'min': float(values.min()),
                              'max': float(values.max()), 'std_population': float(values.std())})
    return summaries


def rate(row, metric='conditional_asr'):
    denominator = row['clean_pass_n' if metric == 'conditional_asr' else 'evaluable_n']
    return f'{row["success_n"]}/{denominator}（{row[metric]:.1%}）' if denominator else 'N/A'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--data', type=Path, default=DATA, help='Directory with board CSV and original serial log')
    parser.add_argument('--output', type=Path, required=True, help='New or empty directory for recomputed results')
    args = parser.parse_args()
    out_dir = args.output
    if out_dir.exists() and any(out_dir.iterdir()):
        parser.error('--output must be a new or empty directory')
    out_dir.mkdir(parents=True, exist_ok=True)
    v2 = args.repo / V2
    audit = load_json(args.data / 'input_audit.json')
    thresholds, frozen = thresholds_data(audit, args.data)
    rows, hardware, date = checked_board_rows(audit, args.data)
    official_path = v2 / 'analysis/per_identity_scores.csv'
    official = [r for r in load_csv(official_path) if r['method'] in METHOD_NAMES]
    combined = combine_scores(official, hardware, thresholds)
    official_joint = set(load_json(v2 / 'analysis/common_cohort.json')['joint_all_methods_evaluable'])
    key = {(r['identity_id'], r['method'], r['model']): r for r in combined}
    same_cohort = {identity for identity in official_joint if all(
        key[identity, method, model]['success'] is not None and key[identity, method, model]['clean_accepted']
        for method in METHOD_NAMES for model in MODELS)}

    summary = []
    official_metrics = {(r['method'], r['model']): r for r in load_csv(v2 / 'analysis/model_method_metrics.csv')}
    for method in METHOD_NAMES:
        for model in MODELS:
            group = [r for r in combined if r['model'] == model and r['method'] == method]
            out = metrics(group)
            if model != BOARD:
                reference = official_metrics[method, model]
                ref_joint = metrics([r for r in group if r['identity_id'] in official_joint])
                expected = (out['evaluable_n'], out['clean_pass_n'], out['success_n'], ref_joint['cohort_n'], ref_joint['success_n'])
                actual = tuple(int(reference[k]) for k in ('attacked_evaluable', 'eligible_n', 'success_all', 'joint_n', 'joint_success'))
                if expected != actual:
                    raise ValueError(f'Official metrics do not reproduce: {method} {model}')
            summary.extend([
                dict(method=method, model=model, cohort='all_available', threshold=thresholds[model], **out),
                dict(method=method, model=model, cohort='six_model_common', threshold=thresholds[model],
                     **metrics([r for r in group if r['identity_id'] in same_cohort])),
            ])

    paired = []
    for method in METHOD_NAMES:
        candidates = sorted({r['identity_id'] for r in combined if r['method'] == method})
        for identity in candidates:
            esp, original = (key[identity, method, model] for model in (BOARD, 'mobilefacenet'))
            if not all(row['success'] is not None and row['clean_accepted'] for row in (esp, original)):
                continue
            paired.append({'method': method, 'identity_id': identity, 'in_six_model_common': identity in same_cohort,
                           'esp32_cosine': esp['adv_cosine'], 'original_cosine': original['adv_cosine'],
                           'esp32_minus_original_cosine': esp['adv_cosine'] - original['adv_cosine'],
                           'esp32_success': esp['success'], 'original_success': original['success']})
    timings = latency_table(rows)
    paired_summary = []
    rng = np.random.default_rng(20261202)
    for method in METHOD_NAMES:
        group = [r for r in paired if r['method'] == method]
        differences = np.array([int(r['esp32_success']) - int(r['original_success']) for r in group])
        bootstrap = rng.choice(differences, (20000, len(differences)), replace=True).mean(axis=1) * 100
        low, high = np.percentile(bootstrap, (2.5, 97.5))
        paired_summary.append({'method': method, 'n': len(group), 'esp32_success': sum(r['esp32_success'] for r in group),
                               'original_success': sum(r['original_success'] for r in group),
                               'esp32_only_success': int((differences == 1).sum()),
                               'original_only_success': int((differences == -1).sum()),
                               'difference_pp': float(differences.mean() * 100),
                               'bootstrap_95_low_pp': float(low), 'bootstrap_95_high_pp': float(high),
                               'mean_absolute_attack_cosine_difference': average([abs(r['esp32_minus_original_cosine']) for r in group])})
    common_path = out_dir / 'common_cohort.csv'
    write_csv(common_path, [{'identity_id': name, 'six_model_common': name in same_cohort} for name in sorted(official_joint)])
    fields = list(dict.fromkeys(k for row in combined for k in row))
    write_csv(out_dir / 'per_identity_comparison.csv', [{k: row.get(k) for k in fields} for row in combined])
    write_csv(out_dir / 'model_comparison.csv', summary)
    write_csv(out_dir / 'mobilefacenet_paired.csv', paired)
    write_csv(out_dir / 'mobilefacenet_paired_summary.csv', paired_summary)
    write_csv(out_dir / 'latency_summary.csv', timings)

    clean_rows = [r for r in rows if r['method'] == 'clean' and r['execution_status'] == 'ok']
    clean_accept = sum(float(r['cosine_similarity']) >= thresholds[BOARD] for r in clean_rows)
    final = {'board_model_sha256': audit['model_sha256'], 'git_commit': audit['git_commit'],
             'original_scores_sha256': hashlib.sha256(official_path.read_bytes()).hexdigest(),
             'board_threshold': thresholds[BOARD], 'target_far': frozen['target_far'], 'defined_identities': 100,
             'clean_completed': len(clean_rows), 'clean_accepted': clean_accept, 'original_joint_n': len(official_joint),
             'six_model_common_n': len(same_cohort), 'png_count': audit['attack_images_verified'],
             'board_attack_results': [r for r in summary if r['model'] == BOARD],
             'completed_uart_results': sum(r['execution_status'] in ('ok', 'inference_only') for r in rows)}
    (out_dir / 'summary.json').write_text(json.dumps(final, indent=2) + '\n', encoding='utf-8')

    lines = [
        '# ESP32-S3 實板與原五模型的 V2 Development 100 比較', '',
        f'實測日期為 {date}（台灣時間）。ESP32-S3 N16R8 經 {rows[0]["port"]} 連線，使用同一個單核 INT8 韌體。', '',
        f'ESP32-S3 門檻為 `{thresholds[BOARD]:.17g}`，模型 SHA-256 為 `{audit["model_sha256"]}`。'
        f'原五模型各用原報告的 FAR＝1% 操作點，來源提交為 `{audit["git_commit"]}`。', '',
        f'100 位身份中，PGD 與 MI-FGSM 分別有 {audit["attack_images_verified"]["PGD"]} 與 '
        f'{audit["attack_images_verified"]["MI-FGSM"]} 張原始 PNG。未生成的紀錄保留在逐筆表內。'
        f'板上乾淨配對完成 {len(clean_rows)}/100，通過 {clean_accept}/100。', '',
        '攻擊成功定義為乾淨照 cosine ≥ 門檻，且同一註冊照比對攻擊圖時 cosine < 門檻。'
        '可評估 ASR 以兩個分數都有效為分母，條件 ASR 再要求乾淨照通過門檻。'
        '一個身份的註冊特徵在板上重用，兩種方法皆讀取正式 V2 PNG。', '',
        f'原報告的共同集有 {len(official_joint)} 位身份。加入 ESP32-S3 並要求兩種攻擊均有有效分數、'
        f'乾淨照也通過各模型門檻後，剩 {len(same_cohort)} 位。共同集欄的成功率皆在這批相同身份上重算。', '',
        '| 方法 | 模型 | 可評估 ASR | 條件 ASR | 六模型共同集 ASR | 共同集 clean → adv | 平均下降 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for method in METHOD_NAMES:
        for model in MODELS:
            full, common = [r for r in summary if (r['method'], r['model']) == (method, model)]
            lines.append(f'| {method} | {model} | {rate(full, "evaluable_asr")} | {rate(full)} | {rate(common)} | '
                         f'{common["clean_cosine_mean"]:.4f} → {common["adv_cosine_mean"]:.4f} | {common["cosine_drop_mean"]:.4f} |')
    lines.extend(['', '## 同源 MobileFaceNet 的逐身份比較', ''])
    for r in paired_summary:
        lines.append(f'- {r["method"]} 在兩版乾淨照都通過且分數有效的 {r["n"]} 人中，ESP32-S3 成功 {r["esp32_success"]} 件，'
                     f'原版成功 {r["original_success"]} 件，差 {r["difference_pp"]:+.2f} 個百分點，'
                     f'95% bootstrap 區間 [{r["bootstrap_95_low_pp"]:+.2f}, {r["bootstrap_95_high_pp"]:+.2f}]。'
                     f'僅板上成功 {r["esp32_only_success"]} 件，僅原版成功 {r["original_only_success"]} 件。'
                     f'攻擊圖 cosine 平均絕對差為 {r["mean_absolute_attack_cosine_difference"]:.4f}。')
    lines.extend(['', 'Bootstrap 以身份為單位同步重抽兩版的結果，共 20,000 次，seed 為 20261202。區間屬探索性。'])
    lines.extend(['', '板上模型經 INT8 量化與算子移植，並獨立校準門檻。本次沿用各平台的前處理，'
                  '因此這是部署後整體差異的比較。', '', '## 實板耗時', '',
                  '| 方法 | 計時範圍 | n | Mean (ms) | P50 | P95 | Min | Max |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    for r in timings:
        lines.append(f'| {r["method"]} | {r["metric"]} | {r["n"]} | {r["mean"]:.3f} | {r["p50"]:.3f} | '
                     f'{r["p95"]:.3f} | {r["min"]:.3f} | {r["max"]:.3f} |')
    lines.extend(['', '`inference_ms` 只計板上模型執行。`host_round_trip_ms` 包含 USB 傳圖、板上執行及回傳。'
                  '`read_to_result_ms` 是預先量測的電腦讀圖、偵測、對齊時間與 USB 往返時間之和。'
                  '延遲統計涵蓋這一批的不同照片，每張各量一次。原五模型報告的階段耗時包含不同工作，'
                  '單張同口徑延遲為 N/A。', '',
                  f'固定門檻在 Windows INT8 模擬的校準集 FAR 為 {frozen["dev_train"]["far"]:.3%}，'
                  f'獨立校準保留集為 {frozen["held_out_calibration_dev_test"]["far"]:.3%}。'
                  '本次實板 V2 比對使用同身份照片，評估的是攻擊成功率。', '',
                  '量測與統計重算的指令請見 README。'
                  '輸入檔名及其雜湊、模型和偵測器雜湊記在 `input_audit.json`，原始板上回覆在 `serial.jsonl`。'])
    (out_dir / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(final, indent=2), flush=True)


if __name__ == '__main__':
    main()
