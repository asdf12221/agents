#!/usr/bin/env python3
"""Score v1's archived behavior and separately audit genuine formatted outputs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import comb
from pathlib import Path
import re


OFF, FULL = 'crdt_no_geotest', 'spatial_crdt_full'
OPS = {'add_entity', 'link_alias', 'assert_frame_transform', 'assert_relation', 'retract_frame_dots',
       'retract_relation_dots', 'report_occlusion', 'resolve_blind_spot'}


def strict_json(raw):
    fence = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)```\s*', raw, re.I | re.S)
    def bad_constant(value):
        raise ValueError(value)
    try:
        return json.loads(fence[1] if fence else raw, parse_constant=bad_constant)
    except ValueError:
        return None


def classify(call, count):
    count['calls'] += 1
    data = strict_json(call.get('raw', ''))
    count['json_value'] += data is not None
    count['bare_arrays'] += isinstance(data, list)
    envelope = isinstance(data, dict) and isinstance(data.get('ops'), list)
    count['json_patch_envelope'] += envelope
    if envelope:
        valid = all(isinstance(op, dict) and isinstance(op.get('op'), str) and op['op'] in OPS
                    and isinstance(op.get('args'), dict) for op in data['ops'])
        count['strict_op_shape'] += valid
        count['strict_nonempty_patch'] += valid and bool(data['ops'])
    ops = call.get('v1_parsed_ops', [])
    count['v1_nonempty_patch'] += bool(ops)
    for op in ops:
        count['op_' + op['op']] += 1
        if op['op'] == 'add_entity' and op['args'].get('position_xy') is not None:
            count['position_xy_claims'] += 1


def explicit_answer(row):
    if 'error' in row:
        return ''
    candidates = [c.get('raw', '') for c in row['calls'] if c['role'] == 'final_answer']
    if not candidates and row['calls']:
        candidates = [row['calls'][-1].get('raw', '')]
    if not candidates:
        return ''
    text = candidates[-1]
    matches = [x.upper() for x in re.findall(r'(?im)^\s*(?:\*\*)?Final Answer\s*(?:\*\*)?\s*[:\-]\s*(?:\*\*)?\(?([A-F])\b', text)]
    if not matches:
        m = re.fullmatch(r'\s*\(?([A-F])\)?[.)]?\s*', text, re.I)
        matches = [m[1].upper()] if m else []
    return matches[0] if len(set(matches)) == 1 and matches[0] in row['options'] else ''


def compute(root, manifest):
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    data = [json.loads(line) for line in manifest.read_text().splitlines()]
    expected = {r['id']: r['answer'] for r in data}
    groups = defaultdict(dict)
    common = None
    for p in sorted(root.glob('shard-*/traces.jsonl')):
        config = json.loads(p.with_name('config.json').read_text())
        done = json.loads(p.with_name('done.json').read_text())
        keys = [r['id'] for r in data[config['start']:config['end']]]
        modes = config['modes']
        if config['manifest_sha256'] != sha:
            raise ValueError(f'Shard ran a different manifest: {p}')
        identity = (config['v1_source_sha256'], config['wrapper_sha256'], config['model'], config['agents'], modes)
        if common is not None and common != identity:
            raise ValueError(f'Shard configuration mismatch: {p}')
        common = identity
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        if done['expected_rows'] != len(rows) or [(r['sample_id'], r['mode']) for r in rows] != [(k, m) for k in keys for m in modes]:
            raise ValueError(f'Partial or misordered shard: {p}')
        for row in rows:
            sample, mode = row['sample_id'], row['mode']
            if mode in groups[sample] or row['ground_truth'] != expected[sample]:
                raise ValueError(f'Duplicate or wrong answer key: {sample}, {mode}')
            groups[sample][mode] = row
    if groups.keys() != expected.keys() or any(set(r) != set(common[4]) for r in groups.values()):
        raise ValueError('Incomplete coverage')
    phases = defaultdict(Counter)
    geometry, mode_accuracy, case_rows = Counter(), defaultdict(Counter), []
    for sid in expected:
        cohort = groups[sid]
        for mode, row in cohort.items():
            ac = mode_accuracy[mode]
            ac['n'] += 1
            ac['error'] += 'error' in row
            ac['v1_correct'] += bool(row.get('correct'))
            ans = explicit_answer(row)
            ac['explicit_output'] += bool(ans)
            ac['explicit_correct'] += ans == expected[sid]
        off, full = cohort[OFF], cohort[FULL]
        first = [c for c in off['calls'] if c['role'] == 'patch_round0']
        first_full = [c for c in full['calls'] if c['role'] == 'patch_round0']
        repair = [c for c in full['calls'] if c['role'] == 'patch_repair']
        for call in first:
            classify(call, phases['round0'])
        for call in repair:
            classify(call, phases['round1'])
        if [(c['agent'], c.get('raw')) for c in first] != [(c['agent'], c.get('raw')) for c in first_full]:
            geometry['different_round0'] += 1
        r0, final = off.get('num_geo_violations_round0'), full.get('num_geo_violations_final')
        geometry['round0_audited'] += r0 is not None
        geometry['round0_triggered'] += r0 is not None and r0 > 0
        geometry['queried'] += bool(repair)
        geometry['repair_calls'] += len(repair)
        if repair:
            if 'error' not in off and 'error' not in full:
                geometry['v1_wrong_to_correct'] += not off['correct'] and full['correct']
                geometry['v1_correct_to_wrong'] += off['correct'] and not full['correct']
            # Only an observed valid output can be counted as correct in the strict score.
            a, b = explicit_answer(off), explicit_answer(full)
            if a and b:
                geometry['eligible_answer_pairs'] += 1
                geometry['wrong_to_correct'] += a != expected[sid] and b == expected[sid]
                geometry['correct_to_wrong'] += a == expected[sid] and b != expected[sid]
            geometry['audit_improved'] += r0 is not None and final is not None and final < r0
            geometry['audit_fully_resolved'] += r0 is not None and r0 > 0 and final == 0
        case_rows.append({'id': sid, 'category': off['category'], 'gold': expected[sid],
                          'off': explicit_answer(off), 'full': explicit_answer(full),
                          'raw_v1_off': off.get('predicted_answer'), 'raw_v1_full': full.get('predicted_answer'),
                          'round0_violations': r0, 'final_violations': final, 'repair_calls': len(repair),
                          'round0_test_violations': {k: v['violations'] for k, v in off.get('audit_final', {}).get('tests', {}).items() if v['violations']},
                          'errors': {m: r['error'] for m, r in cohort.items() if 'error' in r}})
    wins, losses = geometry['wrong_to_correct'], geometry['correct_to_wrong']
    n = wins + losses
    p = min(1., 2. * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (2 ** n))
    return {'n': len(expected), 'manifest_sha256': sha, 'patches': phases, 'geometry': geometry,
            'accuracy': mode_accuracy, 'paired_question_answer_p': p, 'cases': case_rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign', type=Path)
    p.add_argument('manifest', type=Path)
    args = p.parse_args()
    print(json.dumps(compute(args.campaign, args.manifest), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
