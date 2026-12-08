"""Post-seal numerical verification, with independent BA speed and literal interval scans.

C3D reader is shared with the accepted source pipeline; numerical calculations are not.
No new Score association is inspected or estimated.
"""
import argparse
import itertools
import math
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import pandas as pd
from scipy import signal

from reproduction_io import UNIT, source, sha, load, dump, verify_archive, new_archive, seal, snapshot
from performance_motion_sources import point_data, verify_unchanged


def reference_segments(speed, fs, threshold, minimum, gap):
    flags = [float(s) > threshold for s in speed]
    for pass_number in (0, 1):
        original = flags[:]
        left = 0
        while left < len(flags):
            right = left+1
            while right < len(flags) and original[right] == original[left]:
                right += 1
            duration = (right-left)/fs
            if pass_number == 0 and not original[left] and left > 0 and right < len(flags) and duration < gap-1e-12:
                flags[left:right] = [True]*(right-left)
            if pass_number == 1 and original[left] and duration < minimum-1e-12:
                flags[left:right] = [False]*(right-left)
            left = right
    return np.array(flags)


def check_recording(root, report, job, row, by, config):
    p, residual, meta = point_data(source(root, job['path']))
    assert meta['fs'] == job['fs'] and meta['length_to_mm'] == job['length_to_mm']
    ix = []
    try:
        for marker in (1, 2, 3):
            labels = {f'M{marker}', f'MOS{marker}'} if job['system'] == 'Vicon' else {f'M{marker}'}
            hits = [i for i, label in enumerate(meta['labels']) if label.split(':')[-1] in labels]
            if len(hits) != 1:
                raise ValueError('MOUSE_MARKER_MISSING_OR_AMBIGUOUS')
            ix.append(hits[0])
        fs = job['fs']; lo = int(job['start_1based'])-1
        hi = lo+math.ceil(fs*config['tasks'][job['task']]-1e-8)
        if hi > len(p):
            raise ValueError('WINDOW_UNAVAILABLE')
        raw, r = p[lo:hi, ix], residual[lo:hi, ix]
        if not np.isfinite(raw).all() or not np.isfinite(r).all() or (r < 0).any():
            raise ValueError('INVALID_MOUSE_MARKER_IN_WINDOW')
    except ValueError as exc:
        assert row['status'] == 'NOT_AVAILABLE'
        assert all(by[job['job_id'], th]['low_speed_fraction'] is None for th in config['thresholds_mm_s'])
        return dict(job_id=job['job_id'], passed=True, available=False, reason=str(exc))
    assert row['status'] == 'COMPUTED_PROVISIONAL' and row['marker_indices'] == ix
    assert [lo, hi] == row['raw_indices'] == job['raw_indices']
    assert row['interval_indices'] == [lo, hi-1]
    b, a = signal.butter(2, config['filter']['cutoff_hz'], fs=fs)
    center = (raw[:, :, :2].sum(axis=1)/3)*meta['length_to_mm']
    filtered = signal.filtfilt(b, a, center, axis=0, padtype='odd', padlen=9)
    speed = np.sqrt(((filtered[1:]-filtered[:-1])**2).sum(axis=1))*fs
    archive = np.load(report/'trials'/job['job_id']/'speed.npz')
    np.testing.assert_allclose(archive['speed_mm_s'], speed, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(archive['centroid_xy_mm'], filtered, rtol=1e-8, atol=1e-8)
    assert archive['raw_indices'].tolist() == [lo, hi]
    assert row['exposure_s'] == (hi-lo-1)/fs
    assert row['coverage_fraction'] == (hi-lo-1)/(hi-lo)
    segments = load(report/'trials'/job['job_id']/'segments.json')
    assert len(segments) == len(config['thresholds_mm_s'])
    for z in segments:
        # Compare masks on the stored production speed to avoid threshold rounding
        # ambiguity while independently verifying the speed above at strict tolerance.
        values = archive['speed_mm_s']
        mask = reference_segments(values, fs, z['threshold_mm_s'], config['minimum_move_s'], config['merge_low_gap_s'])
        fraction = float(sum(not value for value in mask)/len(mask))
        median = float(np.median(values[mask])) if mask.any() else None
        assert z['low_speed_fraction'] == fraction and z['moving_speed_median'] == median
        summary = by[job['job_id'], z['threshold_mm_s']]
        assert summary['low_speed_fraction'] == fraction and summary['moving_speed_median'] == median
        cursor = lo
        for segment in z['segments']:
            left, right = segment['raw_interval']
            assert left == cursor and right > left
            assert segment['duration_s'] == (right-left)/fs
            assert segment['time_interval_s'] == [left/fs, right/fs]
            assert segment['censored'] == (left == lo or right == hi-1)
            states = mask[left-lo:right-lo]
            assert states.all() if segment['state'] == 'moving' else not states.any()
            cursor = right
        assert cursor == hi-1
        assert summary['subject'] == job['subject'] and summary['task'] == job['task']
    return dict(job_id=job['job_id'], passed=True, available=True,
        max_abs_speed_error_mm_s=float(np.max(np.abs(speed-archive['speed_mm_s']))))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--report', required=True); ap.add_argument('--report-seal', required=True)
    ap.add_argument('--output', type=Path, required=True); a = ap.parse_args()
    root = a.data_root.absolute()
    if not a.output.absolute().is_relative_to(root/'6.Reproducibility'):
        raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    out = new_archive(root, a.output)
    try:
        report = source(root, a.report); verify_archive(report, a.report_seal)
        assert load(report/'run.json')['status'] == 'MOTION_TIME_STRUCTURE_FEASIBILITY_COMPLETE'
        config = load(report/'analysis_config.json'); manifest = load(report/'source_manifest.json')
        assert config['score_gate'] == 'CLOSED_NO_INDEPENDENT_THRESHOLD_VALIDATION'
        records = load(report/'recordings.json'); summaries = load(report/'threshold_sensitivity.json')
        assert len(records) == len(manifest['jobs'])
        assert len({r['job_id'] for r in records}) == len(records)
        assert all('Score' not in r for r in records+summaries)
        assert len(summaries) == len(records)*6
        by = {(r['job_id'], r['threshold_mm_s']):r for r in summaries}
        assert len(by) == len(summaries)
        records_by = {r['job_id']:r for r in records}
        checks = []
        for i, job in enumerate(manifest['jobs'], 1):
            checks.append(check_recording(root, report, job, records_by[job['job_id']], by, config))
            if i % 25 == 0:
                print('POSTSEAL_INDEPENDENT_CHECKPOINT '+str(i), flush=True)
        slots = load(report/'score_association_slots.json')
        assert len(slots) == 8 and len({(r['task'], r['metric']) for r in slots}) == 8
        assert all(r['family'] == 8 and r['status'] == 'NOT_ASSESSED_THRESHOLD_UNVALIDATED'
                   and 'coefficients' not in r for r in slots)
        pairs = load(report/'similar_dispersion_pairs.json')
        expected_pairs = set()
        for task in config['tasks']:
            valid = [r for r in records if r['task'] == task and r['status'] == 'COMPUTED_PROVISIONAL'
                     and r['heading_area'] is not None and r['heading_area'] > 0]
            for x, y in itertools.combinations(valid, 2):
                if (x['subject'], x['condition']) != (y['subject'], y['condition']):
                    continue
                if max(x['heading_area'], y['heading_area'])/min(x['heading_area'], y['heading_area']) <= 1.10:
                    for th in config['thresholds_mm_s']:
                        expected_pairs.add((x['job_id'], y['job_id'], th))
        assert expected_pairs == {(r['job_a'], r['job_b'], r['threshold_mm_s']) for r in pairs}
        for r in pairs:
            x, y = by[r['job_a'], r['threshold_mm_s']], by[r['job_b'], r['threshold_mm_s']]
            assert r['low_speed_fraction_abs_difference'] == abs(x['low_speed_fraction']-y['low_speed_fraction'])
            if x['moving_speed_median'] is not None and y['moving_speed_median'] is not None:
                assert r['moving_speed_median_abs_difference'] == abs(x['moving_speed_median']-y['moving_speed_median'])
            else:
                assert r['moving_speed_median_abs_difference'] is None
        image_checks = []
        import matplotlib.image as mpimg
        report_text = (report/'REPORT.html').read_text(encoding='utf-8')
        assert '\ufffd' not in report_text and '標記群質心速度' in report_text
        for p in (report/'figures').glob('*.png'):
            pixels = mpimg.imread(p)
            assert np.std(pixels[:, :, :3]) > .01
            svg = p.with_suffix('.svg').read_text(encoding='utf-8')
            assert '<svg' in svg and '<text' in svg and f'figures/{p.name}' in report_text
            image_checks.append(dict(name=p.name, passed=True, pixel_sd=float(np.std(pixels[:, :, :3]))))
        assert len(image_checks) == 16
        # Recompute every identifiability decision from frozen long-form tables.
        perturbations = load(report/'perturbation_sensitivity.json')
        for r in records:
            if r['status'] != 'COMPUTED_PROVISIONAL':
                continue
            values = [by[r['job_id'], th] for th in config['thresholds_mm_s']]
            span = max(v['low_speed_fraction'] for v in values)-min(v['low_speed_fraction'] for v in values)
            assert span == r['low_speed_fraction_span']
            noise = [n for n in perturbations if n['job_id'] == r['job_id'] and n['perturbation'] != 'boundary_trim']
            max_noise = max(abs(n['fraction_difference']) for n in noise)
            assert max_noise == r['low_speed_fraction_noise_max_difference']
            stable = span <= .10 and max_noise <= .05
            assert (r['low_speed_fraction_identifiability'] == 'STABLE_IN_ASSUMED_GRID') == stable
            medians = [v['moving_speed_median'] for v in values]
            relative = (max(medians)-min(medians))/np.median(medians) if all(v is not None for v in medians) and np.median(medians) > 0 else None
            assert relative == r['moving_speed_median_relative_span']
        dump(out/'checks.json', checks)
        dump(out/'report_checks.json', dict(passed=True, score_gate_checked=True, recording_grain=True,
            same_dispersion_complete_pairs=True, identifiability_recomputed=True, images=image_checks,
            numerical_oracle='Independent BA filter and literal run scan; shared accepted C3D reader'))
        dump(out/'inputs_after.json', verify_unchanged(root, manifest))
        for ref in load(report/'references.json'):
            verify_archive(source(root, ref['path']), ref['seal_sha256'])
        for item in load(report/'static_reference_inventory.json'):
            assert snapshot(source(root, item['path'])) == {k:item[k] for k in ('sha256', 'size', 'mtime_ns')}
        verify_archive(report, a.report_seal)
        # Verify the exact numerical sources used, while allowing unrelated concurrent work.
        frozen = load(report/'code_version.json')['tools']
        numerical_files = ('motion_time_structure.py', 'motion_time_structure_run.py', 'performance_motion.py',
            'angle_emg_score.py', 'performance_motion_sources.py', 'timing.py', 'reproduction_io.py')
        for file in numerical_files:
            assert sha(UNIT/'tools'/file) == frozen['tools/'+file]
            assert sha(report/'code'/file) == frozen['tools/'+file]
        dump(out/'frozen_numerical_source_checks.json', dict(passed=True,
            files={file:sha(UNIT/'tools'/file) for file in numerical_files},
            unrelated_concurrent_work_not_modified=True))
        for file in ('motion_time_structure.py', 'motion_time_structure_run.py', 'motion_time_structure_validate.py'):
            shutil.copyfile(UNIT/'tools'/file, out/file)
        shutil.copyfile(UNIT/'verification/motion_time_structure/VERIFY_02.md', out/'VERIFY_02.md')
        shutil.copyfile(UNIT/'verification/motion_time_structure/METHOD_INVENTORY.md', out/'METHOD_INVENTORY.md')
        distributions = load(report/'descriptive_summary.json')
        table = []
        for task in config['tasks']:
            task_pairs = [p for p in pairs if p['task'] == task]
            unique = {(p['job_a'], p['job_b']) for p in task_pairs}
            fractions = [p['low_speed_fraction_abs_difference'] for p in task_pairs]
            table.append(dict(task=task, similar_dispersion_recording_pairs=len(unique),
                candidate_pair_threshold_rows=len(task_pairs),
                fraction_difference_min=min(fractions, default=None),
                fraction_difference_max=max(fractions, default=None),
                nonzero_difference_rows=sum(v > 1e-12 for v in fractions),
                inference='PROVISIONAL_DESCRIPTION_ONLY_DEPENDENT_PAIRS'))
        answer = ['# 動作時間結構：本輪回答與驗收', '',
            '本輪完成的是工程驗收與暫定方法可行性分析。尚未通過獨立的速度門檻驗證，因此不進入新的 Score 關聯。', '',
            '## 分散量相近時，時間分配是否不同', '',
            '沿用既有 heading_area（手指相對滑鼠的分散面積），在同人、同任務、同條件內找面積比≤1.10的錄製配對。下表完整涵蓋六個事前候選門檻，不挑門檻。', '',
            pd.DataFrame(table).to_html(index=False), '',
            '非零差異表示同一操作定義下，分散面積相近仍可有不同低速停留比例；差異大小及移動段速度中位數必須對照全部門檻表。這些配對重複使用錄製，只是描述，不能當成獨立樣本推論。', '',
            'GridShot每人條件只有一次；同人同條件的相近分散重複配對不可估，不能補成零差異。', '',
            '## 是否伴隨 Score 變化', '',
            '目前不可回答。八項關聯全部為 NOT_ASSESSED_THRESHOLD_UNVALIDATED；不是沒有關聯，也不是不顯著。沒有依成績更換候選指標。', '',
            '缺乏獨立靜止真值及共同平移追蹤誤差上界，不能把候選分段說成已辨識的瞄準、修正、擊發或停穩。合成和假設雜訊的工程通過不替代方法核可。', '',
            '## 工程驗收與限制', '',
            f'封存後逐錄製核對 {len(checks)} 筆，速度採獨立 BA 濾波，片段採逐元素掃描；C3D reader沿用既驗工具，並非第二套獨立解碼器。', '',
            '逐筆核對速度單位、原索引、時間分母、片段邊界、錄製彙整、有效集合、相近分散配對與圖表；群聚模型以純合成資料對照statsmodels。來源及固定舊封存前後hash不變。', '',
            '原生fs、原20/150秒窗、無補值主集合及非必要標記獨立性均保留。候選門檻、假設雜訊、邊界裁切及不可辨識狀態未依結果改動。', '',
            '完整原值圖、調整後動作圖、PNG/SVG、錄製表、時序及敏感度見下方原封存報告。更正的繁中工程檢核為本階段 VERIFY_02.md；首份損壞文字檔保留，不覆寫。', '',
            f'[完整報告](../{report.name}/REPORT.html) · [錄製表](../{report.name}/recordings.csv) · [門檻敏感度](../{report.name}/threshold_sensitivity.csv)', '',
            f'報告 seal SHA-256：`{a.report_seal}`', '',
            '本階段 run.json 與 FINAL_HASHES.json 固定封存後獨立驗證；RUN.ps1保存重播命令，須使用新目錄。']
        (out/'ANSWER.md').write_text('\n'.join(answer), encoding='utf-8')
        def q(v): return "'"+str(v).replace("'", "''")+"'"
        command = '& '+q(sys.executable)+' -B '+q(Path(__file__).resolve())+' --data-root '+q(root)
        command += ' --report '+q(a.report)+' --report-seal '+q(a.report_seal)
        command += ' --output (Join-Path '+q(root)+" '6.Reproducibility/motion_time_structure_validation_REPLAY_NEW_NAME')"
        (out/'RUN.ps1').write_text('# Use a new stage\n'+command+'\n', encoding='utf-8')
        dump(out/'run.json', dict(status='PASS_MOTION_TIME_STRUCTURE_POSTSEAL_VALIDATION',
            report=a.report, report_seal_sha256=a.report_seal, all_recordings_checked=True,
            score_gate_closed=True, method_judge='PROVISIONAL', source_invariance=True,
            old_archives_invariance=True, numerical_shared_reader_disclosed=True))
        seal(out); print('POSTSEAL_VALIDATION_SEALED', flush=True)
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_SEE_NEW_VALIDATION_STAGE', flush=True)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
