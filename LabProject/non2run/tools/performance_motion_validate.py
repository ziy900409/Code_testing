"""Independent numerical replays, with raw-cell and source-window checks before sealing."""
import statistics
import argparse
from datetime import datetime
from pathlib import Path
import re
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import openpyxl
from scipy import stats
from scipy.signal import butter, filtfilt
import statsmodels.api as sm

from performance_motion_sources import point_data
from reproduction_io import load, source, verify_archive, new_archive, seal, sha


def model_oracle(frame, outcome, metric, adjusted=True, family=6):
    """Independent dummy design, CR1 library oracle and membership enumeration."""
    f = frame[np.isfinite(frame[outcome]) & np.isfinite(frame[metric])].copy()
    counts = f.groupby('subject').condition.agg(list)
    people = [s for s, cs in counts.items() if len(cs) >= 2 and 'B' in cs and len(set(cs)) >= 2]
    f = f[f.subject.isin(people)].reset_index(drop=True)
    g, n = len(people), len(f)
    if g < 6: return None, f
    x = f[metric] - f.groupby('subject')[metric].transform('mean')
    columns = [np.ones(n)]
    columns.extend((f.subject == s).to_numpy(float) for s in sorted(people)[1:])
    if adjusted:
        columns.extend((f.condition == c).to_numpy(float) for c in ('I', 'DA', 'HS') if c in set(f.condition))
    columns.append(x.to_numpy(float))
    X = np.column_stack(columns)
    k = X.shape[1]
    if np.linalg.matrix_rank(X) < k or n <= k: return None, f
    rest = X[:, :-1]
    rx = X[:, -1] - rest @ np.linalg.lstsq(rest, X[:, -1], rcond=None)[0]
    ry = f[outcome].to_numpy(float) - rest @ np.linalg.lstsq(rest, f[outcome], rcond=None)[0]
    if (rx @ rx <= 1e-20 or (x @ x)/(rx @ rx) >= 20
            or np.linalg.cond(X/np.linalg.norm(X, axis=0)) >= 1e8
            or np.linalg.norm(ry) <= 1e-10*max(1., np.linalg.norm(f[outcome]))):
        return None, f
    result = sm.OLS(f[outcome].to_numpy(float), X).fit(cov_type='cluster',
        cov_kwds={'groups':f.subject.to_numpy(), 'use_correction':True}, use_t=True)
    beta, covariance = result.params, result.cov_params()
    se = float(np.sqrt(max(0, covariance[-1, -1])))
    half = stats.t.ppf(1-.05/(2*family), g-1)*se
    return dict(beta=beta, covariance=covariance, ci=result.conf_int(),
        simultaneous=[beta[-1]-half, beta[-1]+half], p=float(result.pvalues[-1])), f


def validate_results(root, out):
    checks = []
    def check(label, call):
        try:
            call()
        except AssertionError as exc:
            checks.append(dict(check=label, passed=False, failure=str(exc), error=False))
        except Exception as exc:
            checks.append(dict(check=label, passed=False, failure=type(exc).__name__, error=True))
        else:
            checks.append(dict(check=label, passed=True, error=False))

    manifest = load(out/'source_manifest.json')
    config = load(out/'analysis_config.json')
    recordings = load(out/'recordings.json')
    frame = pd.DataFrame(recordings)
    score = pd.DataFrame(manifest['scores'])
    for metric in ('Score', 'accuracy', 'hittcount', 'heading_area', 'mr_angle_sd'):
        frame[metric] = pd.to_numeric(frame[metric], errors='coerce')
    for endpoint in ('Score', 'accuracy', 'hittcount'):
        score[endpoint] = pd.to_numeric(score[endpoint], errors='coerce')

    def source_cells():
        raw = openpyxl.load_workbook(source(root, 'All_Score.xlsx'), read_only=True, data_only=False)
        cached = openpyxl.load_workbook(source(root, 'All_Score.xlsx'), read_only=True, data_only=True)
        try:
            for row in manifest['score_cells']:
                for evidence in row['cells'].values():
                    a = raw[row['sheet']][evidence['cell']]
                    b = cached[row['sheet']][evidence['cell']]
                    assert (a.value, a.data_type, b.value) == (evidence['value'], evidence['type'], evidence['cache'])
        finally:
            raw.close(); cached.close()
    check('All original score cells/types/caches/locations independently reread', source_cells)

    def score_lineage():
        # Enumerate original cells independently of production source assembly/pairing.
        aliases = {'SamllFlick':'SmallFlick','SamllTrack':'SmallTrack'}
        jobs = manifest['jobs']
        tasks = {j['task'] for j in jobs}
        expected = {}
        for r in manifest['score_cells']:
            task = aliases.get(r['sheet'],r['sheet'])
            if task not in tasks: continue
            f = {k:v['value'] for k,v in r['cells'].items()}
            person = manifest['identity_mapping'][f['subject']]
            key = person,task,f['mouse'],int(f['trial'])
            assert key not in expected
            endpoints = {}
            for name in ('Score','accuracy','hittcount'):
                cell = r['cells'].get(name)
                value = None if cell is None else cell['cache'] if cell['type'] == 'f' else cell['value']
                if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value): value = None
                if value is not None and name == 'accuracy' and not 0 <= value <= 100: value = None
                if value is not None and name == 'hittcount' and (value < 0 or value != int(value)): value = None
                endpoints[name] = value
            expected[key] = (endpoints,r['sheet'],r['excel_row'])
        actual = {(s['subject'],s['task'],s['condition'],int(s['capture_trial'])):s for s in manifest['scores']}
        assert set(actual) == set(expected)
        for key,(values,sheet,excel_row) in expected.items():
            s = actual[key]
            for name,value in values.items(): np.testing.assert_equal(s[name],value)
            assert s['score_source']['sheet'] == sheet and s['score_source']['excel_row'] == excel_row
        for j in jobs:
            trial = j['staging_trial'] if j['system'] == 'Cortex' and j['task'] == 'GridShot' else j['capture_trial']
            key = j['subject'],j['task'],j['condition'],int(trial)
            matches = [v for v in jobs if (v['subject'],v['task'],v['condition'],
                int(v['staging_trial'] if v['system'] == 'Cortex' and v['task'] == 'GridShot' else v['capture_trial'])) == key]
            assert len(matches) == 1
            s = j['score_evidence']
            assert s is not None and key in expected
            values,sheet,excel_row = expected[key]
            assert s['score_source']['sheet'] == sheet and s['score_source']['excel_row'] == excel_row
            row = next(r for r in recordings if r['job_id'] == j['job_id'])
            for name,value in values.items(): np.testing.assert_equal(row[name],value)
        assert config['families'] == dict(A1=8,A2=12,B1=12,B2=18,B3=24)
    check('Original endpoint extraction, global identities and capture/GridShot pairing independently enumerated', score_lineage)

    def master():
        assert len(frame) == len(manifest['jobs'])
        assert not frame.duplicated(['subject', 'task', 'condition', 'capture_trial']).any()
        assert set(frame.job_id) == {j['job_id'] for j in manifest['jobs']}
    check('Master recording universe and no row inflation', master)
    if (out/'REPORT.html').is_file():
        def report_links():
            page = (out/'REPORT.html').read_text(encoding='utf-8')
            assert all((out/name).is_file() for name in re.findall(r'(?:href|src)="([^"]+)"', page))
            acceptance = load(out/'report_acceptance.json')
            assert acceptance['glyphs'] and acceptance['png_nonblank'] and acceptance['all_links_resolved']
        check('Sealed report links and figure/glyph acceptance', report_links)

    for model in load(out/'models.json'):
        def replay_model(model=model):
            task, outcome, metric = model['task'], model['outcome'], model['metric']
            assert model['family'] == (8 if outcome == 'Score' else 12)
            data = frame[frame.task == task]
            oracle, subset = model_oracle(data, outcome, metric, family=model['family'])
            actual_set = pd.read_csv(out/'models'/model['key']/'subset.csv')
            assert set(actual_set.trial) == set(subset.trial)
            assert (oracle is not None) == (model['status'] == 'ESTIMATED')
            if oracle:
                np.testing.assert_allclose([v['estimate'] for v in model['coefficients'].values()],
                                           oracle['beta'], rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(model['covariance'], oracle['covariance'], rtol=1e-9, atol=1e-8)
                coefficient = model['coefficients'][metric+'_W']
                np.testing.assert_allclose([coefficient['ci_low'], coefficient['ci_high']], oracle['ci'][-1],
                                          rtol=1e-9, atol=1e-8)
                np.testing.assert_allclose([coefficient['simultaneous_ci_low'], coefficient['simultaneous_ci_high']],
                                          oracle['simultaneous'], rtol=1e-9, atol=1e-8)
                np.testing.assert_allclose(coefficient['p'], oracle['p'], rtol=1e-8, atol=1e-9)
                np.testing.assert_allclose(coefficient['p_bonferroni'], min(1.,oracle['p']*model['family']),rtol=1e-8,atol=1e-9)
        check('Model and subset '+model['key'], replay_model)

    for model in load(out/'sensitivities.json'):
        def replay_sensitivity(model=model):
            outcome, metric = model['outcome'], model['metric']
            _, base = model_oracle(frame[frame.task == model['task']], outcome, metric, family=model['family'])
            label = model['sensitivity']
            adjusted = label != 'unadjusted'
            if label == 'condition_mean_same_set':
                data = base.groupby(['subject', 'system', 'task', 'condition'], as_index=False)[[outcome, metric]].mean()
            elif label in ('Vicon', 'Cortex'): data = base[base.system == label]
            elif label.startswith('leave_out_'): data = base[base.subject != label.removeprefix('leave_out_')]
            else: data = base
            oracle, _ = model_oracle(data, outcome, metric, adjusted, model['family'])
            assert (oracle is not None) == (model['status'] == 'ESTIMATED')
            if oracle:
                np.testing.assert_allclose(model['covariance'], oracle['covariance'], rtol=1e-9, atol=1e-8)
                np.testing.assert_allclose([v['estimate'] for v in model['coefficients'].values()],
                                          oracle['beta'], rtol=1e-9, atol=1e-9)
        check('Sensitivity '+model['key']+' '+model['sensitivity'], replay_sensitivity)

    for result in load(out/'contrasts.json'):
        def replay_contrast(result=result):
            task, metric, comparator = result['task'], result['metric'], result['comparator']
            data = score if metric in ('Score', 'accuracy', 'hittcount') else frame
            f = data[(data.task == task) & np.isfinite(data[metric])]
            grouped = f.groupby(['subject', 'condition'])[metric].agg(['mean', 'size'])
            if result['set'] == 'complete_expected_trials':
                grouped = grouped[grouped['size'] == manifest['expected_trials'][task]]
            means = grouped['mean'].unstack()
            pairs = means.reindex(columns=['B', comparator]).dropna()
            d = pairs.B - pairs[comparator]
            assert result['n_pairs'] == len(d)
            expected_family = 12 if metric == 'Score' else 18 if metric in ('accuracy', 'hittcount') else 24
            assert result['family'] == expected_family
            assert result['noninferiority_status'] == 'NOT_ASSESSED_NO_MARGIN'
            stored = pd.read_csv(out/'contrasts'/f'{task}_{metric}'/f'{comparator}_{result["set"]}_pairs.csv')
            assert set(stored.subject) == set(pairs.index)
            if len(stored):
                np.testing.assert_allclose(stored.set_index('subject').difference.sort_index(),d.sort_index(),rtol=1e-9,atol=1e-9)
            if len(d): np.testing.assert_allclose(result['mean_difference'], d.mean(), rtol=1e-9, atol=1e-9)
            if result['status'] == 'ESTIMATED':
                np.testing.assert_allclose(result['p'], stats.ttest_1samp(d, 0).pvalue, rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(result['p_bonferroni'],min(1.,stats.ttest_1samp(d,0).pvalue*expected_family),rtol=1e-9,atol=1e-9)
                half = stats.t.ppf(1-.05/(2*expected_family), len(d)-1)*stats.sem(d)
                np.testing.assert_allclose([result['simultaneous_ci_low'], result['simultaneous_ci_high']],
                                          [d.mean()-half, d.mean()+half], rtol=1e-9, atol=1e-9)
        check('Contrast '+result['task']+' '+result['metric']+' '+result['comparator']+' '+result['set'], replay_contrast)

    def repeats():
        summaries = load(out/'repeatability.json')
        for row in summaries:
            data = score[(score.subject == row['subject']) & (score.task == row['task']) & (score.condition == row['condition'])]
            available = row['endpoint'] != 'hittcount' or row['task'] in ('LargeFlick','SmallFlick')
            data = data[np.isfinite(data[row['endpoint']])] if available else data.iloc[:0]
            data = data.sort_values('capture_trial')
            values = list(data[row['endpoint']])
            assert row['values'] == values and row['n_trials'] == len(values)
            assert row['capture_trials'] == list(data.capture_trial)
            assert row['complete'] == (len(values) == manifest['expected_trials'][row['task']] and
                set(data.capture_trial) == set(range(1,manifest['expected_trials'][row['task']]+1)))
            if values: np.testing.assert_allclose(row['mean'],statistics.mean(values),rtol=1e-9,atol=1e-9)
            if row['task'] == 'GridShot':
                assert row['sd'] is None and row['status'] == 'NOT_ESTIMABLE_NO_REPEATS'
            elif len(values) >= 2:
                np.testing.assert_allclose(row['sd'], statistics.stdev(values), rtol=1e-9, atol=1e-9)
            else: assert row['sd'] is None
        for result in load(out/'repeatability_contrasts.json'):
            lookup = {(r['subject'], r['condition']):r for r in summaries
                      if r['task'] == result['task'] and r['endpoint'] == result['endpoint']}
            differences = []
            for person in sorted({k[0] for k in lookup}):
                b, c = lookup.get((person, 'B')), lookup.get((person, result['comparator']))
                if not b or not c or b['sd'] is None or c['sd'] is None: continue
                if result['complete_only'] and not (b['complete'] and c['complete'] and b['n_trials'] == c['n_trials']): continue
                differences.append(b['sd']-c['sd'])
            assert result['n_pairs'] == len(differences)
            if differences:
                np.testing.assert_allclose(result['mean_sd_difference'], statistics.mean(differences), rtol=1e-9, atol=1e-9)
    check('Repeatability values, ddof=1, complete/equal sets and GridShot states', repeats)

    # Re-read native source markers; BA filter and SVD rotation do not call production heading/angle kernels.
    recon_audit = {r['job_id']:r for r in load(out/'reconstruction_audit.json')} if (out/'reconstruction_audit.json').is_file() else None
    for row, job in zip(recordings, manifest['jobs'], strict=True):
        def replay_motion(row=row, job=job):
            points, residual, meta = point_data(source(root, job['path']))
            lo, hi = row['raw_indices']
            assert [lo,hi] == [int(job['start_1based'])-1,int(job['start_1based'])-1+int(np.ceil(job['fs']*config['tasks'][job['task']]-1e-8))]
            # Independently enumerate each metric's native-label/finite/residual/raw-vector gate,
            # including rejected recordings, so a missing metric cannot silently shrink a set.
            role_sets = dict(heading_area=[('M1','MOS1'),('M2','MOS2'),('M3','MOS3'),('R.M.Finger1','RMD1')],
                mr_angle_sd=[('R.M.Finger1','RMD1'),('R.M.Finger2','RMD2'),('R.R.Finger1','RRG1'),('R.R.Finger2','RRG2')])
            for name,roles in role_sets.items():
                ix=[]
                for role,native in roles:
                    allowed={role,native} if job['system']=='Vicon' else {role}
                    hits=[i for i,label in enumerate(meta['labels']) if label.split(':')[-1] in allowed]
                    if len(hits)!=1:break
                    ix.append(hits[0])
                valid=len(ix)==4 and 0<=lo<hi<=len(points)
                if valid:
                    raw_gate=points[lo:hi,ix];res_gate=residual[lo:hi,ix]
                    valid=np.isfinite(raw_gate).all() and np.isfinite(res_gate).all() and (res_gate>=0).all()
                    if valid and name=='mr_angle_sd':
                        valid=all((np.linalg.norm(raw_gate[:,b]-raw_gate[:,a],axis=1)>0).all() for a,b in ((0,1),(2,3)))
                assert bool(valid)==(name+'_indices' in job)
                if valid: assert ix==job[name+'_indices']
            b, a = butter(2, 10/.802, fs=row['fs'], btype='lowpass')
            replay_raw = None
            if recon_audit is not None:
                from performance_occlusion_oracle import oracle_window
                audit = recon_audit[job['job_id']]
                try:
                    replay_raw, mask, quality = oracle_window(points,residual,meta['labels'],job['system'],lo,hi)
                except ValueError:
                    assert row['heading_area'] is None and audit['status'] == 'NOT_AVAILABLE'
                else:
                    # Geometric/ellipse rejection is distinct from a failed reconstruction.
                    assert audit['status'] != 'NOT_AVAILABLE' or row['heading_area_reason'] is not None
                    assert audit['filled_frames'] == int(mask.sum())
                    ranges = []
                    i = 0
                    while i < len(mask):
                        if not mask[i]: i += 1; continue
                        start = i
                        while i < len(mask) and mask[i]: i += 1
                        ranges.append([lo+start,lo+i])
                    assert audit['source_ranges'] == ranges
                    assert audit['longest_gap'] == max((b-a for a,b in ranges),default=0)
                    np.testing.assert_allclose(audit['seconds_ranges'],[[a/job['fs'],b/job['fs']] for a,b in ranges])
                    for name,value in quality.items():
                        np.testing.assert_allclose(audit[name+'_mm'],value*job['length_to_mm'],rtol=1e-9,atol=1e-8)
            if row['heading_area'] is not None:
                raw = replay_raw if recon_audit is not None else points[lo:hi, job['heading_area_indices']]
                saved = np.load(out/'trials'/job['job_id']/'heading.npz')
                try:
                    if recon_audit is None: np.testing.assert_array_equal(raw, saved['raw'])
                    else:
                        np.testing.assert_allclose(raw,saved['raw'],rtol=1e-9,atol=1e-8)
                        np.testing.assert_array_equal(mask,saved['mask'])
                        np.testing.assert_array_equal(saved['raw'][~mask,1],saved['original_m2'][~mask])
                    filtered = filtfilt(b, a, raw, axis=0, padtype='odd', padlen=9)
                    mouse = filtered[:, :3, :2] - filtered[:, :3, :2].mean(axis=1, keepdims=True)
                    h = np.einsum('ki,nkj->nij', mouse[0], mouse)
                    u, _, vt = np.linalg.svd(h)
                    correction = np.tile(np.eye(2), (len(h), 1, 1))
                    correction[:, 1, 1] = np.linalg.det(u @ vt)
                    rotation = u @ correction @ vt
                    relative = (filtered[:, 1, :2]-filtered[:, 3, :2])*job['length_to_mm']
                    xy = np.einsum('ni,nji->nj', relative, rotation)
                    np.testing.assert_allclose(saved['heading_xy'], xy, rtol=1e-9, atol=1e-9)
                    cov = np.cov(xy, rowvar=False, ddof=1)
                    area = 5.99*np.pi*np.sqrt(np.linalg.det(cov))
                    np.testing.assert_allclose(row['heading_area'], area, rtol=1e-9, atol=1e-9)
                finally: saved.close()
            if row['mr_angle_sd'] is not None:
                raw = points[lo:hi, job['mr_angle_sd_indices']]
                filtered = filtfilt(b, a, raw, axis=0, padtype='odd', padlen=9)
                u, v = filtered[:, 1]-filtered[:, 0], filtered[:, 3]-filtered[:, 2]
                angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.sum(u*v, axis=1)))
                np.testing.assert_allclose([row['mr_angle_mean'], row['mr_angle_sd']],
                    [np.mean(angle), np.std(angle, ddof=0)], rtol=1e-9, atol=1e-6)
        check('Source window and independent motion '+row['job_id'], replay_motion)
    if (out/'m2_reconstruction').is_dir():
        def versions():
            other = pd.DataFrame(load(out/'m2_reconstruction/recordings.json')).set_index('job_id')
            primary = frame[frame.task == 'SmallFlick'].set_index('job_id')
            pd.testing.assert_frame_equal(primary[['Score','accuracy','hittcount','mr_angle_sd','mr_angle_mean']],
                other[['Score','accuracy','hittcount','mr_angle_sd','mr_angle_mean']],check_dtype=False)
            assert len(other) == len(primary)
        check('M2 sensitivity preserves complete score/angle universes and all SmallFlick people',versions)
        checks.extend(dict(c,check='M2 sensitivity: '+c['check']) for c in validate_results(root,out/'m2_reconstruction'))
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--report', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    from repro_audit import validate_destination
    from performance_motion_sources import verify_unchanged
    from performance_motion_run import save, snapshot_code
    root = args.data_root.absolute()
    validate_destination(root, args.output)
    if not args.output.absolute().is_relative_to(root/'6.Reproducibility'):
        parser.error('output must be under study 6.Reproducibility')
    report = source(root, args.report)
    verify_archive(report)
    if load(report/'run.json')['status'] != 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE':
        raise ValueError('REPORT_NOT_ACCEPTED')
    out = new_archive(root, args.output)
    try:
        snapshot_code(out)
        digest = sha(report/'FINAL_HASHES.json')
        manifest = load(report/'source_manifest.json')
        verify_unchanged(root, manifest)
        checks = validate_results(root, report)
        save(out/'checks.json', checks)
        verify_unchanged(root, manifest)
        verify_archive(report, digest)
        passed = all(c['passed'] for c in checks)
        save(out/'run.json', dict(status='PASS' if passed else 'FAILED',
            report=args.report, report_seal_sha256=digest, checked=len(checks),
            passed=sum(c['passed'] for c in checks), method_judge='PROVISIONAL',
            completed_at=datetime.now(ZoneInfo('Europe/Amsterdam')).isoformat()))
        if not passed:
            print('INCOMPLETE_INDEPENDENT_VALIDATION_SEE_STUDY_CHECKS', flush=True)
            return 1
        seal(out)
        print('PERFORMANCE_MOTION_INDEPENDENT_VALIDATION_SEALED', flush=True)
        return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_INDEPENDENT_VALIDATION_SEE_STUDY_FAILURE', flush=True)
        return 2


if __name__ == '__main__': raise SystemExit(main())
