"""Independent scalar checks of sealed condition tables; writes a new study stage."""
import argparse
from collections import defaultdict
from html.parser import HTMLParser
import math
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import pandas as pd
from PIL import Image, ImageStat
from scipy import stats

from reproduction_io import new_archive, seal, verify_archive, source, sha, load, provenance
from emg_condition_run import save


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ('href', 'src') and value and not value.startswith(('https://','http://','#')):
                self.links.append(value)


def validate(root, report, out):
    verify_archive(report)
    digest = sha(report/'FINAL_HASHES.json')
    trial = pd.read_csv(report/'trial_channel_activity.csv')
    cells = pd.read_csv(report/'subject_condition_activity.csv')
    pairs = pd.read_csv(report/'paired_subject_contrasts.csv')
    effects = pd.read_csv(report/'paired_effects.csv')
    checks = []

    def check(name, passed, **details):
        checks.append(dict(check=name, passed=bool(passed), **details))

    # Independent Python accumulation, no production aggregator or contrast function.
    values = defaultdict(list)
    for r in trial.to_dict('records'):
        if r['status'] == 'VALID_RAW_AMPLITUDE':
            values[(r['subject'],r['system'],r['task'],r['condition'],r['muscle'])].append(float(r['rms']))
    errors = []
    count_errors = 0
    oracle = {}
    for r in cells.to_dict('records'):
        key = (r['subject'],r['system'],r['task'],r['condition'],r['muscle'])
        a = values.get(key, [])
        if a:
            mean = math.fsum(a)/len(a)
            oracle[key] = mean
            errors.append(abs(mean-r['activity']))
            count_errors += r['n_valid_trials'] != len(a)
        elif not math.isnan(r['activity']):
            count_errors += 1
    check('scalar_equal_trial_weight_aggregation', max(errors, default=0) < 1e-14 and count_errors == 0,
          matched_cells=len(errors), max_absolute_error=max(errors, default=0), count_errors=int(count_errors))
    ratios = defaultdict(list)
    directions = defaultdict(list)
    pair_errors = []
    membership_errors = 0
    for r in pairs.to_dict('records'):
        prefix = (r['subject'],r['system'],r['task'])
        b = oracle.get((*prefix,'B',r['muscle']))
        c = oracle.get((*prefix,r['contrast'][:-2],r['muscle']))
        if b is None or c is None:
            membership_errors += r['status'] != 'UNPAIRED'
        else:
            membership_errors += r['status'] != 'PAIRED_EXPLORATORY'
            d = math.log2(c/b)
            pair_errors += [abs(d-r['log2_ratio']), abs((c-b)-r['raw_difference'])]
            key = (r['task'],r['muscle'],r['contrast'])
            for system in ('All',r['system']):
                ratios[(*key,system)].append(d)
                directions[(*key,system)].append(1 if c > b else -1 if c < b else 0)
    check('scalar_pairing_and_raw_differences', membership_errors == 0 and max(pair_errors, default=0) < 1e-11,
          membership_errors=int(membership_errors), max_absolute_error=max(pair_errors, default=0))
    interval_errors, sign_errors, n_errors = [], [], 0
    for r in effects.to_dict('records'):
        key = (r['task'],r['muscle'],r['contrast'],r['system'])
        v = ratios[key]
        n_errors += r['n'] != len(v)
        if len(v) >= 3 and np.std(v) > 0:
            ci = stats.ttest_1samp(v, 0).confidence_interval()
            interval_errors += [abs(ci.low-r['ci_low']), abs(ci.high-r['ci_high'])]
        signs = directions[key]
        n = sum(x != 0 for x in signs)
        up = signs.count(1)
        if n:
            tail = min(up,n-up)
            p = min(1., 2*sum(math.comb(n,k) for k in range(tail+1))/2**n)
            sign_errors += [abs(p-r['p_sign']), abs(min(1.,96*p)-r['p_sign_bonferroni'])]
        n_errors += (r['increased'] != signs.count(1) or r['decreased'] != signs.count(-1) or r['exact_equal'] != signs.count(0))
    check('independent_scipy_mean_intervals', max(interval_errors,default=0) < 1e-10,
          interval_limits_checked=len(interval_errors), max_absolute_error=max(interval_errors,default=0))
    check('hand_binomial_sign_and_96_multiplicity', max(sign_errors,default=0) < 1e-14 and n_errors == 0,
          p_values_checked=len(sign_errors), max_absolute_error=max(sign_errors,default=0), sample_count_errors=int(n_errors))
    primary = pd.read_csv(report/'primary_normalized_unavailable.csv')
    check('primary_normalized_not_fabricated', len(primary) == 96 and (primary.n_normalized_pairs == 0).all()
          and primary.mean_difference_percent_MVC_points.isna().all())
    check('direct_input_before_after_hashes', load(report/'inputs_before.json') == load(report/'inputs_after.json'))
    mapping = pd.read_csv(report/'sensor_mapping.csv')
    supplement = load(report/'researcher_supplement.json')
    check('channel_number_variants_explicitly_confirmed', supplement['vicon_channel_number_variants_confirmed']
          and mapping.raw_channel.notna().all() and (mapping.mapping_status.str.startswith(('EXACT_', 'RESEARCHER_CONFIRMED'))).all())
    parser = Links()
    parser.feed((report/'REPORT.html').read_text(encoding='utf-8'))
    missing = [link for link in parser.links if not source(report, link).is_file()]
    check('html_local_links_exist', not missing, checked_links=len(parser.links), missing_links=missing)
    pngs = sorted((report/'figures').glob('*.png'))
    image_checks = []
    for path in pngs:
        with Image.open(path) as im:
            width, height = im.size
            nonblank = max(ImageStat.Stat(im.convert('RGB')).stddev) > 1.
            image_checks.append(dict(name=path.name, width=width, height=height,
                                     passed=bool(width >= 1000 and height >= 800 and nonblank)))
    check('scientific_image_files_nonblank_and_complete', len(pngs) == 48 and len(list((report/'figures').glob('*.svg'))) == 48
          and all(x['passed'] for x in image_checks), pngs=len(pngs))
    check('no_angle_or_performance_analysis_outputs', not any(report.glob('*angle*'))
          and not any(report.glob('*mediat*')) and not load(report/'CHECKS.json')['angle_or_score_models_executed'])
    verify_archive(report, digest)
    save(out/'checks.json', checks)
    save(out/'image_checks.json', image_checks)
    save(out/'code_version.json', provenance())
    shutil.copyfile(Path(__file__), out/Path(__file__).name)
    passed = all(x['passed'] for x in checks)
    save(out/'run.json', dict(status='PASS' if passed else 'FAILED_VALIDATION',
        report=report.relative_to(root).as_posix(), report_seal_sha256=digest,
        checks=len(checks), passed=sum(x['passed'] for x in checks),
        scope='Independent table, pairing, inference, missing-primary and image-file checks; no new physiological inference',
        report_unchanged=True))
    return passed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True)
    p.add_argument('--report-stage', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    root = Path(a.data_root).resolve()
    out = new_archive(root, Path(a.output))
    try:
        passed = validate(root, source(root,a.report_stage), out)
        seal(out)
        print('CONDITION_REPORT_VALIDATION_PASS' if passed else 'CONDITION_REPORT_VALIDATION_FAILED')
        return 0 if passed else 1
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_CONDITION_VALIDATION_SEE_STAGE_FAILURE')
        return 1


if __name__ == '__main__':
    sys.exit(main())
