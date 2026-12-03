"""Append-only, condition-only EMG analysis. Participant values never go to the repo."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import sys
import traceback

import numpy as np
import openpyxl
import pandas as pd

from reproduction_io import new_archive, seal, verify_archive, source, sha, load, snapshot, provenance, UNIT
from emg_cohort import MUSCLES, CSV_NAMES, PREFIXES, TASK_SECONDS
from emg_condition_activity import (CONTRASTS, VARIANTS, activity_cells, paired_values, summarize,
                                    leave_one_out, common_patterns, redundancy)
from emg_condition_figures import make_figures
from emg_condition_report import candidates, write_report


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csv(out, name, frame):
    frame.to_csv(out/name, index=False, encoding='utf-8-sig', float_format='%.17g')


def sensor_mapping(workbook, frame, out, confirm_number_variants=False):
    w = openpyxl.load_workbook(workbook, read_only=True, data_only=False)
    try:
        s = w['Sensor Name']
        if [s.cell(1, c).value for c in (1, 2, 3)] != ['黏貼肌肉位置', 'Vicon', 'Cortex']:
            raise ValueError('SENSOR_MAPPING_HEADER_CHANGED')
        records = []
        for muscle, cortex_name, prefix in zip(MUSCLES, CSV_NAMES, PREFIXES):
            matches = [r for r in range(2, s.max_row+1) if s.cell(r, 3).value == cortex_name]
            if len(matches) != 1:
                raise ValueError('SENSOR_MAPPING_NOT_UNIQUE')
            r = matches[0]
            vicon_name = str(s.cell(r, 2).value)
            if not vicon_name.startswith(prefix):
                raise ValueError('SENSOR_MAPPING_PREFIX_MISMATCH')
            for system, name in [('Vicon', vicon_name), ('Cortex', cortex_name)]:
                f = frame[(frame.system == system) & (frame.muscle == muscle) & (frame.status == 'VALID_RAW_AMPLITUDE')]
                for observed, observed_frame in f.groupby('raw_channel'):
                    status = 'EXACT_DOCUMENTED_CHANNEL'
                    if observed != name:
                        old = re.fullmatch(r'(.+\.IM EMG)(\d+)', name)
                        new = re.fullmatch(r'(.+\.IM EMG)(\d+)', observed)
                        approved = (confirm_number_variants and system == 'Vicon' and old and new
                                    and old[1] == new[1] and int(old[2])-int(new[2]) == 1)
                        if not approved:
                            raise ValueError('OBSERVED_CHANNEL_DIFFERS_FROM_DOCUMENTED_MAPPING')
                        status = 'RESEARCHER_CONFIRMED_SAME_MUSCLE_NUMBER_VARIANT'
                    records.append(dict(muscle=muscle, documented_site=s.cell(r, 1).value,
                                        system=system, documented_channel=name, raw_channel=observed, sheet='Sensor Name',
                                        subjects='|'.join(sorted(observed_frame.subject.unique())),
                                        site_cell=f'A{r}', channel_cell=f'B{r}' if system == 'Vicon' else f'C{r}',
                                        mapping_status=status, n_valid_records=len(observed_frame)))
        result = pd.DataFrame(records)
        csv(out, 'sensor_mapping.csv', result)
        return result
    finally:
        w.close()


def sensitivity_tables(frame, main_pairs, main_effects):
    results = []
    variant_pairs = {}
    keys = ['task', 'muscle', 'contrast', 'system']
    for variant in list(VARIANTS)[1:]:
        pairs = paired_values(activity_cells(frame, variant))
        variant_pairs[variant] = pairs
        effects = summarize(pairs)
        effects['variant'] = variant
        main = main_effects[keys+['n','subjects','mean_log2_ratio']].rename(columns={
            'n':'main_n','subjects':'main_subjects','mean_log2_ratio':'main_mean_log2_ratio'})
        effects = effects.merge(main, on=keys, validate='one_to_one')
        common_rows = []
        for _, row in effects.iterrows():
            mask = (main_pairs.task == row.task) & (main_pairs.muscle == row.muscle) & (main_pairs.contrast == row.contrast)
            a, b = main_pairs[mask], pairs[mask]
            if row.system != 'All':
                a, b = a[a.system == row.system], b[b.system == row.system]
            joint = a[a.status == 'PAIRED_EXPLORATORY'].merge(b[b.status == 'PAIRED_EXPLORATORY'], on='subject', suffixes=('_main','_variant'), validate='one_to_one')
            x, y = joint.log2_ratio_main.mean(), joint.log2_ratio_variant.mean()
            common_rows.append(dict(common_n=len(joint), main_common_mean_log2_ratio=x,
                                    variant_common_mean_log2_ratio=y, common_direction_reversed=bool(x*y < 0)))
        effects = pd.concat([effects.reset_index(drop=True), pd.DataFrame(common_rows)], axis=1)
        effects['membership_changed'] = effects.subjects != effects.main_subjects
        effects['direction_reversed'] = effects.mean_log2_ratio*effects.main_mean_log2_ratio < 0
        # Sensitivities are descriptive: no additional p-value mining.
        effects = effects.drop(columns=['p_sign', 'p_sign_bonferroni'])
        results.append(effects)
    return pd.concat(results, ignore_index=True), variant_pairs


def run(args, root, out):
    started = datetime.now().astimezone().isoformat()
    save(out/'run.json', dict(status='RUNNING', started_at=started, primary_normalized_analysis='NOT_ESTIMABLE'))
    paths = {name: source(root, getattr(args, name+'_stage')) for name in ('audit','raw','evidence','validation')}
    archives = []
    inputs_before = {}
    for name, path in paths.items():
        records = verify_archive(path)
        archives.append(dict(role=name, path=path.relative_to(root).as_posix(), seal_sha256=sha(path/'FINAL_HASHES.json')))
        for relative in list(records)+['FINAL_HASHES.json']:
            p = path/relative
            inputs_before[p.relative_to(root).as_posix()] = snapshot(p)
    if args.prior_attempt:
        prior = source(root, args.prior_attempt)
        if not (prior/'INCOMPLETE').exists():
            raise ValueError('PRIOR_ATTEMPT_MUST_BE_INCOMPLETE')
        prior_files = {p.relative_to(root).as_posix():snapshot(p) for p in prior.rglob('*') if p.is_file()}
        inputs_before.update(prior_files)
        save(out/'prior_attempt.json', dict(path=args.prior_attempt, status='PRESERVED_INCOMPLETE', files=prior_files,
            resolution='New explicit researcher confirmation of Vicon channel-number variants; old attempt unchanged'))
    raw_run = load(paths['raw']/'run.json')
    validation_run = load(paths['validation']/'run.json')
    evidence_run = load(paths['evidence']/'run.json')
    audit_summary = load(paths['audit']/'summary.json')
    decisions = load(paths['evidence']/'study_decisions.json')
    raw_seal = sha(paths['raw']/'FINAL_HASHES.json')
    if (raw_run['status'] != 'RAW_COHORT_EXPLORATORY_PROCESSING_COMPLETE'
            or not raw_run['source_invariance'] or not raw_run['old_archives_invariance']
            or validation_run['status'] != 'PASS' or validation_run['checks'] != validation_run['passed']
            or validation_run['raw_seal'] != raw_seal or evidence_run['raw_seal_sha256'] != raw_seal
            or not decisions['vicon_first_sample_is_task_start']):
        raise ValueError('UPSTREAM_LINEAGE_OR_VALIDATION_GATE_FAILED')
    upstream_refs = load(paths['raw']/'archive_inputs.json')
    audit_refs = [r for r in upstream_refs if r['path'] == paths['audit'].relative_to(root).as_posix()]
    if len(audit_refs) != 1 or audit_refs[0]['seal'] != sha(paths['audit']/'FINAL_HASHES.json'):
        raise ValueError('AUDIT_REFERENCE_MISMATCH')
    if raw_run['formal_percent_MVC_available'] or evidence_run['formal_percent_MVC']:
        raise ValueError('NORMALIZATION_STATUS_CHANGED_REQUIRES_NEW_SPEC')
    ref = evidence_run.get('independent_validation', {})
    if ref.get('seal') != sha(paths['validation']/'FINAL_HASHES.json'):
        raise ValueError('INDEPENDENT_VALIDATION_REFERENCE_MISMATCH')
    save(out/'input_archives.json', archives)
    frame = pd.read_csv(paths['raw']/'trial_channel_results.csv')
    # No angle columns, score joins, or imports of angle/statistical association modules.
    frame = frame.drop(columns=[c for c in frame if c.startswith('angle_')])
    if set(frame.muscle) != set(MUSCLES) or set(frame.task) != set(TASK_SECONDS) or frame.subject.nunique() != audit_summary['subjects']:
        raise ValueError('COHORT_INVENTORY_MISMATCH')
    sensor_path = source(root, args.sensor_workbook)
    inputs_before[sensor_path.relative_to(root).as_posix()] = snapshot(sensor_path)
    mapping = sensor_mapping(sensor_path, frame, out, args.confirm_vicon_numbering_variants)
    save(out/'researcher_supplement.json', dict(source='Researcher reply in current session',
        sensor_mapping_workbook=sensor_path.relative_to(root).as_posix(), sheet='Sensor Name',
        cortex_delay_drift_records='Researcher confirms no records', mvc_effective_interval='Not provided; remains unresolved',
        vicon_channel_number_variants_confirmed=args.confirm_vicon_numbering_variants,
        channel_confirmation='Researcher confirms named muscles correct, only channel numbers differ; observed participants and headers retained in sensor_mapping.csv'))
    save(out/'source_selection.json', dict(selected='Sealed twelve-person uniform raw reprocessing',
         rationale='Raw archive referenced by independent PASS validation and sealed decision/report; hashes cross-checked, not selected by date',
         legacy_summaries='Excluded: incomplete cohort or unestablished method/version/normalization',
         normalized_primary='Not estimable; no confirmed normalized amplitude',
         channel_mapping='Sensor Name document plus explicit researcher confirmation of Vicon number variants; observed headers and subjects retained',
         sensor_workbook_sha256=sha(sensor_path), cortex_alignment='Provisional; researcher confirms delay/drift records absent'))
    config = dict(analysis_date=args.analysis_date, source_stages={k:p.relative_to(root).as_posix() for k,p in paths.items()},
                  sensor_workbook=sensor_path.relative_to(root).as_posix(), confirm_vicon_numbering_variants=args.confirm_vicon_numbering_variants,
                  prior_attempt=args.prior_attempt, primary_endpoint='verified_task_mean_normalized_amplitude_UNAVAILABLE',
                  exploratory_endpoint='mean_subject_log2(mean_valid_trial_RMS_C / mean_valid_trial_RMS_B)',
                  unit='dimensionless log2 ratio; individual raw differences in microvolt',
                  tasks_seconds=TASK_SECONDS, muscles=list(MUSCLES), contrasts=list(CONTRASTS),
                  aggregation='equal weight trials within person-condition-muscle, then equal weight people',
                  confidence_interval='pointwise Student t, df=n-1, n>=3', test='two-sided exact sign; exact zeros omitted',
                  multiplicity='Bonferroni fixed family 96; sensitivities and strata descriptive',
                  bootstrap=False, variants=VARIANTS, near_zero='no constant; positive finite B required; no validated noise floor',
                  primary_method_status='NOT_ESTIMABLE', exploratory_method_status='PROVISIONAL',
                  original_source_recheck='all original upstream input files once by SHA256; end-of-run metadata invariance',
                  original_filter_parameters=raw_run['parameters'])
    save(out/'config.json', config)
    save(out/'code_version.json', provenance())
    for name in ('emg_condition_activity.py','emg_condition_run.py','emg_condition_report.py','emg_condition_figures.py','emg_cohort.py','reproduction_io.py'):
        shutil.copyfile(UNIT/'tools'/name, out/name)
    for name in ('SPEC.md','README.md','VERIFY.md','CHECKS.json','trace_synthetic.json','TRACE.md'):
        p = UNIT/'verification/emg_condition_activity'/name
        if p.is_file():
            target = out/'verification'/name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(p, target)
    shutil.copyfile(UNIT/'verification/emg_condition_activity/SPEC.md', out/'SPEC.md')
    save(out/'inputs_before.json', inputs_before)
    expected_sources = load(paths['raw']/'inputs_before.json')
    current_sources = {}
    print('RECHECKING_ORIGINAL_SOURCE_HASHES', flush=True)
    for i, (name, old) in enumerate(expected_sources.items(), 1):
        current = snapshot(source(root, name))
        if current['sha256'] != old['sha256']:
            raise ValueError('ORIGINAL_SOURCE_HASH_CHANGED')
        current_sources[name] = current
        if i % 100 == 0:
            print(f'SOURCE_HASH_PROGRESS {i}/{len(expected_sources)}', flush=True)
    save(out/'raw_source_recheck.json', current_sources)
    print('AGGREGATING_SUBJECT_CONDITION_CELLS', flush=True)
    cells = activity_cells(frame)
    pairs = paired_values(cells)
    effects = summarize(pairs)
    loo = leave_one_out(pairs)
    pattern_person, pattern_group = common_patterns(pairs)
    sensitivity, variant_pairs = sensitivity_tables(frame, pairs, effects)
    muscle_red, metric_red = redundancy(pairs, variant_pairs['mean_rectified'])
    ranking = candidates(effects, sensitivity, metric_red, muscle_red)
    exclusions = frame[frame.status != 'VALID_RAW_AMPLITUDE'].groupby(['subject','system','task','muscle','reason'], dropna=False).size().rename('rejected_trial_channels').reset_index()
    availability = frame.groupby(['subject','system','task']).agg(expected_trial_channels=('trial','size'),
        valid_trial_channels=('status', lambda s: int((s == 'VALID_RAW_AMPLITUDE').sum()))).reset_index()
    availability['rejected_trial_channels'] = availability.expected_trial_channels-availability.valid_trial_channels
    availability = availability.merge(pairs.groupby(['subject','system','task']).agg(
        paired_muscle_contrasts=('status', lambda s:int((s == 'PAIRED_EXPLORATORY').sum()))).reset_index(), validate='one_to_one')
    batch = frame.groupby(['subject','system']).agg(
        source_directories=('source_path', lambda s:'|'.join(sorted({str(Path(str(x).replace('\\','/')).parent) for x in s})))) .reset_index()
    batch['system_count_within_person'] = batch.groupby('subject').system.transform('nunique')
    batch['independently_verified_batch'] = 'NOT_AVAILABLE_SOURCE_DIRECTORIES_ARE_PROVENANCE_ONLY'
    primary = effects[effects.system == 'All'][['task','muscle','contrast']].copy()
    primary['n_normalized_pairs'] = 0
    for col in ('B_mean_percent_MVC','C_mean_percent_MVC','mean_difference_percent_MVC_points','ci_low','ci_high'):
        primary[col] = np.nan
    primary['status'] = 'NOT_ESTIMABLE_NO_CONFIRMED_NORMALIZED_AMPLITUDE'
    primary['reason'] = 'MVC effective contraction interval and verified denominator absent; raw reference ratio not percent MVC'
    # Independent aggregation oracle: sealed previous condition cells; no angle or score model is executed.
    old_cells = pd.read_csv(paths['evidence']/'condition_cells.csv')
    good_cells = cells[cells.status == 'AVAILABLE_EXPLORATORY']
    joined = good_cells.merge(old_cells, on=['subject','system','task','condition','muscle','unit'], validate='one_to_one')
    if len(joined) != len(good_cells) or len(joined) != len(old_cells):
        raise ValueError('PREVIOUS_CELL_MEMBERSHIP_MISMATCH')
    np.testing.assert_allclose(joined.activity, joined.rms, rtol=2e-12, atol=0.)
    old_effects = pd.read_csv(paths['evidence']/'paired_effects.csv')
    join = effects.merge(old_effects, on=['task','muscle','contrast','system'], suffixes=('_new','_old'), validate='one_to_one')
    np.testing.assert_allclose(join.mean_log2_ratio_new, join.mean_log2_ratio_old, atol=2e-12, rtol=2e-12, equal_nan=True)
    np.testing.assert_array_equal(join.n_new, join.n_old)
    if len(primary) != 96 or len(cells) != frame.subject.nunique()*4*4*8:
        raise ValueError('RESULT_COVERAGE_CONTRACT_FAILED')
    checks = dict(aggregation_matches_sealed_previous_cells=True, matched_cells=len(joined),
                  ratio_summary_matches_sealed_previous_report=True, matched_effects=len(join),
                  all_expected_cells_retained=True, normalized_primary_not_fabricated=True,
                  channel_mapping_verified_against_document_and_researcher=True, documented_mapping_rows=len(mapping),
                  original_source_hashes_match=True, rechecked_source_files=len(current_sources),
                  angle_or_score_models_executed=False)
    save(out/'CHECKS.json', checks)
    selected_columns = [c for c in frame if not c.startswith('reference_') and c != 'raw_MVC_reference_ratio_percent']
    tables = {'trial_channel_activity.csv':frame[selected_columns], 'subject_condition_activity.csv':cells,
              'paired_subject_contrasts.csv':pairs, 'paired_effects.csv':effects,
              'primary_normalized_unavailable.csv':primary, 'pair_missingness.csv':pairs[pairs.status != 'PAIRED_EXPLORATORY'],
              'subject_task_availability.csv':availability, 'exclusion_reasons.csv':exclusions,
              'paired_sensitivity.csv':sensitivity, 'leave_one_subject_out.csv':loo,
              'common_pattern_subjects.csv':pattern_person, 'common_pattern_effects.csv':pattern_group,
              'muscle_redundancy.csv':muscle_red, 'metric_redundancy.csv':metric_red, 'candidate_ranking.csv':ranking}
    tables['instrument_participant_batch.csv'] = batch
    for name, f in tables.items():
        csv(out, name, f)
    figures = out/'figures'
    figures.mkdir()
    print('RENDERING_CONDITION_ONLY_FIGURES', flush=True)
    make_figures(cells, pairs, effects, pattern_group, figures)
    summary = write_report(out, effects, pairs, cells, sensitivity, loo, pattern_person, pattern_group,
                            availability, exclusions, ranking, metric_red, muscle_red, decisions, config, checks)
    command = "$py = '"+str(Path(sys.executable))+"'\n& $py -u -B '"+str(UNIT/'tools/emg_condition_run.py')+"' `\n"
    for key in ('data_root','audit_stage','raw_stage','evidence_stage','validation_stage','sensor_workbook','analysis_date'):
        command += '  --'+key.replace('_','-')+" '"+str(getattr(args,key)).replace("'","''")+"' `\n"
    if args.confirm_vicon_numbering_variants:
        command += '  --confirm-vicon-numbering-variants `\n'
    if args.prior_attempt:
        command += "  --prior-attempt '"+args.prior_attempt.replace("'","''")+"' `\n"
    command += "  --output '<研究根目錄下尚不存在的新階段絕對路徑>'\n"
    (out/'RUN.ps1').write_text(command, encoding='utf-8-sig')
    inputs_after = {}
    for name, before in inputs_before.items():
        inputs_after[name] = snapshot(source(root, name))
        if inputs_after[name] != before:
            raise ValueError('ANALYSIS_INPUT_CHANGED')
    for name, before in current_sources.items():
        st = source(root, name).stat()
        if st.st_size != before['size'] or st.st_mtime_ns != before['mtime_ns']:
            raise ValueError('ORIGINAL_SOURCE_METADATA_CHANGED_DURING_ANALYSIS')
    for entry in archives:
        verify_archive(source(root, entry['path']), entry['seal_sha256'])
    save(out/'inputs_after.json', inputs_after)
    save(out/'summary.json', summary)
    save(out/'run.json', dict(status='CONDITION_ACTIVITY_EXPLORATORY_COMPLETE_PRIMARY_NORMALIZED_UNAVAILABLE',
        started_at=started, completed_at=datetime.now().astimezone().isoformat(),
        analysis_date=args.analysis_date, primary_normalized_available=False, sensor_mapping_documented=True,
        cortex_delay_drift_records_available=False, direct_inputs_hash_invariance=True,
        original_sources_match_upstream_hashes=True, original_sources_end_metadata_invariance=True,
        old_archives_hash_invariance=True, tasks=4, prespecified_contrasts=96,
        people=frame.subject.nunique(), valid_trial_channels=int((frame.status == 'VALID_RAW_AMPLITUDE').sum()),
        figure_pairs=len(list(figures.glob('*.png'))), summary=summary, checks=checks))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root','audit-stage','raw-stage','evidence-stage','validation-stage','sensor-workbook','analysis-date','output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--confirm-vicon-numbering-variants', action='store_true', help='Only after explicit researcher confirmation; records observed variants')
    p.add_argument('--prior-attempt', default='')
    args = p.parse_args()
    root = Path(args.data_root).resolve()
    out = new_archive(root, Path(args.output))
    try:
        run(args, root, out)
        seal(out)
        print('SEALED_CONDITION_ACTIVITY_REPORT', flush=True)
        return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        save(out/'run.json', dict(status='INCOMPLETE', failure='See failure.txt; never append or reuse stage'))
        print('INCOMPLETE_CONDITION_ACTIVITY_REPORT_SEE_STAGE_FAILURE', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
