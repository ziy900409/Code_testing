"""Tiny invented native-label header; no real C3D or subject data."""
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from reproduction_io import dump,sha
from task_dispersion_run import prepare_manifest


def call():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t);audit=root/'6.Reproducibility/audit_20261130_02';audit.mkdir(parents=True)
        (audit/'staging_links.csv').write_text('canonical_id,staging_row,task,is_task\n',encoding='utf-8')
        p=root/'invented.c3d';p.write_bytes(b'invented header fixture, parser mocked')
        j=dict(job_id='invented',source_identity='invented_subject',system='Vicon',task='LargeFlick',condition='I',capture_trial='1',staging_trial=None,staging_links=[],sources=[dict(role='motion',path=p.name,sha256=sha(p))])
        cohort=root/'cohort.json';dump(cohort,dict(jobs=[j],source_identities=[dict(canonical_id='invented_subject')]))
        out=root/'out';out.mkdir()
        header=dict(parameters=dict(POINT=dict(LABELS=dict(value=['MOS2','RMD1']),UNITS=dict(value=['invented_length']),RATE=dict(value=[10]))),
                    header=dict(points=dict(frame_rate=10,first_frame=41)),
                    data=dict(points=np.zeros((4,2,250)),meta_points=dict(residuals=np.zeros((1,2,250)))))
        with patch('task_dispersion_run.ezc3d.c3d',return_value=header):return prepare_manifest(root,cohort,out)


def build():return [dict(name='invented_native_vicon_labels',call=call)]
