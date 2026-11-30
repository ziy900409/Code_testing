"""Synthetic recording-relative task inputs; expected answers live in tests."""
from timing import SampleAxis


def build():
    return [
        {'name': 'first_task_frame_nonzero_header',
         'args': [SampleAxis(100, 1000, first=248), 1, .2, 1500, SampleAxis(2000, 20000, first=4960)]},
        {'name': 'distinct_task_and_trigger',
         'args': [SampleAxis(100, 1000, first=248), 201, .2, 1500, SampleAxis(2000, 20000, first=4960)]},
    ]
