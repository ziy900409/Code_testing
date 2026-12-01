"""Synthetic process observations only; no subject data."""
def build():
    return [dict(name='nonzero_exit',args=[dict(launched=True,has_exited=True,exit_code=7)],kwargs={}),
            dict(name='live_process',args=[dict(launched=True,has_exited=False,exit_code=None)],kwargs={})]
