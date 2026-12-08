"""Tiny analytic reference quality cases; no experiment facts inferred."""
import copy
from checks import reference, metadata, CONFIG


def build():
    good = reference()
    mismatch = copy.deepcopy(good);mismatch['c3d_sha256'] = 'b'*64
    error = copy.deepcopy(good);error['sync']['anchors'][2]['c3d_s'] += .1
    return [dict(name=name, args=[ref, metadata(), CONFIG]) for name,ref in
        [('synthetic_known_clock', good), ('different_c3d', mismatch), ('sync_error', error)]]
