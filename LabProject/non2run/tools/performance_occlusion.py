"""SmallFlick-only M2 sensitivity assembly using the established rigid-fill kernel."""
import numpy as np

from heading_analysis import rigid_fill
from heading_duration import locate_heading, heading_window
from reproduction_io import ReproductionError
from timing import SampleAxis, integer, interval


def gap_ranges(mask, offset=0):
    """Half-open source sample ranges; no rounding to capture frame labels."""
    mask = np.asarray(mask, bool)
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return [[int(a)+offset, int(b)+offset]
            for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))]


def reconstruction_window(points, residuals, labels, system, fs, start_1based, seconds, length_to_mm):
    """Only replace invalid mouse M2; never repair finger or anchor observations."""
    if seconds != 20:
        raise ReproductionError('SMALLFLICK_RECONSTRUCTION_REQUIRES_20_SECONDS')
    indices = locate_heading(labels, system)
    start = integer(start_1based)-1
    lo, hi = interval(SampleAxis(fs, len(points)), start/fs, start/fs+seconds)
    raw = np.asarray(points[lo:hi, indices], float).copy()
    residual = np.asarray(residuals[lo:hi, indices], float).copy()
    bad = ~np.isfinite(raw).all(axis=2) | ~np.isfinite(residual) | (residual < 0)
    if bad[:, 3].any():
        raise ReproductionError('FINGER_INVALID_IN_WINDOW_NO_FILL')
    audit = dict(status='UNCHANGED_NO_M2_GAP', filled_frames=0, longest_gap=0,
                 source_ranges=[], seconds_ranges=[], marker_indices=indices,
                 raw_indices=[lo,hi], minimum_valid=100, excluded_subjects=[])
    original_m2, original_residual = raw[:,1].copy(), residual[:,1].copy()
    mask = bad[:,1].copy()
    if mask.any():
        allowed = {'M4', 'MOS4'} if system == 'Vicon' else {'M4'}
        hits = [i for i,label in enumerate(labels) if label.split(':')[-1] in allowed]
        if len(hits) != 1:
            raise ReproductionError('RIGID_M4_MISSING_OR_AMBIGUOUS')
        anchors_ix = [indices[0], indices[2], hits[0]]
        anchors = np.asarray(points[lo:hi, anchors_ix], float)
        ar = np.asarray(residuals[lo:hi, anchors_ix], float)
        if not np.isfinite(anchors).all() or not np.isfinite(ar).all() or (ar < 0).any():
            raise ReproductionError('RIGID_FILL_ANCHORS_INVALID_IN_WINDOW')
        filled, quality = rigid_fill(raw[:,1], anchors, mask, minimum_valid=100)
        raw[:,1] = filled
        residual[mask,1] = 0.
        ranges = gap_ranges(mask, lo)
        audit.update(quality, status='RECONSTRUCTED_M2_ONLY', anchor_indices=anchors_ix,
                     source_ranges=ranges, seconds_ranges=[[a/fs,b/fs] for a,b in ranges],
                     template_source_index=lo+quality['template_frame'],
                     rigidity_rms_mm=quality['rigidity_rms']*length_to_mm,
                     rigidity_max_mm=quality['rigidity_max']*length_to_mm)
    # Reapply the same full-window finite/residual gate after the M2-only repair.
    w = heading_window(raw, residual, fs, 1, seconds)
    w.update(raw_indices=[lo,hi], times=np.arange(lo,hi)/fs)
    return w, audit, dict(mask=mask, original_m2=original_m2, original_m2_residual=original_residual)
