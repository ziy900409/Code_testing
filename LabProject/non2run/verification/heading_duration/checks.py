"""Independent acceptance values; synthetic inputs only."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from heading_duration import heading_window, analyse_heading_window


def main():
    n, fs = 7500, 50
    t = np.arange(n)/fs
    # A rotating rigid cluster and two-frequency local finger motion.
    local = np.tile([[0., 0, 0], [20, 0, 0], [0, 15, 0], [10, 4, 1]], (n, 1, 1))
    local[:, 3, 0] += np.sin(t*2); local[:, 3, 1] += np.cos(t*3)
    theta = t/20
    p = local.copy()
    p[:, :, 0] = np.cos(theta[:, None])*local[:, :, 0]-np.sin(theta[:, None])*local[:, :, 1]
    p[:, :, 1] = np.sin(theta[:, None])*local[:, :, 0]+np.cos(theta[:, None])*local[:, :, 1]
    r = np.zeros((n, 4))
    w = heading_window(p, r, fs, 1, 150)
    assert w['raw_indices'] == [0, 7500]
    print('PASS full_window samples=7500')
    result = analyse_heading_window(w)
    # Direct BA-filter and a complex-number rotation are independent of the production SOS kernel.
    from scipy.signal import butter, filtfilt
    b, a = butter(2, 10/.802, fs=fs)
    f = filtfilt(b, a, p, axis=0, padtype='odd', padlen=9)
    z = f[:, :3, 0]+1j*f[:, :3, 1]; z -= z.mean(axis=1, keepdims=True)
    phase = np.angle(np.sum(np.conj(z[0])*z, axis=1))
    relative = (f[:, 1, 0]-f[:, 3, 0])+1j*(f[:, 1, 1]-f[:, 3, 1])
    expected = relative*np.exp(-1j*phase)
    xy = np.column_stack([expected.real, expected.imag])
    error = float(np.max(np.abs(xy-result['heading_xy'])))
    np.testing.assert_allclose(xy, result['heading_xy'], rtol=1e-9, atol=1e-9)
    print('PASS yaw_complex_oracle max_error='+repr(error))
    scaled = analyse_heading_window(w, 10)
    ratio = scaled['heading_area']/result['heading_area']
    np.testing.assert_allclose(ratio, 100, rtol=1e-9)
    print('PASS scale_squared ratio='+repr(ratio))


if __name__ == '__main__':
    try: main()
    except AssertionError as exc:
        print('FAIL assertion '+str(exc)); raise SystemExit(1)
