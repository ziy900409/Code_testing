"""Independent Horn-quaternion replay, without importing the production fill/heading assembler."""
import numpy as np


def horn_rotation(template, current):
    t = template-template.mean(axis=0)
    a = current-current.mean(axis=0)
    xx,xy,xz,yx,yy,yz,zx,zy,zz = (t.T@a).ravel()
    n = np.array([[xx+yy+zz,yz-zy,zx-xz,xy-yx],
        [yz-zy,xx-yy-zz,xy+yx,zx+xz],
        [zx-xz,xy+yx,-xx+yy-zz,yz+zy],
        [xy-yx,zx+xz,yz+zy,-xx-yy+zz]])
    _, vectors = np.linalg.eigh(n)
    w,x,y,z = vectors[:,-1]
    return np.array([[w*w+x*x-y*y-z*z,2*(x*y-w*z),2*(x*z+w*y)],
        [2*(x*y+w*z),w*w-x*x+y*y-z*z,2*(y*z-w*x)],
        [2*(x*z-w*y),2*(y*z+w*x),w*w-x*x-y*y+z*z]])


def oracle_window(points, residuals, labels, system, lo, hi):
    roles = [('M1','MOS1'),('M2','MOS2'),('M3','MOS3'),('R.M.Finger1','RMD1')]
    def locate(pair):
        allowed = set(pair) if system == 'Vicon' else {pair[0]}
        found = [i for i,label in enumerate(labels) if label.split(':')[-1] in allowed]
        if len(found) != 1: raise ValueError('MISSING_OR_AMBIGUOUS')
        return found[0]
    ix = [locate(pair) for pair in roles]
    if not 0 <= lo < hi <= len(points): raise ValueError('INCOMPLETE_WINDOW')
    raw = points[lo:hi,ix].copy()
    res = residuals[lo:hi,ix]
    bad = ~np.isfinite(raw).all(axis=2) | ~np.isfinite(res) | (res < 0)
    if bad[:,3].any(): raise ValueError('INVALID_FINGER')
    mask = bad[:,1]
    quality = {}
    if mask.any():
        ai = [ix[0],ix[2],locate(('M4','MOS4'))]
        anchors = points[lo:hi,ai]
        ar = residuals[lo:hi,ai]
        if not np.isfinite(anchors).all() or not np.isfinite(ar).all() or (ar < 0).any():
            raise ValueError('INVALID_ANCHOR')
        valid = np.flatnonzero(~mask)
        if len(valid) < 100: raise ValueError('TOO_FEW_VALID')
        template = anchors[valid[0]]
        s = np.linalg.svd(template-template.mean(axis=0),compute_uv=False)
        if s[1] <= 1e-6*max(s[0],1e-12): raise ValueError('COLLINEAR')
        rotations = np.array([horn_rotation(template,current) for current in anchors])
        centers = anchors.mean(axis=1)
        local = np.mean([rotations[i].T@(raw[i,1]-centers[i]) for i in valid],axis=0)
        rebuilt = np.array([rotations[i]@local+centers[i] for i in range(len(raw))])
        errors = np.linalg.norm(rebuilt[valid]-raw[valid,1],axis=1)
        quality = dict(rigidity_rms=float(np.sqrt(np.mean(errors**2))),rigidity_max=float(max(errors)))
        raw[mask,1] = rebuilt[mask]
    elif bad[:,:3].any(): raise ValueError('INVALID_MOUSE')
    return raw, mask, quality
