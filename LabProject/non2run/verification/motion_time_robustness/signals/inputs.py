"""Pure synthetic cluster positions, never experiment records."""
import numpy as np


def translation(fs=100, seconds=4, offset=13, velocity=(3., 4., 0.)):
    t = np.arange(round(fs*seconds)+offset+11)/fs
    base = np.array([[0., 0., 0.], [30., 0., 2.], [0., 20., 1.]])
    points = base[None]+t[:, None, None]*np.asarray(velocity)
    return points, np.zeros(points.shape[:2]), offset, offset+round(fs*seconds)


def rotation(fs=100, seconds=4, offset=13):
    t = np.arange(round(fs*seconds)+offset+11)/fs
    angle = t*2
    base = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 2., 0.]])
    points = np.empty((len(t), 3, 3))
    points[:, :, 0] = np.cos(angle)[:, None]*base[:, 0]-np.sin(angle)[:, None]*base[:, 1]
    points[:, :, 1] = np.sin(angle)[:, None]*base[:, 0]+np.cos(angle)[:, None]*base[:, 1]
    points[:, :, 2] = 0
    return points, np.zeros(points.shape[:2]), offset, offset+round(fs*seconds)
