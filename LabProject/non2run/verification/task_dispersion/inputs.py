"""Invented recordings and four-point geometry, not study observations."""
import numpy as np
from task_dispersion import marker_window, ellipse_geometry


def build():
    return [dict(name='invented_recording_window',call=lambda:marker_window(np.zeros((250,2,3)),np.zeros((250,2)),10,3,20)),
            dict(name='invented_geometry',call=lambda:ellipse_geometry([[2,0],[-2,0],[0,1],[0,-1]],2.45))]
