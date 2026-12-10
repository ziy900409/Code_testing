"""Small synthetic trace cases; no subject-derived data."""
import motion_time_robustness_summaries as m


def build():
    return [dict(name='closed_band',call=lambda:m.near_threshold([4,5,6,8],100,[5],[.2])),
        dict(name='global_mask_three_bins',call=lambda:m.time_bins(
            [0,0,10,10,0,0,10,10,10,10],
            [False,False,True,True,False,False,True,True,True,True],100,offset=13))]
