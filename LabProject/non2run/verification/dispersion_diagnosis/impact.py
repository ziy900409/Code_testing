"""Invented alternatives: diagnostic sensitivity, never a choice of formal method."""
import json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from dispersion_diagnostics import covariance_partition,body_relative
from reproduction_io import dump
from reproduction_synthetic import jsonable
sys.path.insert(0,str(HERE))
from inputs import build


def main():
    p=np.array([[0,0],[2,0],[0,4],[2,4]],float)
    fine=covariance_partition(p,[0,0,1,1]);whole=covariance_partition(p,[0,0,0,0])
    cases=build();local=cases[-1]['call']()
    result=dict(input_type='SYNTHETIC_ASSUMPTIONS_NOT_LAB_DATA',
        grouping_fine_between_trace_share=fine['between_trace_share'],
        grouping_whole_between_trace_share=whole['between_trace_share'],
        same_total_covariance=bool(np.allclose(fine['total'],whole['total'])),
        body_known_vector_max_error=float(np.max(np.abs(local-[1.5,0,-1]))),
        role='Sensitivity of grouping and coordinate probe only; neither replaces formal global XY ellipse.')
    dump(HERE/'IMPACT.json',jsonable(result));print(json.dumps(result))


if __name__=='__main__':main()
