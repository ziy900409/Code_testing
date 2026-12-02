"""Create the MR variant once; only role constants change in the accepted geometry."""
from pathlib import Path
HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
text=(UNIT/'tools/finger_angle_score.py').read_text(encoding='utf-8').split('\ndef pair_records(')[0]
text=text.replace('I–M integration','M–R integration').replace('from collections import Counter\nimport re\n\n','')
text=text.replace("ROLES = ('R.I.Finger1', 'R.I.Finger2', 'R.M.Finger1', 'R.M.Finger2')",
                  "ROLES = ('R.M.Finger1', 'R.M.Finger2', 'R.R.Finger1', 'R.R.Finger2')")
text=text.replace("NATIVE = ('RID1', 'RID2', 'RMD1', 'RMD2')", "NATIVE = ('RMD1', 'RMD2', 'RRG1', 'RRG2')")
with (UNIT/'tools/finger_mr_angle.py').open('x',encoding='utf-8',newline='\n') as stream:stream.write(text)
print('MR_CORE_COMPOSED_FROM_ACCEPTED_GEOMETRY')
