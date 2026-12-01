"""Synthetic reordered channels and a summary between source rows."""
def build():
    from mvc_reference import audit_reference, align_reference
    headers=['FileName','b','a']
    rows=[['one',20,2],['Max value',20,4],['two',10,4]]
    return [dict(name='summary_middle',args=[headers,rows],kwargs={}),
        dict(name='reordered_request',call=lambda: align_reference(audit_reference(headers,rows),['a','b'])),
        dict(name='formula_rejected',call=lambda: align_reference(audit_reference(
            ['FileName','a'],[['one',2],['Max value','=MAX(B2:B2)']]),['a'])),
        dict(name='unresolved_request',call=lambda: align_reference(audit_reference(headers,rows),['other']))]
