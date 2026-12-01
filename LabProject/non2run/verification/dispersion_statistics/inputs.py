"""Invented complete paired condition matrix."""
from dispersion_statistics import condition_anova,paired_comparisons


def build():
    x=[[5,4,2,1],[6,4,3,2],[7,4,1,6],[8,4,5,3]]
    conditions=['I','B','HS','DA']
    return [dict(name='invented_anova',call=lambda:condition_anova(x,conditions,'none')),
            dict(name='invented_paired_comparisons',call=lambda:paired_comparisons(x,conditions,.95,'bonferroni',6))]
