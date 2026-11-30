"""Small synthetic export inputs; expected results live in the tests."""


def build():
    return [
        {'name': 'blank_time_and_signal_rounding',
         'args': [['0.000000', '', '0.002000', '0.003000'], ['1.00','0.00','-2.00','0.00'], [1.,0.,-2.006,0.], 1000.]},
        {'name': 'preserved_nonzero_first_time',
         'args': [['0.100000','0.101000','0.102000'], ['0','0','0'], [0.,0.,0.], 1000.]},
    ]
