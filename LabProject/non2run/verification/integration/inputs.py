"""Invented fixtures only. Expected values live in checks.py."""
from reproduction_synthetic import compose_trial, fixture


def build():
    return [dict(name='invented_two_rates_and_reversed_denominators', args=[fixture()])]
