"""The bootstrap fits skip lmfit for speed. These tests hold them to lmfit's exact answer."""

import importlib
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(REPO, "bin"))
calc = importlib.import_module("calculate-loq")


@pytest.fixture(scope="module")
def resamples():
    """Three bootstrap resamples of every peptide in the sample dataset."""
    df = calc.read_input(os.path.join(REPO, "data", "one_protein.csv"),
                         os.path.join(REPO, "data", "filename2samplegroup_map.csv"))
    out = []
    for _, subset in df.groupby("peptide"):
        x = subset["curvepoint"].to_numpy(dtype=float)
        y = subset["area"].to_numpy(dtype=float)
        for seed in range(3):
            rows = np.random.default_rng(seed).choice(len(y), size=len(y))
            if np.unique(y[rows]).size > 1:
                out.append((x[rows], y[rows], calc._fit_weights(x[rows])))
    assert len(out) > 50
    return out


def lmfit_params(x, y, w, model):
    params = calc._fit_one_model(x, y, w, model)[0].params
    return tuple(params[name].value for name in ("a", "b", "c", "c_high"))


@pytest.mark.parametrize("model", ["piecewise", "bilinear", "trilinear"])
def test_direct_fit_equals_lmfit(resamples, model, monkeypatch):
    expected = [lmfit_params(x, y, w, model) for x, y, w in resamples]

    # with lmfit out of reach, a match cannot come from the fallback
    def no_fallback(*args):
        raise AssertionError("fell back to lmfit")
    monkeypatch.setattr(calc, "_fit_one_model", no_fallback)

    assert [calc._fit_params_direct(x, y, w, model) for x, y, w in resamples] == expected


def test_linregress_equals_lmfit(resamples):
    for x, y, w in resamples:
        assert calc.linregress(x, y, w) == calc._linregress_lmfit(x, y, w)


def test_unconverged_fit_falls_back_to_lmfit(resamples, monkeypatch):
    x, y, w = resamples[0]
    expected = lmfit_params(x, y, w, "bilinear")

    def give_up(*args):
        raise calc._UseLmfit
    monkeypatch.setattr(calc, "_leastsq_direct", give_up)
    assert calc._fit_params_direct(x, y, w, "bilinear") == expected
