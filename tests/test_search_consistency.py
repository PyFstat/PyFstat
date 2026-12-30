"""Cross-checks of grid and MCMC searches: options, outputs and reuse of old results."""

import os

import lalpulsar
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats

import pyfstat

T0 = 1000000000
DAY = 86400
SIGNAL = {
    "F0": 30.0,
    "F1": -1e-10,
    "F2": 0.0,
    "Alpha": 0.7,
    "Delta": -0.3,
    "h0": 5e-24,
    "cosi": 0.3,
    "psi": 0.4,
    "phi": 1.0,
    "tref": T0,
}
POINT = {key: SIGNAL[key] for key in ["F0", "F1", "F2", "Alpha", "Delta"]}
COVER = {"minCoverFreq": 29.95, "maxCoverFreq": 30.05}


def make_sfts(outdir, writer=pyfstat.Writer, **kwargs):
    kwargs = {
        "label": "Test",
        "tstart": T0,
        "duration": 4 * DAY,
        "detectors": "H1,L1",
        "signal_parameters": SIGNAL.copy(),
        "sqrtSX": 1e-23,
        "Band": 0.3,
        "randSeed": 42,
        **kwargs,
    }
    w = writer(outdir=str(outdir), **kwargs)
    w.make_data()
    return w


def search_args(writer, **kwargs):
    return {
        "tref": T0,
        "sftfilepattern": writer.sftfilepath,
        "minStartTime": writer.tstart,
        "maxStartTime": writer.tend,
        **COVER,
        **kwargs,
    }


def coherent_twoF(writer, t0, t1, params=POINT, **kwargs):
    search = pyfstat.ComputeFstat(
        **search_args(writer, minStartTime=int(t0), maxStartTime=int(t1), **kwargs)
    )
    return search.get_fullycoherent_twoF(params=params)


def grid_args(writer, outdir, **kwargs):
    args = {f"{key}s": [val] for key, val in POINT.items()}
    return {
        "label": "grid",
        "outdir": str(outdir),
        **search_args(writer),
        **args,
        **kwargs,
    }


def mcmc(cls, writer, outdir, **kwargs):
    prior = {**POINT, "F0": {"type": "unif", "lower": 30 - 1e-6, "upper": 30 + 1e-6}}
    prior.update(kwargs.pop("extra_prior", {}))
    return cls(
        **{
            "theta_prior": prior,
            "label": "mcmc",
            "outdir": str(outdir),
            "nsteps": [2, 2],
            "nwalkers": 4,
            **search_args(writer),
            **kwargs,
        }
    )


@pytest.fixture(scope="module")
def two_ifo_data(tmp_path_factory):
    return make_sfts(tmp_path_factory.mktemp("two_ifo"))


@pytest.mark.parametrize("nsegs", [1, 2])
def test_grid_search_options(two_ifo_data, tmp_path, nsegs):
    results = {}
    for sqrtSX in ("1e-23,1e-23", "2e-23,2e-23"):
        search = pyfstat.GridSearch(
            **grid_args(
                two_ifo_data,
                tmp_path,
                label=f"s{sqrtSX[0]}",
                nsegs=nsegs,
                assumeSqrtSX=sqrtSX,
            )
        )
        search.run()
        results[sqrtSX] = search.data["twoF"][0]
    assert results["2e-23,2e-23"] == pytest.approx(results["1e-23,1e-23"] / 4, rel=1e-3)


@pytest.mark.parametrize(
    "cls, kwargs",
    [
        (pyfstat.MCMCSearch, {}),
        (pyfstat.MCMCSemiCoherentSearch, {"nsegs": 2}),
        (
            pyfstat.MCMCGlitchSearch,
            {
                "extra_prior": {
                    "delta_F0": 0.0,
                    "delta_F1": 0.0,
                    "tglitch": float(T0 + 2 * DAY),
                }
            },
        ),
        (
            pyfstat.MCMCTransientSearch,
            {
                "extra_prior": {
                    "transient_tstart": float(T0),
                    "transient_duration": 4.0 * DAY,
                }
            },
        ),
    ],
)
def test_mcmc_options_reach_the_search(two_ifo_data, tmp_path, cls, kwargs):
    search = mcmc(
        cls,
        two_ifo_data,
        tmp_path,
        assumeSqrtSX=[1e-23, 1e-23],
        RngMedWindow=51,
        SSBprec=lalpulsar.SSBPREC_RELATIVISTIC,
        **kwargs,
    )
    search._initiate_search_object()
    for key in "assumeSqrtSX", "RngMedWindow", "SSBprec":
        assert getattr(search.search, key) == getattr(search, key)
