"""Cross-checks of the core and glitch classes against independent ComputeFstat evaluations."""

from types import SimpleNamespace

import numpy as np
import pytest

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


def test_grid_glitch_search_output(tmp_path):
    delta_F0 = 8e-6
    tglitch = T0 + 2 * DAY
    data = make_sfts(
        tmp_path, pyfstat.GlitchWriter, dtglitch=2 * DAY, delta_F0=delta_F0
    )
    expected = coherent_twoF(data, T0, tglitch) + coherent_twoF(
        data, tglitch, data.tend, {**POINT, "F0": POINT["F0"] + delta_F0}
    )
    search = pyfstat.GridGlitchSearch(
        **grid_args(
            data,
            tmp_path,
            delta_F0s=[delta_F0],
            tglitchs=[tglitch],
            singleFstats=True,
        )
    )
    search.run()
    assert search.data["twoF"][0] == pytest.approx(expected, rel=1e-3)
    for IFO in "H1", "L1":
        single = pyfstat.GridGlitchSearch(
            **grid_args(
                data,
                tmp_path,
                label=IFO,
                delta_F0s=[delta_F0],
                tglitchs=[tglitch],
                detectors=IFO,
            )
        )
        single.run()
        assert single.search.detector_names == [IFO]
        assert search.data[f"twoF{IFO}"][0] == pytest.approx(
            single.data["twoF"][0], rel=1e-3
        )
    with pytest.raises(ValueError, match="absolute GPS"):
        pyfstat.GridGlitchSearch(**grid_args(data, tmp_path, tglitchs=[2 * DAY]))


def test_semicoherent_twoFX_per_segment(two_ifo_data, tmp_path):
    search = pyfstat.SemiCoherentSearch(
        "sc", str(tmp_path), nsegs=2, singleFstats=True, **search_args(two_ifo_data)
    )
    search.get_semicoherent_det_stat(params=POINT, record_segments=True)
    np.testing.assert_allclose(
        search.twoFX_per_segment.sum(axis=1), search.twoFX, rtol=1e-6
    )


def test_data_starting_after_minStartTime(tmp_path):
    """Some or all detectors may start later than minStartTime."""
    H1 = make_sfts(tmp_path, label="DataH", detectors="H1")
    L1 = make_sfts(
        tmp_path, label="DataL", detectors="L1", tstart=T0 + DAY // 2, duration=3 * DAY
    )
    mid = T0 + 2 * DAY
    segments = [(T0, mid), (mid, H1.tend)]
    expected = [
        sum(coherent_twoF(data, *segment) for segment in segments) for data in (H1, L1)
    ]
    args = search_args(H1, sftfilepattern=f"{H1.sftfilepath};{L1.sftfilepath}")
    search = pyfstat.SemiCoherentSearch("sc", str(tmp_path), nsegs=2, BSGL=True, **args)
    search.get_semicoherent_det_stat(params=POINT)
    np.testing.assert_allclose(search.twoFX[:2], expected, rtol=1e-3)
    # transient-BSGL needs the late detector separately, and used to fail
    search = pyfstat.ComputeFstat(BSGL=True, transientWindowType="rect", **args)
    search.get_fullycoherent_detstat(params=POINT)
    np.testing.assert_allclose(search.twoFXatMaxTwoF[:2], search.twoFX[:2], rtol=1e-3)
    # single detector
    search = pyfstat.SemiCoherentSearch(
        "sc",
        str(tmp_path),
        nsegs=2,
        **{**search_args(L1), "minStartTime": T0, "maxStartTime": H1.tend},
    )
    assert search.get_semicoherent_det_stat(params=POINT) == pytest.approx(
        expected[1], rel=1e-3
    )
