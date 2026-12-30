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


@pytest.mark.parametrize("theta0_idx", [0, 1, 2])
def test_glitch_thetas_for_all_theta0_idx(theta0_idx):
    jumps = pyfstat.core.SearchForSignalWithJumps()
    jumps.tref = T0 + 1.5 * DAY
    tbounds = T0 + DAY * np.array([0, 1, 2, 4])
    deltas = np.array([[0, 3e-6, 1e-12, 0], [0, 7e-6, -2e-12, 0]])
    forward = jumps._calculate_thetas([0, 30.0, -1e-10, 0], deltas, tbounds)
    thetas = jumps._calculate_thetas(
        forward[theta0_idx], deltas, tbounds, theta0_idx=theta0_idx
    )
    np.testing.assert_allclose(
        np.array(thetas)[:, 1:], np.array(forward)[:, 1:], rtol=1e-13
    )


@pytest.mark.parametrize("nglitch, theta0_idx", [(1, 0), (1, 1), (2, 1)])
def test_glitch_cumulative_plot(tmp_path, nglitch, theta0_idx):
    jumps = {"delta_F0": [4e-6, 5e-6][:nglitch], "delta_F1": [1e-12, 0][:nglitch]}
    dtglitch = 6 * DAY * np.arange(1, nglitch + 1)
    data = make_sfts(
        tmp_path,
        pyfstat.GlitchWriter,
        detectors="H1",
        duration=6 * DAY * (nglitch + 1),
        dtglitch=dtglitch,
        delta_phi=[0] * nglitch,
        delta_F2=[0] * nglitch,
        **jumps,
    )
    unif = {"type": "unif", "lower": 0, "upper": 1e-5}
    search = mcmc(
        pyfstat.MCMCGlitchSearch,
        data,
        tmp_path,
        nglitch=nglitch,
        theta0_idx=theta0_idx,
        extra_prior={
            "delta_F0": unif,
            "delta_F1": unif,
            "tglitch": {"type": "unif", "lower": T0, "upper": data.tend},
        },
    )
    search._initiate_search_object()
    thetas = data._calculate_thetas(data.theta, data.delta_thetas, data.tbounds)
    search.theta_prior["F1"] = thetas[theta0_idx][2]
    sample = [thetas[theta0_idx][1], *jumps["delta_F0"], *jumps["delta_F1"]]
    search.samples = np.array([[*sample, *(T0 + dtglitch)]])
    search.lnlikes = np.array([1.0])
    ax = search.plot_cumulative_max(savefig=False)
    assert len(ax.lines) == nglitch + 1
    for i, line in enumerate(ax.lines):
        params = {**POINT, "F0": thetas[i][1], "F1": thetas[i][2]}
        assert line.get_ydata()[-1] == pytest.approx(
            coherent_twoF(data, data.tbounds[i], data.tbounds[i + 1], params), rel=1e-2
        )


def test_cuda_rect_kernel_writes_all_rows():
    """No GPU needed: the t0 row index must be checked against the number of t0 rows."""
    path = pyfstat.tcw_fstat_map_funcs._get_absolute_kernel_path(
        "cudaTransientFstatRectWindow"
    )
    with open(path) as f:
        code = f.read()
    assert "(m < N_t0Range) && (n < N_tauRange)" in code
    assert "(m < N_tauRange)" not in code


def test_cuda_device_name_matching(monkeypatch):
    """Device names must be compared as str, not bytes."""
    tcw = pyfstat.tcw_fstat_map_funcs

    class FakeDevice:
        def __init__(self, idx):
            self.idx = idx

        @staticmethod
        def count():
            return 1

        def name(self):
            return "NVIDIA GeForce RTX 5060"

        def total_memory(self):
            return 8 * 2**30

    fake_ctx = SimpleNamespace(detach=lambda: None, pop=lambda: None, push=lambda: None)
    fake_drv = SimpleNamespace(
        get_version=lambda: (12, 0, 0),
        init=lambda: None,
        Device=FakeDevice,
    )
    fake_pycuda = SimpleNamespace(
        tools=SimpleNamespace(make_default_context=lambda: fake_ctx),
        _driver=SimpleNamespace(LogicError=RuntimeError),
    )
    monkeypatch.setattr(
        tcw, "_get_transient_fstat_map_features", lambda: {"lal": True, "pycuda": True}
    )
    monkeypatch.setattr(tcw, "drv", fake_drv, raising=False)
    monkeypatch.setattr(tcw, "pycuda", fake_pycuda, raising=False)
    monkeypatch.setattr(tcw, "_print_GPU_memory_MB", lambda *args: None)
    monkeypatch.delenv("CUDA_DEVICE", raising=False)

    features, ctx = tcw.init_transient_fstat_map_features(
        feature="pycuda", cudaDeviceName="RTX"
    )
    assert features["pycuda"] is True
    assert ctx is fake_ctx


def test_binary_parameters_are_reset(two_ifo_data):
    search = pyfstat.ComputeFstat(**search_args(two_ifo_data))
    isolated = search.get_fullycoherent_twoF(params=POINT)
    binary = {"asini": 0.1, "period": 5 * DAY, "tp": T0, "ecc": 0.0, "argp": 0.0}
    assert search.get_fullycoherent_twoF(params={**POINT, **binary}) < 0.5 * isolated
    assert search.get_fullycoherent_twoF(params=POINT) == isolated


@pytest.mark.parametrize(
    "transient_args",
    [
        {},
        {"transientWindowType": "rect", "t0Band": DAY, "tauBand": DAY},
        {"transientWindowType": "rect", "BtSG": True},
    ],
)
def test_cumulative_twoF_does_not_depend_on_search_setup(two_ifo_data, transient_args):
    search = pyfstat.ComputeFstat(**search_args(two_ifo_data), **transient_args)
    before = search.get_fullycoherent_detstat(params=POINT)
    _, durations, twoFs = search.calculate_twoF_cumulative(params=POINT, num_segments=3)
    for duration, twoF in zip(durations, twoFs):
        assert twoF == pytest.approx(
            coherent_twoF(two_ifo_data, T0, T0 + duration), rel=0.02
        )
    assert search.transientWindowType == transient_args.get("transientWindowType")
    assert search.get_fullycoherent_detstat(params=POINT) == before


def test_sqrtSX_input_forms(two_ifo_data):
    twoFs = [
        pyfstat.ComputeFstat(
            assumeSqrtSX=val, **search_args(two_ifo_data)
        ).get_fullycoherent_twoF(params=POINT)
        for val in (1e-23, "1e-23", [1e-23, 1e-23], "1e-23,1e-23")
    ]
    assert len(set(twoFs)) == 1
    onthefly = {
        **search_args(two_ifo_data, sftfilepattern=None),
        "assumeSqrtSX": 1e-23,
        "injectSources": SIGNAL,
        "singleFstats": True,
    }
    assert np.isfinite(
        pyfstat.ComputeFstat(
            detectors="H1,L1",
            injectSqrtSX=1e-23,
            randSeed=1,
            **{k: v for k, v in onthefly.items() if k != "singleFstats"},
        ).get_fullycoherent_twoF(params=POINT)
    )
    results = []
    for detectors in "H1,L1", "L1,H1":
        search = pyfstat.ComputeFstat(detectors=detectors, **onthefly)
        search.get_fullycoherent_detstat(params=POINT)
        results.append(dict(zip(search.detector_names, search.twoFX)))
    assert results[0] == results[1]


def test_onthefly_transient_injection(two_ifo_data):
    args = search_args(
        two_ifo_data, sftfilepattern=None, detectors="H1", assumeSqrtSX=1e-23
    )
    transient = {
        "transientWindowType": "rect",
        "transientStartTime": T0,
        "transientTau": 2 * DAY,
    }
    search = pyfstat.ComputeFstat(
        injectSources={**SIGNAL, **transient}, transientWindowType="rect", **args
    )
    first = search.get_fullycoherent_detstat(params=POINT, tend=T0 + 2 * DAY)
    second = search.get_fullycoherent_detstat(params=POINT, tstart=T0 + 2 * DAY)
    assert first > 1000
    assert second < 1
