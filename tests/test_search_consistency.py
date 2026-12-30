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


def test_mcmc_transient_BtSG_likelihood(two_ifo_data, tmp_path):
    prior = {"transient_tstart": float(T0), "transient_duration": 4.0 * DAY}
    logls = []
    for BtSG in True, False:
        search = mcmc(
            pyfstat.MCMCTransientSearch,
            two_ifo_data,
            tmp_path,
            BtSG=BtSG,
            label=f"b{BtSG}",
            extra_prior=prior,
        )
        search.run(plot_walkers=False, save_loudest=False)
        logls.append([search._logl([F0], search.search) for F0 in (30.0, 30 + 5e-7)])
        max_d, max_twoF = search.get_max_twoF()
        assert max_twoF == pytest.approx(
            coherent_twoF(
                two_ifo_data, T0, two_ifo_data.tend, {**POINT, "F0": max_d["F0"]}
            ),
            rel=1e-3,
        )
    # for a single (t0,tau) template, both are the same Bayes factor
    np.testing.assert_allclose(logls[0], logls[1], rtol=1e-4)


def test_mcmc_BSGL_exports_twoF_including_F3(two_ifo_data, tmp_path):
    F3 = 5e-19
    search = mcmc(
        pyfstat.MCMCSearch, two_ifo_data, tmp_path, BSGL=True, extra_prior={"F3": F3}
    )
    search.run(plot_walkers=False, save_loudest=False)
    row = pyfstat.utils.read_txt_file_with_header(search.samples_file)[0]
    params = {**POINT, "F0": row["F0"], "F3": F3}
    assert row["twoF"] == pytest.approx(
        coherent_twoF(two_ifo_data, T0, two_ifo_data.tend, params), rel=1e-3
    )


def test_mcmc_max_twoF_with_infinite_likelihoods(two_ifo_data, tmp_path):
    search = mcmc(pyfstat.MCMCSearch, two_ifo_data, tmp_path)
    search._initiate_search_object()
    search.samples = np.arange(4.0)[:, None]
    search.lnlikes = np.array([-np.inf, 1.0, 9.0, 3.0])
    max_d, _ = search.get_max_twoF()
    assert max_d["F0"] == 2.0


def test_mcmc_evidence(two_ifo_data, tmp_path):
    search = mcmc(pyfstat.MCMCSearch, two_ifo_data, tmp_path)
    search.betas = np.array([1.0, 0.5, 0.0])
    search.all_lnlikelihood = np.array([4.0, 2.0, 0.0])[:, None, None]
    assert search.compute_evidence()[0] == pytest.approx(2.0 / np.log(10))


def test_mcmc_p_value_bounds(two_ifo_data, tmp_path):
    search = mcmc(
        pyfstat.MCMCGlitchSearch,
        two_ifo_data,
        tmp_path,
        nglitch=1,
        extra_prior={
            "delta_F0": 0.0,
            "delta_F1": 0.0,
            "tglitch": float(T0 + 2 * DAY),
        },
    )
    p_mid = search._p_val_twoFhat(20.0, [1, 1])
    assert p_mid == pytest.approx(stats.chi2.sf(20.0, df=8), rel=0.05)
    p_loud = search._p_val_twoFhat(600.0, [1, 1])
    assert 0.0 <= p_loud <= 1.0
    assert p_loud == 0.0


@pytest.mark.parametrize(
    "changes",
    [{"tref": T0 + DAY}, {"detectors": "H1"}, {"assumeSqrtSX": "2e-23,2e-23"}],
)
def test_mcmc_old_data_not_reused_for_different_setup(two_ifo_data, tmp_path, changes):
    run_args = {
        "plot_walkers": False,
        "save_loudest": False,
        "export_samples": False,
    }
    mcmc(pyfstat.MCMCSearch, two_ifo_data, tmp_path).run(**run_args)
    search = mcmc(pyfstat.MCMCSearch, two_ifo_data, tmp_path)
    search.run(**run_args)
    assert search.old_data_is_okay_to_use
    search = mcmc(pyfstat.MCMCSearch, two_ifo_data, tmp_path, **changes)
    search.run(**run_args)
    assert not search.old_data_is_okay_to_use


def test_grid_old_data_not_reused_if_any_sft_file_is_newer(tmp_path):
    data = make_sfts(tmp_path, duration=DAY)
    args = {**grid_args(data, tmp_path), "clean": False}
    pyfstat.GridSearch(**args).run()
    search = pyfstat.GridSearch(**args)
    search._get_input_data_array()
    assert search.check_old_data_is_okay_to_use() is not False

    newer = os.path.getmtime(search.out_file) + 10
    os.utime(data.sftfilenames[1], (newer, newer))
    assert search.check_old_data_is_okay_to_use() is False


def test_mcmc_old_data_not_reused_if_any_sft_file_is_newer(tmp_path):
    data = make_sfts(tmp_path, duration=DAY)
    run_args = {
        "plot_walkers": False,
        "save_loudest": False,
        "export_samples": False,
    }
    first = mcmc(pyfstat.MCMCSearch, data, tmp_path)
    first.run(**run_args)
    newer = os.path.getmtime(first.pickle_path) + 10
    os.utime(data.sftfilenames[1], (newer, newer))
    second = mcmc(pyfstat.MCMCSearch, data, tmp_path)
    assert second._check_old_data_is_okay_to_use() is False


@pytest.mark.parametrize("clean", [True, False])
def test_grid_search_input_and_output_options(two_ifo_data, tmp_path, clean):
    no_cover = {"minCoverFreq": None, "maxCoverFreq": None}
    dF0 = 2.0**-20
    F0s = (30.0 - 2 * dF0, 30.0 + 2 * dF0, dF0)
    args = grid_args(two_ifo_data, tmp_path, clean=clean, **{**no_cover, "F0s": F0s})
    search = pyfstat.GridSearch(**args, BSGL=True)
    search.run()
    assert len(search.data) == 5
    search.generate_loudest()
    arrays = {**args, "F0s": np.linspace(*F0s[:2], 5), "input_arrays": True}
    data = pyfstat.GridSearch(**{**arrays, "label": "arr"}).run(return_data=True)
    np.testing.assert_allclose(data["twoF"], search.data["twoF"], rtol=1e-6)
    rerun = pyfstat.GridSearch(**args, BSGL=True).run(return_data=True)
    np.testing.assert_allclose(rerun["twoF"], search.data["twoF"], rtol=1e-6)
    if clean:
        tsearch = pyfstat.TransientGridSearch(
            **grid_args(two_ifo_data, tmp_path, label="tclean", clean=True)
        )
        tsearch.run()
        assert len(tsearch.data) == 1


def test_plot_2D_key_order(two_ifo_data, tmp_path):
    dF0 = 2.0**-20
    dF1 = 2.0**-33
    search = pyfstat.GridSearch(
        **grid_args(
            two_ifo_data,
            tmp_path,
            F0s=[30.0 - 2 * dF0, 30.0 + 2 * dF0, dF0],
            F1s=[-3 * dF1, -1 * dF1, dF1],
        )
    )
    search.run()
    Zs = [
        np.array(search.plot_2D(x, y, savefig=False).collections[0].get_array())
        for x, y in (("F0", "F1"), ("F1", "F0"))
    ]
    np.testing.assert_array_equal(Zs[0].reshape(5, 3), Zs[1].reshape(3, 5).T)
    search.plot_2D("F0", "F1", savefig=False, add_mismatch=(30.0, -1e-10, 4 * DAY))
    fig, ax = plt.subplots()
    search.plot_1D("F0", ax=ax, savefig=True)
    plt.close(fig)


@pytest.mark.parametrize("reading_method", ["numpy", "pandas"])
def test_grid_file_semicoherent_and_single_template(
    two_ifo_data, tmp_path, reading_method
):
    gridfile = tmp_path / "grid.txt"
    with open(gridfile, "w") as f:
        f.write("%% columns:\n%% freq alpha delta f1dot f2dot f3dot\n")
        f.write("30 0.7 -0.3 -1e-10 0 0\n")
    args = search_args(two_ifo_data)
    search = pyfstat.SearchOverGridFile(
        "gf",
        str(tmp_path),
        gridfile=str(gridfile),
        nsegs=2,
        reading_method=reading_method,
        **args,
    )
    search.run()
    reference = pyfstat.SemiCoherentSearch("sc", str(tmp_path), nsegs=2, **args)
    assert search.data["twoF"][0] == pytest.approx(
        reference.get_semicoherent_det_stat(params=POINT), rel=1e-6
    )


def test_transient_grid_search_without_window_max_det_stat(two_ifo_data, tmp_path):
    search = pyfstat.TransientGridSearch(
        **grid_args(two_ifo_data, tmp_path, label="tnowin")
    )
    search.run()
    max_dict = search.get_max_det_stat()
    assert max_dict["twoF"] == pytest.approx(search.data["twoF"][0])


@pytest.mark.parametrize(
    "label, extra",
    [("detH1", {"detectors": "H1"}), ("sqrtSX", {"assumeSqrtSX": "2e-23,2e-23"})],
)
def test_generate_loudest_passes_search_options(two_ifo_data, tmp_path, label, extra):
    search = pyfstat.GridSearch(
        **grid_args(two_ifo_data, tmp_path, label=label, **extra)
    )
    search.run()
    search.generate_loudest()
    loudest_twoF = float(pyfstat.utils.read_par(search.loudest_file)["twoF"])
    assert loudest_twoF == pytest.approx(search.data["twoF"][0], rel=0.02)


def test_bilby_noise_log_likelihood_detector_and_precision(two_ifo_data, tmp_path):
    pytest.importorskip("bilby")
    from pyfstat.bilby_based_searches import PyFstatBilbyLikelihood

    search = mcmc(pyfstat.MCMCSearch, two_ifo_data, tmp_path, detectors="H1")
    search._initiate_search_object()
    lnL_H1 = PyFstatBilbyLikelihood(search).noise_log_likelihood()
    assert np.isfinite(lnL_H1)

    sqrtSX = 1e-24
    low_noise = make_sfts(
        tmp_path,
        label="LowNoise",
        detectors="H1",
        duration=2 * DAY,
        sqrtSX=sqrtSX,
        signal_parameters={**SIGNAL, "h0": 0.0},
    )
    search_low = mcmc(
        pyfstat.MCMCSearch, low_noise, tmp_path, label="low", assumeSqrtSX=sqrtSX
    )
    search_low._initiate_search_object()
    lnL_low = PyFstatBilbyLikelihood(search_low).noise_log_likelihood()
    arr = pyfstat.utils.get_sft_as_arrays(
        low_noise.sftfilepath,
        search_low.search.minCoverFreq,
        search_low.search.maxCoverFreq,
    )[2]["H1"].astype(np.complex128)
    power = np.abs(arr) ** 2
    norm = 1800.0 * sqrtSX**2 / 2.0
    expected = float(-np.sum(power / norm + np.log(np.pi * norm)))
    assert lnL_low == pytest.approx(expected, rel=1e-7)


def test_followup_with_run_setup(two_ifo_data, tmp_path):
    search = mcmc(pyfstat.MCMCFollowUpSearch, two_ifo_data, tmp_path)
    search.run(
        run_setup=[(2, 2), ((2, 2), 1, True)], plot_walkers=False, save_loudest=False
    )
    assert search.nsegs == 1


def test_write_par_includes_theta0_idx(two_ifo_data, tmp_path):
    search = mcmc(
        pyfstat.MCMCGlitchSearch,
        two_ifo_data,
        tmp_path,
        nglitch=1,
        extra_prior={
            "delta_F0": 0.0,
            "delta_F1": 0.0,
            "tglitch": float(T0 + 2 * DAY),
        },
    )
    search.run(plot_walkers=False, save_loudest=False, export_samples=False)
    search.write_par()
    par_file = tmp_path / "mcmc_median.par"
    lines = [
        line for line in par_file.read_text().splitlines() if not line.startswith("#")
    ]
    assert any(line.startswith("theta0_idx = 0") for line in lines)
