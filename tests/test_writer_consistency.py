"""Checks of the data actually produced for different Writer input options."""

import os

import lalpulsar
import numpy as np
import pytest

import pyfstat
from pyfstat.utils import (
    convert_aPlus_aCross_to_h0_cosi,
    convert_h0_cosi_to_aPlus_aCross,
    get_covering_band,
    get_sft_as_arrays,
    get_sft_constraints_from_tstart_duration,
)

T0 = 1000000000
TSFT = 1800
SIGNAL = {
    "F0": 30.0,
    "Alpha": 0.7,
    "Delta": 0.8,
    "h0": 1e-23,
    "cosi": 1.0,
    "tref": T0,
}
ARGS = {
    "tstart": T0,
    "duration": 48 * TSFT,
    "sqrtSX": 1e-23,
    "Band": 0.3,
    "randSeed": 1,
}


def make(outdir, writer=pyfstat.Writer, **kwargs):
    kwargs = {"label": "Test", "detectors": "H1", **ARGS, **kwargs}
    kwargs.setdefault("signal_parameters", SIGNAL.copy())
    w = writer(outdir=str(outdir), **kwargs)
    w.make_data()
    return w


def noise_floors(sftfilepath):
    data = get_sft_as_arrays(sftfilepath)[2]
    return {
        IFO: np.sqrt(np.mean(np.abs(x.astype(complex)) ** 2) * 2 / TSFT)
        for IFO, x in data.items()
    }


def test_noise_sfts_changed(tmp_path):
    floors = []
    for i, sqrtSX in enumerate((1e-23, 3e-23)):
        noise = make(
            tmp_path, label="Noise", signal_parameters=None, F0=30.0, sqrtSX=sqrtSX
        )
        # avoid depending on the time stamp resolution of the file system
        newer = os.path.getmtime(noise.sftfilepath) + 10 * i
        os.utime(noise.sftfilepath, (newer, newer))
        w = make(
            tmp_path,
            noiseSFTs=noise.sftfilepath,
            signal_parameters={**SIGNAL, "h0": 1e-24},
            sqrtSX=None,
            Band=None,
        )
        floors.append(noise_floors(w.sftfilepath)["H1"])
    assert floors[1] / floors[0] == pytest.approx(3.0, rel=0.1)


@pytest.mark.parametrize("detectors", [None, "H1,L1", "L1,H1"])
def test_timestamps_dict_with_detectors(tmp_path, detectors):
    timestamps = {
        "H1": list(range(T0, T0 + 4 * TSFT, TSFT)),
        "L1": T0 + 86400 + TSFT * np.arange(4),
    }
    w = make(
        tmp_path,
        detectors=detectors,
        timestamps=timestamps,
        tstart=None,
        duration=None,
    )
    times = get_sft_as_arrays(w.sftfilepath)[1]
    for IFO in timestamps:
        np.testing.assert_array_equal(times[IFO], timestamps[IFO])


def test_timestamps_as_python_list(tmp_path):
    timestamps = [T0 + i * TSFT for i in range(4)]
    w = make(
        tmp_path,
        detectors="H1",
        timestamps=timestamps,
        tstart=None,
        duration=None,
    )
    times = get_sft_as_arrays(w.sftfilepath)[1]["H1"]
    np.testing.assert_array_equal(times, timestamps)


def test_noise_sfts_with_tstart_only(tmp_path):
    noise = make(tmp_path, label="Noise", signal_parameters=None, F0=30.0)
    w = make(
        tmp_path,
        noiseSFTs=noise.sftfilepath,
        tstart=T0 + 40 * TSFT,
        duration=None,
        sqrtSX=None,
        Band=None,
    )
    times = get_sft_as_arrays(w.sftfilepath)[1]["H1"]
    np.testing.assert_array_equal(times, T0 + TSFT * np.arange(40, 48))
    constraint = get_sft_constraints_from_tstart_duration(T0)
    assert constraint.minStartTime == T0
    assert constraint.maxStartTime is None


@pytest.mark.parametrize("sqrtSX", ["1e-23,4e-23", [1e-23, 4e-23]])
@pytest.mark.parametrize("detectors", ["H1,L1", "L1,H1"])
def test_sqrtSX_order_and_prediction(tmp_path, sqrtSX, detectors):
    w = make(
        tmp_path,
        sqrtSX=sqrtSX,
        detectors=detectors,
        signal_parameters={**SIGNAL, "h0": 2e-24},
    )
    floors = noise_floors(w.sftfilepath)
    first, second = detectors.split(",")
    assert floors[second] / floors[first] == pytest.approx(4.0, rel=0.1)
    search = pyfstat.ComputeFstat(
        tref=T0,
        sftfilepattern=w.sftfilepath,
        assumeSqrtSX=[1e-23, 4e-23] if first == "H1" else [4e-23, 1e-23],
        minCoverFreq=29.95,
        maxCoverFreq=30.05,
    )
    twoF = search.get_fullycoherent_twoF(
        params={key: SIGNAL[key] for key in ["F0", "Alpha", "Delta"]}
    )
    assert w.predict_fstat() == pytest.approx(twoF, rel=0.1)


def test_predict_fstat_with_noise_sfts_and_extra_noise(tmp_path):
    noise = make(tmp_path, label="Noise", signal_parameters=None, F0=30.0)
    clean = make(tmp_path, label="Inj")
    w = make(tmp_path, noiseSFTs=noise.sftfilepath, sqrtSX=1e-25, Band=None)
    assert w.predict_fstat() == pytest.approx(clean.predict_fstat(), rel=0.1)


def test_glitch_writer_predict_fstat(tmp_path):
    glitch = make(tmp_path, pyfstat.GlitchWriter, dtglitch=86400 // 2, delta_F0=1e-6)
    assert glitch.predict_fstat() == pytest.approx(make(tmp_path).predict_fstat())


@pytest.mark.parametrize("writer", [pyfstat.Writer, pyfstat.make_sfts.LineWriter])
def test_window_without_parameter(tmp_path, writer):
    signal = {**SIGNAL, "phi": 0.0}
    make(
        tmp_path,
        writer,
        SFTWindowType="hann",
        duration=4 * TSFT,
        signal_parameters=signal,
    )


@pytest.fixture
def artifact_args(tmp_path):
    return {
        "label": "Art",
        "outdir": str(tmp_path),
        "tstart": T0,
        "duration": 4 * TSFT,
        "F0": 30.0001,
        "Band": 1,
        "Pmod_amp": 0,
        "detectors": "H1",
    }


@pytest.mark.parametrize("num_threads", [1, 2])
def test_artifact_noise_is_independent_between_sfts(artifact_args, num_threads):
    w = pyfstat.make_sfts.FrequencyModulatedArtifactWriter(
        h0=0, sqrtSX=1e-23, randSeed=5, **artifact_args
    )
    w.make_data(num_threads=num_threads)
    data = get_sft_as_arrays(w.sftfilepath)[2]["H1"].astype(complex)
    corr = np.abs(np.corrcoef(data.T))
    assert np.max(corr - np.eye(len(corr))) < 0.2


def test_artifact_default_tref(artifact_args):
    w = pyfstat.make_sfts.FrequencyModulatedArtifactWriter(h0=1, **artifact_args)
    assert w.tref == T0


def test_amplitude_conversion_mixed_scalar_and_array():
    h0 = np.array([1.0, 2.0, 3.0])
    aPlus, aCross = convert_h0_cosi_to_aPlus_aCross(h0, 0.5)
    np.testing.assert_allclose(aCross, 0.5 * h0)
    h0_back, cosi_back = convert_aPlus_aCross_to_h0_cosi(aPlus, aCross)
    np.testing.assert_allclose(h0_back, h0)
    np.testing.assert_allclose(cosi_back, 0.5)
    h0, cosi = convert_aPlus_aCross_to_h0_cosi([1.0, 2.0], 1)
    np.testing.assert_allclose(h0, [1, 2 + np.sqrt(3)])
    assert convert_aPlus_aCross_to_h0_cosi(1, 1) == (1, 1)


def test_covering_band_without_ranges():
    fkdot = np.zeros(lalpulsar.PULSAR_MAX_SPINS)
    fkdot[0] = 30.0
    fmin, fmax = get_covering_band(T0, T0, T0 + 86400, fkdot)
    assert 29.99 < fmin < 30 < fmax < 30.01


@pytest.mark.parametrize("detector_names", ["H1", ["H1"], "H1,L1"])
def test_Nstar_estimate_input_forms(detector_names):
    prior = {
        "Alpha": 0.7,
        "Delta": -0.3,
        "F0": {"type": "unif", "lower": 30 - 1e-5, "upper": 30 + 1e-5},
        "F1": -1e-10,
        "F2": {"type": "unif", "lower": 0, "upper": 1e-17},
    }
    # searching over F2 without F1 cannot be handled by the supersky metric
    with pytest.raises(ValueError, match="spindown"):
        pyfstat.optimal_setup_functions.get_Nstar_estimate(
            2, T0, T0, T0 + 20 * 86400, prior, detector_names
        )
    prior.update({"F1": {"type": "unif", "lower": -1e-10, "upper": 0}, "F2": 0.0})
    Nstar = pyfstat.optimal_setup_functions.get_Nstar_estimate(
        2, T0, T0, T0 + 20 * 86400, prior, detector_names
    )
    assert Nstar > 1
