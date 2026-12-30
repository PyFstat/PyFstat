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
