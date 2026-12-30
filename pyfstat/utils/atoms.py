import logging

import lalpulsar

logger = logging.getLogger(__name__)


def extract_singleIFOmultiFatoms_from_multiAtoms(
    multiAtoms: lalpulsar.MultiFstatAtomVector, X: int
) -> lalpulsar.MultiFstatAtomVector:
    """Extract a length-1 MultiFstatAtomVector from a larger MultiFstatAtomVector.

    The result is needed as input to ``lalpulsar.ComputeTransientFstatMap`` in some places.

    The new object is freshly allocated,
    and we do a deep copy of the actual per-timestamp atoms.

    Parameters
    ----------
    multiAtoms:
        Fully allocated multi-detector struct of `length > X`.
    X:
        The detector index for which to extract atoms.
    Returns
    -------
    singleIFOmultiFatoms: lalpulsar.MultiFstatAtomVector
        Length-1 MultiFstatAtomVector with only the data for detector `X`.
    """
    if X >= multiAtoms.length:
        raise ValueError(
            f"Detector index {X} is out of range for multiAtoms of length {multiAtoms.length}."
        )
    singleIFOmultiFatoms = lalpulsar.CreateMultiFstatAtomVector(1)
    singleIFOmultiFatoms.data[0] = lalpulsar.CreateFstatAtomVector(
        multiAtoms.data[X].length
    )
    # we deep-copy the entries of the atoms vector,
    # since just assigning the whole array can cause a segfault
    # from memory cleanup in looping over this function
    copy_FstatAtomVector(singleIFOmultiFatoms.data[0], multiAtoms.data[X])
    return singleIFOmultiFatoms


def pad_multiFatoms_to_start_time(
    multiAtoms: lalpulsar.MultiFstatAtomVector, tstart: int
) -> lalpulsar.MultiFstatAtomVector:
    """Make sure that a MultiFstatAtomVector starts no later than a given time.

    ``lalpulsar.ComputeTransientFstatMap`` does its time index computations with unsigned integers,
    so any window starting (more than half an SFT) before the first atom
    is not truncated to the available data,
    but wraps around to the end of it.
    Here we avoid this by prepending a single all-zero atom at (or just before) `tstart`,
    aligned with the time grid of the existing atoms.
    (Any remaining gap will be filled up by ``lalpulsar`` itself.)

    Parameters
    ----------
    multiAtoms:
        The per-detector atoms.
    tstart:
        The earliest transient window start time that will be requested.
    Returns
    -------
    paddedAtoms: lalpulsar.MultiFstatAtomVector
        The unchanged input object if it already starts early enough,
        otherwise a deep copy with one additional atom.
    """
    TAtom = multiAtoms.data[0].TAtom
    t0_data = min(
        int(atoms.data[0].timestamp) for atoms in multiAtoms.data if atoms.length > 0
    )
    if t0_data - int(tstart) <= TAtom // 2:
        return multiAtoms
    n_pad = -((int(tstart) - t0_data) // TAtom)
    paddedAtoms = lalpulsar.CreateMultiFstatAtomVector(multiAtoms.length)
    for X in range(multiAtoms.length):
        src = multiAtoms.data[X]
        offset = 1 if X == 0 else 0
        paddedAtoms.data[X] = lalpulsar.CreateFstatAtomVector(src.length + offset)
        dest = paddedAtoms.data[X]
        dest.TAtom = src.TAtom
        if offset:
            pad_atom = lalpulsar.FstatAtom()  # all fields initialised to zero
            pad_atom.timestamp = t0_data - n_pad * TAtom
            dest.data[0] = pad_atom
        for k in range(src.length):
            dest.data[k + offset] = src.data[k]
    return paddedAtoms


def copy_FstatAtomVector(
    dest: lalpulsar.FstatAtomVector, src: lalpulsar.FstatAtomVector
):
    """Deep-copy an FstatAtomVector with all its per-SFT FstatAtoms.

    The two vectors must have the same length,
    and the destination vector must already be allocated.

    Parameters
    ----------
    dest:
        The destination vector to copy to.
        Must already be allocated.
        Will be modified in-place.
    src:
        The source vector to copy from.
    """
    if dest.length != src.length:
        raise ValueError(
            f"Lengths of destination and source vectors do not match. ({dest.length} != {src.length})"
        )
    dest.TAtom = src.TAtom
    for k in range(dest.length):
        # this is now copying the actual FstatAtom object,
        # with its actual data in memory (no more pointers)
        dest.data[k] = src.data[k]
