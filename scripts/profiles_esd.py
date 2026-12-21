"""
profiles_esd.py - Profile detection exactly as SWFSC's esdglider (and so the IOOS Glider DAC data it
uploads) does it: findProfiles with esdglider's default options, applied to the flight computer's
m_depth on the merged flight + science time base (esdglider.slocum.core.binary_to_raw_timeseries).

findProfiles is copied from esdglider (https://github.com/swfsc/esdglider, esdglider/profiles.py,
Apache License 2.0, Copyright SWFSC), which copied it from PGPT
(https://github.com/OceanGNS/PGPT/blob/main/scripts/gliderfuncs.py) with defaults from the SOCIB glider
toolbox; the function is unchanged. Checked on chovy-20261203: identical profiles to its ERDDAP
real-time dataset (50 of 50 profiles, every sample in the same profile).
"""
import logging

import numpy as np

_log = logging.getLogger(__name__)

PROF_OPTIONS_LIST = {
    "length": 10,
    "period": 0,
    "inversion": 3,
    "interrupt": 180,
    "stall": 3,
    "shake": 20,
}


def findProfiles(stamp: np.ndarray, depth: np.ndarray, **kwargs):
    """
    -----
    Function copied from:
    https://github.com/OceanGNS/PGPT/blob/main/scripts/gliderfuncs.py#L196

    The only edits are:
        a) Pre-commit formatting and
        b) Updating the default kwargs optional argument values, and
        c) Returning the optionsList dictionary (options used for profile detection). 
    These have been updated to match SOCIB:
    https://github.com/socib/glider_toolbox/blob/master/m/processing_tools/processGliderData.m#L113
    -----

    Identify individual profiles and compute vertical direction from depth sequence.

    Args:
            stamp (np.ndarray): A 1D array of timestamps.
            depth (np.ndarray): A 1D array of depths.
            **kwargs (optional): Optional arguments including:
                    - length (int): Minimum length of a profile (default=10).
                    - period (float): Minimum duration of a profile (default=0).
                    - inversion (float): Maximum depth inversion between cast segments of a profile (default=3).
                    - interrupt (float): Maximum time separation between cast segments of a profile (default=180).
                    - stall (float): Maximum range of a stalled segment (default=3).
                    - shake (float): Maximum duration of a shake segment (default=20).

    Returns:
            profile_index (np.ndarray): A 1D array of profile indices.
            profile_direction (np.ndarray): A 1D array of vertical directions.
            optionsList (dict): A dictionary of the options used for profile detection.
    """
    if not (isinstance(stamp, np.ndarray) and isinstance(depth, np.ndarray)):
        stamp = stamp.to_numpy()
        depth = depth.to_numpy()

    # Flatten input arrays
    depth, stamp = depth.flatten(), stamp.flatten()

    # Check if the stamp is a datetime object and convert to elapsed seconds if necessary
    if np.issubdtype(stamp.dtype, np.datetime64):
        stamp = (stamp - stamp[0]).astype("timedelta64[s]").astype(float)

    # Set default parameter values (did not set type np.timedelta64(0, 'ns') )

    # Filter for relevant kwargs, in case any others got passed in
    # Added because optionsList is now returned
    optionsList = PROF_OPTIONS_LIST.copy()
    kwargs = {key: value for key, value in kwargs.items() if key in optionsList}
    optionsList.update(kwargs)
    _log.info(
        "Running findProfiles with the following kwargs: %s",
        ", ".join([f"{k}: {v}" for k, v in optionsList.items()]),
    )

    validIndex = np.argwhere(
        np.logical_not(np.isnan(depth)) & np.logical_not(np.isnan(stamp)),
    ).flatten()
    validIndex = validIndex.astype(int)

    sdy = np.sign(np.diff(depth[validIndex], n=1, axis=0))
    depthPeak = np.ones(np.size(validIndex), dtype=bool)
    depthPeak[1 : len(depthPeak) - 1,] = np.diff(sdy, n=1, axis=0) != 0
    depthPeakIndex = validIndex[depthPeak]
    sgmtFrst = stamp[depthPeakIndex[0 : len(depthPeakIndex) - 1,]]
    sgmtLast = stamp[depthPeakIndex[1:,]]
    sgmtStrt = depth[depthPeakIndex[0 : len(depthPeakIndex) - 1,]]
    sgmtFnsh = depth[depthPeakIndex[1:,]]
    sgmtSinc = sgmtLast - sgmtFrst
    sgmtVinc = sgmtFnsh - sgmtStrt
    sgmtVdir = np.sign(sgmtVinc)

    castSgmtValid = np.logical_not(
        np.logical_or(
            np.abs(sgmtVinc) <= optionsList["stall"],
            sgmtSinc <= optionsList["shake"],
        ),
    )
    castSgmtIndex = np.argwhere(castSgmtValid).flatten()
    castSgmtLapse = (
        sgmtFrst[castSgmtIndex[1:]]
        - sgmtLast[castSgmtIndex[0 : len(castSgmtIndex) - 1]]
    )
    castSgmtSpace = -np.abs(
        sgmtVdir[castSgmtIndex[0 : len(castSgmtIndex) - 1]]
        * (
            sgmtStrt[castSgmtIndex[1:]]
            - sgmtFnsh[castSgmtIndex[0 : len(castSgmtIndex) - 1]]
        ),
    )
    castSgmtDirch = np.diff(sgmtVdir[castSgmtIndex], n=1, axis=0)
    castSgmtBound = np.logical_not(
        (castSgmtDirch[:,] == 0)
        & (castSgmtLapse[:,] <= optionsList["interrupt"])
        & (castSgmtSpace <= optionsList["inversion"]),
    )
    castSgmtHeadValid = np.ones(np.size(castSgmtIndex), dtype=bool)
    castSgmtTailValid = np.ones(np.size(castSgmtIndex), dtype=bool)
    castSgmtHeadValid[1:,] = castSgmtBound
    castSgmtTailValid[0 : len(castSgmtTailValid) - 1,] = castSgmtBound

    castHeadIndex = depthPeakIndex[castSgmtIndex[castSgmtHeadValid]]
    castTailIndex = depthPeakIndex[castSgmtIndex[castSgmtTailValid] + 1]
    castLength = np.abs(depth[castTailIndex] - depth[castHeadIndex])
    castPeriod = stamp[castTailIndex] - stamp[castHeadIndex]
    castValid = np.logical_not(
        np.logical_or(
            castLength <= optionsList["length"],
            castPeriod <= optionsList["period"],
        ),
    )
    castHead = np.zeros(np.size(depth))
    castTail = np.zeros(np.size(depth))
    castHead[castHeadIndex[castValid] + 1] = 0.5
    castTail[castTailIndex[castValid]] = 0.5

    profileIndex = 0.5 + np.cumsum(castHead + castTail)
    profileDirection = np.empty(len(depth))
    profileDirection[:] = np.nan

    for i in range(len(validIndex) - 1):
        iStart = validIndex[i]
        iEnd = validIndex[i + 1]
        profileDirection[iStart:iEnd] = sdy[i]

    return profileIndex, profileDirection, optionsList


def esd_profile_index(t_sci, depth_sci, t_flight=None, m_depth=None):
    """Profile index for each science sample: findProfiles on m_depth on the merged flight + science
    time base when the flight files have m_depth (as esdglider), else on the CTD depth. Samples
    between profiles get a half-integer index (esdglider leaves them out of the profiles)."""
    if t_flight is not None and m_depth is not None and m_depth.size > 10:
        t = np.r_[t_flight, t_sci]
        d = np.r_[m_depth, np.full(t_sci.size, np.nan)]
        o = np.argsort(t, kind="stable")
        idx, _, _ = findProfiles(t[o], d[o])
        back = np.empty(t.size); back[o] = idx
        return back[t_flight.size:]
    idx, _, _ = findProfiles(t_sci, depth_sci)
    return idx
