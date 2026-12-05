"""Undercut / overcut calculator driven by the fitted degradation model."""

from __future__ import annotations

import numpy as np

from f1strategy.tire_model import DegradationModel


def undercut_gain(
    model: DegradationModel,
    rival_compound: str,
    rival_age: int,
    new_compound: str,
    delay: int = 2,
) -> float:
    """Seconds an early stopper gains on a rival who stays out ``delay`` laps longer.

    The chaser pits first and runs ``delay`` laps on fresh ``new_compound`` while the rival is
    still on its old tire (``rival_compound`` at ``rival_age``). On the next lap the rival runs
    its own out-lap on fresh tires while the chaser is on tire age ``delay + 1``. Both cars pay
    the same pit loss, so it cancels. A positive result means the undercut works whenever the
    gap to the rival at the time of the stop is smaller than the returned value.
    """
    laps = np.arange(1, delay + 1)
    rival_old = model.delta(rival_compound, rival_age + laps)
    chaser_new = model.delta(new_compound, laps)
    rival_out = model.delta(new_compound, 1)
    chaser_next = model.delta(new_compound, delay + 1)
    return float(np.sum(rival_old - chaser_new) + (rival_out - chaser_next))


def overcut_gain(
    model: DegradationModel,
    own_compound: str,
    own_age: int,
    new_compound: str,
    delay: int = 2,
) -> float:
    """Seconds a car that stays out ``delay`` laps longer gains on a rival who pitted first.

    Mirror image of :func:`undercut_gain`: whatever the early stopper gains, the car that stayed
    out loses, so a positive overcut gain means fresh tires were *not* worth the early stop.
    """
    return -undercut_gain(model, own_compound, own_age, new_compound, delay)
