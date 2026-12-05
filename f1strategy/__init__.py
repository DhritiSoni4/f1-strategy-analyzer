"""F1 race-strategy modeling: tire degradation, pit optimization, simulation, backtesting."""

from f1strategy.tire_model import DegradationModel
from f1strategy.optimizer import best_one_stop, evaluate_one_stop

__all__ = ["DegradationModel", "best_one_stop", "evaluate_one_stop"]
