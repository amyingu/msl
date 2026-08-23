"""Active training implementation namespace."""
import importlib

compatibility_source = None


def __getattr__(name):
    trainer = importlib.import_module("MSL.training.trainer")
    if hasattr(trainer, name):
        return getattr(trainer, name)
    raise AttributeError(name)
