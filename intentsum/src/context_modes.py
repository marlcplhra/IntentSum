"""The main method and the paper's input ablations."""
from importlib import import_module

MODULES = {
    "intentsum": "context",
    "layout": "ablation_layout",
    "modules": "ablation_modules",
    "coordinates": "ablation_coordinates",
}
CONTEXT_MODES = tuple(MODULES)


def context_module(mode):
    try:
        name = MODULES[mode]
    except KeyError as exc:
        raise ValueError(
            f"Unknown context mode: {mode}; choose from {CONTEXT_MODES}"
        ) from exc
    return import_module(name)
