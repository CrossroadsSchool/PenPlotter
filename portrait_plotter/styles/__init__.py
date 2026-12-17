from .base import REGISTRY, Context, Param, Style, register  # noqa: F401
from . import edge_sketch, hatching, contours, tsp_art       # noqa: F401  (registers)


def get(name: str) -> Style:
    if name not in REGISTRY:
        raise KeyError(f"unknown style {name!r}; have {sorted(REGISTRY)}")
    return REGISTRY[name]


def specs() -> list[dict]:
    return [s.spec() for s in REGISTRY.values()]
