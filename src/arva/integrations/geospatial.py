"""Coordinate projection through the optional ``geo`` dependency group."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from arva.errors import ContractError, MissingOptionalDependencyError


def project_coordinates(
    coordinates: NDArray[Any],
    *,
    source_crs: str,
    target_crs: str,
) -> NDArray[np.float64]:
    """Project ``(x, y)`` coordinate pairs between declared coordinate systems."""

    values = np.asarray(coordinates, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ContractError(f"coordinates must have shape (n, 2), got {values.shape}")
    if not np.isfinite(values).all():
        raise ContractError("coordinates must be finite")
    try:
        from pyproj import Transformer
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "coordinate projection requires the optional geo dependencies; install arva-eo[geo]"
        ) from exc
    transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)
    x, y = transformer.transform(values[:, 0], values[:, 1])
    projected = np.column_stack((x, y)).astype(np.float64)
    if not np.isfinite(projected).all():
        raise ContractError("coordinate projection produced non-finite values")
    return projected
