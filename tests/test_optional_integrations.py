from __future__ import annotations

import builtins

import numpy as np
import pytest

from arva.errors import MissingOptionalDependencyError
from arva.integrations.geospatial import project_coordinates


def test_missing_geo_extra_has_install_guidance(monkeypatch) -> None:
    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "pyproj":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(MissingOptionalDependencyError, match=r"arva-eo\[geo\]"):
        project_coordinates(
            np.asarray([[-86.9, 40.4]]),
            source_crs="EPSG:4326",
            target_crs="EPSG:3857",
        )
