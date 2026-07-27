# Optional dependencies

## Base

The base `arva-eo` installation contains the public CPU evaluation path and its
numerical dependencies. It does not install dataset readers, coordinate
projection, visualization libraries, or model frameworks. `import arva` does
not import any of them.

## Coordinate projection

Install the `geo` extra when an adapter must transform coordinates:

```bash
python -m pip install ".[geo]"
```

`arva.integrations.geospatial.project_coordinates` imports `pyproj` only when
called. After publication, the equivalent registry install is
`python -m pip install "arva-eo[geo]"`. Without the extra, the integration raises
`MissingOptionalDependencyError` with that registry installation instruction.

## Visualization

The `viz` extra installs Matplotlib. Visualization is not required to generate,
run, or validate an evaluation.

## Paper research environment

The `research` extra collects the optional dataset and model dependencies used
by the source repository. It is intentionally absent from the public import
path. Some paper integrations also require separately licensed weights or an
upstream package installed without its conflicting transitive pins; see
[Paper experiment relationship](research-workflow.md).
