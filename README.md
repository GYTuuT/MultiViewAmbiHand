# MultiView-AmbiHand
The repository of our method to solve the problem of Adaptive-Camera and Time-Asyc Multview hand pose reconstruction

Stable source extraction of the reusable `common` and dataset-owned `data` code from MultiviewAmbiHand.

## Contents

- `common/`: shared kinematics, neural modules, training utilities, IO, geometry, metrics, and visualization code.
- `data/`: dataset readers, indexes, frame wrappers, direct evaluation, and GroundTruth builders.
- `docs/wiki/data_schemas/GroundTruth/`: GroundTruth HDF5 contracts for the supported datasets.
- `ProjectPathManager.py`: the current project-local path registry required by existing imports.

## Runtime expectations

Run repository entry scripts from this repository root. Dataset files, MANO models, checkpoints, generated caches, and other runtime assets are intentionally not included. Configure their locations through `ProjectPathManager.py` for the current environment.

This extraction currently provides source-tree imports and is not yet configured as a distributable Python package. No license has been selected yet; complete the dependency and asset license review before publishing the repository.

