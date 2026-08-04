# MultiView-AmbiHand
The repository of our method to solve the problem of Adaptive-Camera and Time-Asyc Multview hand pose reconstruction

Stable source extraction of the reusable `common` and dataset-owned `data` code from MultiviewAmbiHand.

In `data`, we reorganized the labels of the official dataset to unify the coordinate system and data interface conventions, and integrated some custom annotations (such as multi-pose, joint-visibility, etc., depending on the dataset). The links to the reorganized H5 files are as follows: (Packed H5 Files & Split text)[https://drive.google.com/file/d/13QbWaHqBC0v2muMevhoXsBwu-HNYX5zL/view?usp=sharing]

## Contents

- `common/`: shared kinematics, neural modules, training utilities, IO, geometry, metrics, and visualization code.
- `data/`: dataset readers, indexes, frame wrappers, direct evaluation, and GroundTruth builders.
- `docs/wiki/data_schemas/GroundTruth/`: GroundTruth HDF5 contracts for the supported datasets.
- `ProjectPathManager.py`: the current project-local path registry required by existing imports.




