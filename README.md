# Executable 3D Path Planning with Constrained Lazy Theta Star

Research companion for the EEI 2026 paper by Y. Fang, H. Wang, H. Ma, Y. Jin, and Z. Zhou.

[Paper DOI](https://doi.org/10.1109/EEI70303.2026.11640480)

## Overview

The study addresses three-dimensional route planning for fixed-wing aircraft over complex terrain. It extends any-angle search with turn and flight-path angle limits, directional guidance, and terrain clearance checks. The resulting paths are evaluated against the geometric and motion constraints defined in the paper.

## Reproduction scope

Run `python run_demo.py` with Python 3.8 or newer. The standalone six-connected A* baseline uses a synthetic voxel map and checks a valid detour, a closed wall, and an occupied goal. See [reproduction notes](REPRODUCIBILITY.md) for the separate paper reproduction scope. The paper implementation has yet to be matched to the reported experiments.

## Citation

Y. Fang, H. Wang, H. Ma, Y. Jin, and Z. Zhou, “Executable 3D Path Planning with Constrained Lazy Theta Star,” *2026 8th International Conference on Electronic Engineering and Informatics (EEI)*, pp. 657–667, doi: 10.1109/EEI70303.2026.11640480.
