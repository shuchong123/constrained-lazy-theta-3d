# Reproduction notes

The standalone historical test imports the coarse Lazy Theta Star planner and loads voxel occupancy and an optional point cloud from machine-specific paths. A portable entry point should take map, start, goal, voxel scale, and constraint parameters explicitly.

| Component | Candidate release scope |
| --- | --- |
| Planner | Match the implementation and configuration to the paper before selecting the source snapshot. |
| Sample | Use a small synthetic occupancy grid with a blocked direct segment and a feasible alternative. Record voxel scale and endpoints. |
| Validation | Report path-found status, path length, runtime, and observed turn, flight-path angle, and clearance values. Include a case where no route is returned under the selected constraints. |
| Dependencies | Record tested Python and package versions. The historical standalone test imports NumPy, SciPy, and Open3D. |
| Provenance | The historical BINVOX reader carries a GPL-3.0-or-later notice. Check the selected dependency and source terms before adding license badges or distributing source. |

The demo is pending. The paper is the reference for reported experimental results.
