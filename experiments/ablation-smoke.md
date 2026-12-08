# Historical terrain ablation smoke test

The standalone historical ablation driver was rerun with Open3D 0.19.0 on its Dense_hill PLY input. This run used one shared start–goal pair, random seed 2, and a 3 s search limit per ROI scale. The historical driver defaults to 30 pairs and a 600 s per-scale search limit. The terrain input was passed via an environment variable. The original experiment sources were preserved.

| Configuration | Endpoint check | Search + smoothing (s) | Search (s) | Smoothing (s) |
| --- | --- | ---: | ---: | ---: |
| Full | Pass | 0.323 | 0.286 | 0.036 |
| NoSmooth | Pass | 0.285 | 0.285 | 0.000 |
| NoLOSJump | Pass | 0.121 | 0.055 | 0.066 |
| NoTurn | Pass | 0.362 | 0.327 | 0.034 |
| NoPitch | Pass | 0.342 | 0.305 | 0.036 |
| NoCone | Pass | 0.328 | 0.292 | 0.036 |
| ROIOnlyScale1.0 | Pass | 0.321 | 0.284 | 0.037 |

The historical A* comparator also passed its endpoint check (0.060 s, 1,891 expanded nodes). The script reached its final DONE marker.

The endpoint check is a proximity criterion. Separate synthetic tests found that the historical planner can report arrival with a wall on the final segment or an occupied target voxel. These timings and endpoint flags apply only to this single-pair smoke test. Collision-free trajectory validation and reproduction of the paper's 30-pair results are pending.
