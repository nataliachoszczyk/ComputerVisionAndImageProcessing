# Work log: project 4

## Jobs

| Date | Job | Link | Comment | Status |
|---|---|---|---|---|
| 2026-12-11 | smoke-v1 | [sigk-p4-smoke-v1](https://www.kaggle.com/code/mikoajrowicki/sigk-p4-smoke-v1) | Smoke test on 8 meshes, 40 steps: `smoke-v1a` (A), `smoke-v1b` (B), `smoke-v1o` (`opt`, B). Result: all steps work on the GPU (torch 2.11.0+cu130), 1 min for the job. | complete |
| 2026-12-11 | gnn-v1ab | [sigk-p4-gnn-v1ab](https://www.kaggle.com/code/mikoajrowicki/sigk-p4-gnn-v1ab) | 20000 steps: `gnn-v1a` (base, variant A), `gnn-v1b` (base, variant B). Deadline 1.5 h. Result: 20 min for each run. The train loss decreases, but the tune score stays above 1 at all checkpoints (A: 1.13 to 1.31, B: 1.14 to 1.18). Thus the best checkpoint is the start, and the output is equal to QEM. | complete |
| 2026-12-12 | diag-v1 | [sigk-p4-diag-v1](https://www.kaggle.com/code/mikoajrowicki/sigk-p4-diag-v1) | 3000 steps, evaluation each 250 steps: `diag-v1a` (A), `diag-v1b` (B). Shows the Chamfer ratio and the angle ratio of the tune meshes and of 5 train meshes. Result after 3000 steps (ratio to QEM, train / tune): A Chamfer 0.81 / 1.03, angle 1.25 / 1.30; B Chamfer 0.88 / 1.17, angle 1.28 / 1.07. 6 min. | complete |
| 2026-12-12 | cal-v2 | [sigk-p4-cal-v2](https://www.kaggle.com/code/mikoajrowicki/sigk-p4-cal-v2) | `opt` (B, 1000 steps) on the 10 tune meshes only, angle loss: `w_normal` 0.01, 0.05, 0.2 and `w_smooth` 0.1, 1. Result: best `w_normal=0.01`, `w_smooth=0.1` (score 0.573). 2 min for each pair. | complete |
| 2026-12-12 | enc-v2ab | [sigk-p4-enc-v2ab](https://www.kaggle.com/code/mikoajrowicki/sigk-p4-enc-v2ab) | Round 2 base, 2 codes: `enc-v2a` (A), `enc-v2b` (B). `w_normal=0.01`, `w_smooth=0.1`, deadline 1 h. Result: the tune score stays above 1 at all checkpoints for A and B. The selected checkpoint is the start (QEM). 25 min. | complete |
| 2026-12-12 | enc-v2cd | [sigk-p4-enc-v2cd](https://www.kaggle.com/code/bigdatamazur/sigk-p4-enc-v2cd) | `enc-v2b` with one change: `enc-v2c` (no codes, decoder only), `enc-v2d` (1 code). Result: the same as `enc-v2b`. The start is the best checkpoint. 25 min. | complete |
| 2026-12-12 | enc-v2ef | [sigk-p4-enc-v2ef](https://www.kaggle.com/code/bolesawpaliwoda/sigk-p4-enc-v2ef) | `enc-v2b` with one change: `enc-v2e` (4 codes), `enc-v2f` (loss 1 - cos, `w_normal=0.1`). Result: the same as `enc-v2b`. The start is the best checkpoint. 26 min. | complete |
| 2026-12-12 | enc-v2g-opt | [sigk-p4-enc-v2g-opt](https://www.kaggle.com/code/bigdatamazur/sigk-p4-enc-v2g-opt) | `enc-v2g` (`enc-v2b` with seed 1). `opt-v2a`, `opt-v2b`: direct optimization with the angle loss (upper bound). Result: `enc-v2g` as `enc-v2b`. `opt-v2b` tune: Chamfer 0.33, angle 0.80 of QEM; test: Chamfer 0.58, angle 1.69. 25 min. | complete |
| 2026-12-12 | enc-v3ab | [sigk-p4-enc-v3ab](https://www.kaggle.com/code/bigdatamazur/sigk-p4-enc-v3ab) | Round 3 base: 2 codes, no position, random rotations, `angle90` loss (`w_normal=0.05`, `w_smooth=0.1`). `enc-v3a` (A), `enc-v3b` (B). Result (best tune score / step): `enc-v3a` 1.083 / 1000, `enc-v3b` 0.950 / 10000. 26 min. | complete |
| 2026-12-12 | enc-v3cd | [sigk-p4-enc-v3cd](https://www.kaggle.com/code/bigdatamazur/sigk-p4-enc-v3cd) | `enc-v3b` with one change: `enc-v3c` (no codes), `enc-v3d` (with position). Result: `enc-v3c` 0.987 / 4000, `enc-v3d` 0.949 / 7000. 26 min. | complete |
| 2026-12-12 | enc-v3ef | [sigk-p4-enc-v3ef](https://www.kaggle.com/code/bolesawpaliwoda/sigk-p4-enc-v3ef) | `enc-v3b` with one change: `enc-v3e` (no rotations), `enc-v3f` (8 codes). Result: `enc-v3e` 0.999 / 1000, `enc-v3f` 0.857 / 16000. 26 min. | complete |
| 2026-12-12 | enc-v3gh | [sigk-p4-enc-v3gh](https://www.kaggle.com/code/bolesawpaliwoda/sigk-p4-enc-v3gh) | `enc-v3b` with one change: `enc-v3g` (`w_normal=0.2`), `enc-v3h` (full `angle` loss). Result: `enc-v3g` 0.945 / 12000, `enc-v3h` 1.003 / 17000. 27 min. | complete |
| 2026-12-12 | enc-v4ab | [sigk-p4-enc-v4ab](https://www.kaggle.com/code/bigdatamazur/sigk-p4-enc-v4ab) | Round 4 base: `enc-v3f` (8 codes) with 40000 steps, deadline 1.5 h. `enc-v4a` (A), `enc-v4b` (B). | done: `enc-v4a` 1.075, `enc-v4b` **0.834** (final model) |
| 2026-12-12 | enc-v4cd | [sigk-p4-enc-v4cd](https://www.kaggle.com/code/bolesawpaliwoda/sigk-p4-enc-v4cd) | `enc-v4b` with one change: `enc-v4c` (16 codes), `enc-v4d` (128 hidden units). Result (best tune score): `enc-v4c` 0.853 (stored ratio 5.69), `enc-v4d` 0.859. 50 min. | complete |
| 2026-12-12 | enc-v4ef | [sigk-p4-enc-v4ef](https://www.kaggle.com/code/bigdatamazur/sigk-p4-enc-v4ef) | `enc-v4b` with one change: `enc-v4e` (32 original points for each vertex), `enc-v4f` (seed 1). Result (best tune score): `enc-v4e` 0.849, `enc-v4f` 0.859. 49 min. | complete |
| 2026-12-12 | enc-v5ab | [sigk-p4-enc-v5ab](https://www.kaggle.com/code/mikoajrowicki/sigk-p4-enc-v5ab) | `enc-v3f` (8 codes, 20000 steps) with one change: `enc-v5a` (`w_normal=0.5`), `enc-v5b` (`angle90both`). Deadline 0.7 h. Result (best tune score): `enc-v5a` 0.893, `enc-v5b` 0.856. 27 min. | complete |
| 2026-12-12 | final-v1 | [sigk-p4-final-v1](https://www.kaggle.com/code/bolesawpaliwoda/sigk-p4-final-v1) | Final configuration (B, 8 codes, no position, rotations, `angle90both`, 32 original points, 30000 steps): `final-v1a` (seed 0), `final-v1b` (seed 1). | done: 0.873, 0.868 |
| 2026-12-12 | enc-v6ab | [sigk-p4-enc-v6ab](https://www.kaggle.com/code/bolesawpaliwoda/sigk-p4-enc-v6ab) | `final-v1a` with one change: `enc-v6a` (`w_flat=0.01`), `enc-v6b` (`w_flat=0.05`). | done: 0.883, 0.997 |
| 2026-12-12 | orig-v2ab | [sigk-p4-orig-v2ab](https://www.kaggle.com/code/mikoajrowicki/sigk-p4-orig-v2ab) | Network on the original mesh, more stable ES (all 30 train meshes in each generation, lr 0.01, 300 generations, deadline 2 h for each run): `orig-v2a` (base), `orig-v2b` (Chamfer on vertices in the fitness). | done |
| 2026-12-16 | sel-v1ab | [sigk-p4-sel-v1ab](https://www.kaggle.com/code/mikoajrowicki/sigk-p4-sel-v1ab) | Network on the original mesh without QEM (vertex clustering, `simplify.py`, method `select`), CPU, ES with 600 generations, all train meshes in each generation, log fitness, deadline 4.5 h for each run: `sel-v1a` (correction of the rule `lap-area`), `sel-v1b` (network alone, random start). | running |
| 2026-12-12 | orig-v1ab | [sigk-p4-orig-v1ab](https://www.kaggle.com/code/mikoajrowicki/sigk-p4-orig-v1ab) | Network on the original mesh (`simplify.py`), CPU, ES with 500 generations, deadline 2 h for each run: `orig-v1a` (base: all features), `orig-v1b` (invariant features). | done |
| 2026-12-11 | gnn-v1cd | [sigk-p4-gnn-v1cd](https://www.kaggle.com/code/bigdatamazur/sigk-p4-gnn-v1cd) | `gnn-v1b` with one change: `gnn-v1c` (no normal loss), `gnn-v1d` (no smoothness loss). Not started: round 1 stopped after `diag-v1`. | cancelled |
| 2026-12-11 | gnn-v1ef | [sigk-p4-gnn-v1ef](https://www.kaggle.com/code/bolesawpaliwoda/sigk-p4-gnn-v1ef) | `gnn-v1b` with one change: `gnn-v1e` (1 layer), `gnn-v1f` (no vertex position in the features). Not started: round 1 stopped after `diag-v1`. | cancelled |
| 2026-12-11 | gnn-v1g-opt | [sigk-p4-gnn-v1g-opt](https://www.kaggle.com/code/bolesawpaliwoda/sigk-p4-gnn-v1g-opt) | `gnn-v1g` (`gnn-v1b` with seed 1). `opt-v1a`, `opt-v1b`: direct optimization of each mesh, 2000 steps (upper bound). Not started: round 1 stopped after `diag-v1`. | cancelled |

## Plan

The task: a neural network compresses 3D meshes from ModelNet10_small. The test set has 10 meshes: the last model of each class. The script `decimate_mesh` of the task (QEM) is the baseline.

Decisions:

- The network moves the vertices of a QEM mesh. It does not select the vertices or the faces.
- Variant A: QEM to 10% of the faces, then the network moves the vertices. The compression ratio stays the same as QEM 10%. The goal is a smaller error.
- Variant B: QEM to 2.5% of the faces, then a midpoint subdivision (each triangle into 4), then the network moves the vertices. The output has the face count of QEM 10%. The stored file is the 2.5% base mesh, and the network is a shared decoder. This method comes from Neural Progressive Meshes (lecture W08, slides 34-41).
- The network is local. It gets the features of one vertex and its neighbourhood, and it gives the displacement of this vertex. Thus each vertex is one training sample, and 40 training meshes are sufficient.
- Each variant has its own trained model. The code is the same.
- All meshes for the compression ratio are binary PLY files. Thus the ratio depends only on the vertex count and the face count.
- The report gives the compression ratio of the output file and of the stored base mesh.
- The Chamfer distance is the form of lecture W07 (slide 26): the sum of the squared distances to the nearest point, in the two directions. All meshes use the same number of surface samples and the same seed.
- The angular RMSE uses `compute_normal_error` of the task without changes.
- All metrics compare with the original mesh after the same normalization as in `decimate_mesh`.

Steps:

1. Data (`data.py`): download, split, clean, normalize, QEM 10% and 2.5%, binary PLY files.
2. Metrics (`metrics.py`) and the baselines: QEM 10%, QEM 2.5%, QEM 2.5% with subdivision and no network.
3. Model and training (`model.py`, `training.py`): local features, MLP, a loss from the Chamfer distance, the normal error and a smoothness term.
4. Experiments: variant A and variant B, then variants with one change each.
5. Evaluation: the table of the task for the 10 test meshes, renders and error maps.
6. Report (`SUMMARY.md`), README, pull request.

## Open idea: the network gets the original mesh

Status: in progress. The method is "learned simplification" (see the log of 2026-12-12, `simplify.py`).

The goal: test the approach (a) of the first discussion. The input of the network is the original mesh, not the QEM mesh. The network itself makes the compressed mesh. The current method (`enc-v4b`) is different: `decimate_mesh` makes the base mesh, and the network only refines it. Its encoder sees only 16 original points near each vertex.

The task requires a comparison with `decimate_mesh`. Thus the table must have three rows for each test mesh, if possible:

1. `<name>_qem10`: `decimate_mesh` (in `results/baselines/baselines.csv`).
2. `<name>_net`: the current method (`enc-v4b`, mode A+).
3. `<name>_orig`: the new network on the original mesh.

Possible methods (choose one, test the simplest first):

- Learned simplification: a network on the original mesh gives an importance value for each vertex or edge. A simplification step uses these values (for example, a weighted collapse order) to reach the face count of QEM 10%. The output is a normal mesh, so all metrics stay the same. Risk: `fast-simplification` has no weights, so the collapse step needs own code.
- Neural field for each mesh: fit a small MLP to the distance field of one original mesh, store the quantized weights, extract the surface with marching cubes. No generalization is necessary, so 40 train meshes are not a limit. Risks: ModelNet meshes are often not watertight (use an unsigned distance or the winding number). The extracted surface has many faces, so it needs QEM after the extraction. The compression ratio uses the size of the stored weights.
- Autoencoder with a template: an encoder on points of the original gives a latent code, and a decoder deforms a fixed template mesh (AtlasNet). Risk: 30 train meshes are too few. Rounds 1 and 2 showed that a decoder without information from the original memorizes the train meshes.

Rules to keep (the same as for the current method):

- Use the same data, normalization, metrics and seeds: `data.py`, `metrics.py` (`evaluate`, `chamfer`, `compute_normal_error`).
- Select all settings on the 10 tune meshes (`tune_names` in `training.py`). Do not use the test meshes for a decision.
- Give the compression ratio of the file that the decoder needs (stored file), next to the ratio of the output file.
- Compare at the same compression ratio with the QEM curve (`results/qem-curve/qem-curve.csv`).
- Run the training on Kaggle (new jobs in `jobs/`, new codenames, for example `orig-v1ab`). Record each job in the table "Jobs".

## Log

### 2026-12-11

- Make the branch `pro4` and the folder `04-compression`.
- Read the task and the lectures W07, W08 and W09. Write the plan.
- Add `.kaggle/` to `.gitignore`. The Kaggle tokens of the three accounts are in `04-compression/.kaggle/`.
- Add `trimesh`, `fast-simplification`, `rtree` and `huggingface_hub` to `requirements.txt`. Install them with uv.
- Check the QEM of trimesh on a test sphere and the access to the three Kaggle accounts.
- Look at the data. The data set has 50 OFF files, 5 for each of the 10 classes. Many meshes are small: 25 meshes have fewer than 1000 faces after the cleaning.
- The QEM of the task does not reach the target on most meshes. Examples (test meshes, faces after QEM 10% / target): `bathtub_0154` 625/86, `table_0490` 557/98, `desk_0255` 164/26. The meshes have many separate parts and open boundaries, and their parts are almost minimal. A higher `aggression` does not help. Decision: keep variant A and variant B. The report gives the real face counts.
- Add `data.py`:
  - `decimate_mesh` is the script of the task without changes.
  - The original mesh gets the same cleaning and normalization, without QEM.
  - All meshes are binary PLY files with only vertices and faces. The file size is 12 bytes for each vertex, 13 bytes for each face and a header.
  - On 5 train meshes, 2.5% gives fewer than 4 faces. These meshes get the smallest valid target (4 faces). `desk_0228` then has only 3 faces.
  - `meshes.csv` lists the split and the face counts. The data preparation takes 17 s on the local CPU.
- Add `subdivide` to `data.py` (midpoint subdivision of trimesh).
- Add `metrics.py`:
  - `compression_ratio`: the size of `original.ply` divided by the size of the compressed file.
  - `chamfer`: the form of lecture W07. 10000 surface samples on each mesh, with fixed seeds. The value is a sum, so it is approximately 20000 times the mean squared distance.
  - `compute_normal_error`: the code of the task without changes. Its sampling uses the shared generator of trimesh, so `evaluate` gives this generator a fixed seed. Two runs give equal values.
  - `evaluate` gives two compression ratios: of the output file (`ratio`) and of the stored file (`ratio_stored`).
- Run the baselines without a network on all 50 meshes (2.5 min on the local CPU): `results/baselines/baselines.csv`. Means on the 10 test meshes:

  | Method | ratio | ratio_stored | Chamfer | RMSE angle (deg) |
  |---|---|---|---|---|
  | `qem10` | 5.48 | 5.48 | 292.6 | 57.2 |
  | `qem025` | 6.09 | 6.09 | 390.3 | 60.7 |
  | `qem025-sub` | 1.63 | 6.09 | 391.0 | 60.8 |

- The errors of QEM are large on some meshes. This is not an error of the metrics:
  - `table_0490`: QEM removes the legs. The height of the mesh changes from 1.4 to 0.38, and the Chamfer distance is 2293.
  - `desk_0255`: 31% of the sampled normals point in the opposite direction after QEM. The RMSE angle is 103 degrees.
  - `bathtub_0154`: QEM keeps the shape (Chamfer 3.05, RMSE angle 4.75 degrees).
- The subdivision without a network does not change the shape. Thus `qem025-sub` has the same errors as `qem025`. Only the network can use the new vertices.
- Add `model.py`:
  - The features of a vertex come only from the compressed mesh. The network never sees the original.
  - Features: position (optional), vertex normal, vector to the mean of the neighbours, mean edge length, spread of the adjacent face normals, log degree, flag of a new vertex (variant B).
  - `MeshNet`: an encoder, 3 message passing layers (mean of the neighbours, residual MLP), and a head that gives the displacement. A tanh limits the displacement to 0.1. The head starts at zero, so the first output is the QEM mesh.
- Add `training.py`:
  - Loss: the Chamfer distance (mean form) between points on the output surface and on the original surface, plus `w_normal` times the normal error (1 - cos), plus `w_smooth` times the difference of the displacements of neighbour vertices.
  - The 4th train model of each class is the tune part (10 meshes). It selects the checkpoint. 30 meshes train the network.
  - Selection score: the mean of Chamfer and RMSE angle, each divided by the value without a network.
  - Mode `opt`: no network. Each tune and test mesh gets its own displacement, optimized against its original. This is an upper bound.
- Local smoke test on 8 meshes (60 steps, variants A and B, and mode `opt`): all steps work, also the final scores and files.
- In the smoke test, `opt` on `chair_0984` (variant B) decreases the Chamfer distance (6.12 to 5.68), but it increases the RMSE angle (27.8 to 37.8 degrees). The weights of the loss need a calibration on the tune meshes.
- Calibrate the weights with `opt` (variant B, 300 steps) on 5 tune meshes (14 min on the local CPU). Without a network: Chamfer 115.9, RMSE angle 72.4 degrees. Selection score (lower is better):

  | `w_normal` | `w_smooth` 1 | `w_smooth` 30 | `w_smooth` 300 |
  |---|---|---|---|
  | 0.01 | 0.616 | 0.753 | 0.875 |
  | 0.1 | **0.550** (Chamfer 20.0, RMSE 50.4) | 0.759 | 0.905 |
  | 1.0 | 0.749 | 0.807 | 0.903 |

  The defaults are now `w_normal=0.1` and `w_smooth=1`.
- Add the jobs `smoke-v1`, `gnn-v1ab`, `gnn-v1cd`, `gnn-v1ef` and `gnn-v1g-opt`. Each job uses the two GPUs of a T4 x2 session. The main process prepares the data once, before the start of the two processes. The jobs use three Kaggle accounts.
- Add `04-compression/context/` (lecture slides) to `.gitignore`.

### 2026-12-12

- Run `smoke-v1` on Kaggle (account `mikoajrowicki`): complete in 1 min, no errors. Pip shows conflicts of `datasets`, `litellm` and `gradio` with `huggingface_hub` 2.7.0. The jobs do not use these packages.
- The smoke test gives approximately 0.1 s for each step. Thus a job with 20000 steps takes approximately 1 h. Set a deadline of 1.5 h in the training jobs, because the account `mikoajrowicki` has only 2 h of GPU time now.
- Move the job `gnn-v1cd` to the account `bigdatamazur`.
- Start `gnn-v1ab`.
- `gnn-v1ab` is complete in 20 min, without errors. The network does not improve the tune meshes: the tune score is above 1 at all checkpoints. The selected checkpoint is the start (the QEM mesh).
- Stop the start of the other jobs of round 1, because they use the same base.
- Add to the history the Chamfer ratio and the angle ratio of the tune meshes and of 5 train meshes. They show if the problem is the generalization or the metric.
- The local diagnostic run stopped, because the local machine had too little free memory. Add the job `diag-v1` on Kaggle instead.
- Result of `diag-v1` (ratios to QEM, below 1 is better):

  | Variant | Chamfer train | Chamfer tune | Angle train | Angle tune |
  |---|---|---|---|---|
  | A | 0.81 | 1.03 | 1.25 | 1.30 |
  | B | 0.88 | 1.17 | 1.28 | 1.07 |

  - The network decreases the Chamfer distance on the train meshes, but not on the tune meshes. The network does not generalize.
  - The RMSE angle increases also on the train meshes. Thus the loss does not follow the angle metric.
  - The direct optimization (`opt`, calibration) decreases both metrics. Thus the problem is the information: the QEM mesh alone does not show where the lost details were.
- Decision: change to an encoder and a decoder, as in Neural Progressive Meshes with features (lecture W08, slide 41).
  - The compression can use the original. Only the decompression cannot use it.
  - The encoder sees the original near each vertex and gives a small code for each stored vertex. The code is quantized to 8-bit integers.
  - The stored PLY file holds the code as extra vertex properties. Thus the code is a part of the stored file size.
  - The decoder (the network of round 1) gets the base mesh and the codes, and it gives the displacements.
  - In variant B, the code of a vertex of the 2.5% mesh controls the vertices of the subdivision near it.
  - The normal loss changes to the squared angle between the normal of each original point and the normal of the nearest output point. This is closer to the RMSE angle of the task.
- Add the encoder to `model.py`:
  - For each vertex, a point MLP with a max pool reads the 16 nearest original points (offsets and normals).
  - 2 message passing layers, then a weighted mean into the stored vertices (the parents), then tanh and an 8-bit quantization with a straight-through gradient.
  - The decoder gets the code of each vertex as extra features: the weighted mean of the codes of its parents. A new vertex of the subdivision has the two ends of its coarse edge as parents.
- Add `save_stored` to `data.py`: a binary PLY file with the codes as `char` vertex properties. Trimesh reads the file again without a change.
- Change `training.py`: the options `code_size` (0 gives only the decoder) and `normal_loss` (`angle` or `cos`). The new default is `normal_loss="angle"` with `w_normal=0.05`. This weight is not calibrated yet.
- Local smoke test on 8 meshes (30 steps): the encoder and decoder (A and B), the decoder only, and `opt` all work. With 2 codes, the stored ratio of `chair_0984` (B) changes from 1.25 to 1.20.
- Result of `cal-v2` (`opt`, B, 1000 steps, 10 tune meshes, ratios to QEM, below 1 is better):

  | `w_normal` | `w_smooth` | Chamfer | Angle | Score |
  |---|---|---|---|---|
  | 0.01 | 0.1 | 0.339 | 0.806 | **0.573** |
  | 0.01 | 1 | 0.400 | 0.843 | 0.622 |
  | 0.05 | 0.1 | 0.519 | 0.786 | 0.653 |
  | 0.05 | 1 | 0.550 | 0.807 | 0.679 |
  | 0.2 | 0.1 | 0.801 | 0.809 | 0.805 |
  | 0.2 | 1 | 0.773 | 0.810 | 0.791 |

  The best pair is at the corner of the grid. A smaller weight can be better, but the difference to the next pair is small.
- Start round 2 with `w_normal=0.01` and `w_smooth=0.1`: `enc-v2ab`, `enc-v2cd`, `enc-v2ef`, `enc-v2g-opt`. The deadline is 1 h, because the account `mikoajrowicki` has less than 1.5 h of GPU time.
- Result of round 2 (`enc-v2*`): no variant improves the tune meshes. The selected checkpoint is always the start (QEM).
  - On 5 train meshes, the Chamfer ratio falls to 0.55, also without codes (`enc-v2c`: 0.552, `enc-v2b`: 0.554). Thus the decoder learns the train meshes by heart, and the codes do not add information.
  - The angle ratio increases also on the train meshes (1.15 to 1.22).
  - The direct optimization `opt-v2b` with the angle loss: tune Chamfer 0.33 and angle 0.80 of QEM, but test angle 1.69. The angle metric is very sensitive.
- Analysis of the angle error on 6 tune meshes (QEM 2.5%): 10% to 26% of the samples have an angle above 150 degrees. These samples give most of the RMSE angle. Example `night_stand_0258`: RMSE 89.7 degrees, 39.1 degrees without these samples.
  - Many of these samples are near the output surface (mean distance 0.007 on `night_stand_0258`). They come from thin parts with two opposite walls: after QEM, the nearest face is on the other wall.
  - A test: the encoder side can turn each QEM face to the orientation of the original (0 extra bytes). On the 10 tune meshes, the RMSE angle changes only from 69.0 to 64.9 degrees (QEM 2.5%) and from 63.8 to 60.7 degrees (QEM 10%). Thus most of these errors cannot be corrected.
- Changes for round 3 (`training.py`):
  - `augment`: a random rotation of each train mesh in each step (positions, normals, original points, encoder context, vector features). Without position features, the decoder then cannot identify a train mesh.
  - `normal_loss="angle90"`: an angle above 90 degrees does not count in the loss.
  - Check: the loss of a rotated mesh is equal to the loss of the mesh, in the range of the sampling noise. Local smoke test of the new path on 8 meshes: no errors.
- Result of round 3 (best checkpoint on the 10 tune meshes, ratios to the mesh without a network, below 1 is better):

  | Codename | Change to `enc-v3b` | Chamfer | Angle | Score |
  |---|---|---|---|---|
  | `enc-v3b` | base: B, 2 codes, no position, rotations, `angle90` | 0.919 | 0.980 | 0.950 |
  | `enc-v3c` | no codes | 0.968 | 1.007 | 0.987 |
  | `enc-v3d` | with position | 0.918 | 0.978 | 0.949 |
  | `enc-v3e` | no rotations | 0.984 | 1.014 | 0.999 |
  | `enc-v3f` | 8 codes | 0.782 | 0.932 | **0.857** |
  | `enc-v3g` | `w_normal=0.2` | 0.922 | 0.967 | 0.945 |
  | `enc-v3h` | full `angle` loss | 1.010 | 0.996 | 1.003 |
  | `enc-v3a` | variant A | 0.994 | 1.173 | 1.083 |

  - For the first time, the network improves the tune meshes. The rotations and the `angle90` loss are necessary: without one of them, the score is approximately 1.
  - The codes help, and more codes help more: 0 codes 0.987, 2 codes 0.950, 8 codes 0.857.
  - The position features do not change the result. `w_normal=0.2` gives the same score as 0.05.
  - Variant A does not improve QEM: QEM already puts its vertices at good positions, and each move makes the angle worse.
  - `enc-v3f` compared with QEM 10% (the baseline of the task) on the tune meshes: stored ratio 6.98 against 5.37 (a 23% smaller file), Chamfer median 0.88, but RMSE angle 1.21 of QEM 10%.
- Add the option `context_points` (the number of original points for each vertex in the encoder).
- Add to `training.py`:
  - `orient_faces`: the encoder turns each face of the stored mesh to the orientation of the original (0 extra bytes).
  - `final_evaluation`: scores a trained run on all meshes with two steps of the encoder that use the original: `orient` and `guard`. With `guard`, the encoder keeps the network output only if it is better than the mesh without the network (1 extra byte in the stored file).
- Test of `final_evaluation` with the model of `enc-v3f` on the 10 tune meshes (ratios to the mesh without a network / to QEM 10%):

  | orient | guard | Chamfer | Angle | Chamfer to QEM 10% | Angle to QEM 10% | Stored ratio | Network used |
  |---|---|---|---|---|---|---|---|
  | no | no | 0.782 | 0.932 | 1.052 | 1.211 | 6.98 | 10 |
  | no | yes | 0.774 | 0.910 | 1.045 | 1.189 | 7.02 | 9 |
  | yes | no | 0.778 | 0.918 | 1.027 | 1.212 | 6.98 | 10 |
  | yes | yes | 0.771 | 0.895 | 1.020 | 1.190 | 7.02 | 9 |

- Add `qem_curve` to `metrics.py`: the QEM of the task at the ratios 2.5%, 5%, 10%, 20%, 30% and 50%. Results: `results/qem-curve/qem-curve.csv`. On the tune meshes, QEM 5% has the stored ratio 6.82, Chamfer 1.126 and angle 1.091 of QEM 10%. Thus `enc-v3f` (ratio 7.02) has a better Chamfer distance than QEM at the same size, but a worse angle.
- On the test meshes, the mean Chamfer distance of QEM stays at 263 from 20% to 50%. One mesh (`table_0490`) gives most of it, because QEM removes its legs also at 50%. The report must also give the median.
- Add `figures.py`: renders of meshes with matplotlib (flat shading, |cos| light) and a plot of the quality against the compression ratio.
- Test of a variant C (QEM 5% with subdivision): on all 10 test meshes, QEM 5% gives the same mesh as QEM 2.5%. Thus variant C is equal to variant B on the test meshes. The change is not kept.
- Add `normal_loss="angle90both"`: the `angle90` loss also from each output point to its nearest original point. This term punishes output faces with a wrong tilt.
- Result of `enc-v5ab` (best checkpoint on the tune meshes, ratios to the mesh without a network):

  | Codename | Change to `enc-v3f` | Chamfer | Angle | Score |
  |---|---|---|---|---|
  | `enc-v3f` | base | 0.782 | 0.932 | 0.857 |
  | `enc-v5a` | `w_normal=0.5` | 0.880 | 0.907 | 0.893 |
  | `enc-v5b` | `angle90both` | 0.801 | 0.911 | 0.856 |

  A higher weight improves the angle, but the Chamfer distance becomes worse. `angle90both` improves the angle and keeps the score. The angle is the weak point, so the final configuration uses `angle90both`.
- Results of round 4 (best checkpoint on the tune meshes):

  | Codename | Change to `enc-v4b` (`enc-v3f` with 40000 steps) | Chamfer | Angle | Score | Stored ratio |
  |---|---|---|---|---|---|
  | `enc-v4c` | 16 codes | 0.779 | 0.928 | 0.853 | 5.69 |
  | `enc-v4d` | 128 hidden units | 0.790 | 0.928 | 0.859 | 6.98 |
  | `enc-v4e` | 32 original points | 0.791 | 0.908 | 0.849 | 6.98 |
  | `enc-v4f` | seed 1 | 0.774 | 0.945 | 0.859 | 6.98 |

  - `enc-v4ab` (base and variant A) waits in the queue of the account `bigdatamazur`.
  - The seed changes the score by approximately 0.01 (`enc-v3f` 0.857, `enc-v4f` 0.859). Smaller differences are not results.
  - 40000 steps, 128 hidden units and 16 codes do not improve the score. 16 codes make the stored file larger. 8 codes are the best compromise.
  - 32 original points and `angle90both` give small gains in the range of the noise, but they cost nothing.
- Start `final-v1`: the final configuration with seeds 0 and 1.
- Add to `figures.py`: `task_table` (the table of the task: a QEM 10% row and a network row for each test mesh, with mean and median) and `make_report` (final evaluation, table, renders of the 10 test meshes, quality against the compression ratio).
- Change `final_evaluation`: if the guard does not use the network, the output is the stored mesh without the subdivision. The subdivision alone does not change the shape, so it only makes the file larger.
- Test of `make_report` with `enc-v3f` (3.5 min on the local CPU). Test meshes against QEM 10%: mean Chamfer 255 against 293, median 34.4 against 31.8, mean RMSE angle 59.1 against 57.2. The network is better on `desk_0255` (Chamfer 243 to 138) and `table_0490` (2293 to 1500), but worse on `night_stand_0276` and `toilet_0393`: their 2.5% base meshes have fewer faces than QEM 10%. The renders show folds on the flat walls of the network output.
- Add the flatness loss (`w_flat`): two adjacent output faces must not bend more than in the input mesh. The loss is the decrease of the cosine of their normals. It is 0 for the input mesh. Its aim is to remove the folds on the flat walls.
- Start `enc-v6ab`. `final-v1` and `enc-v4ab` wait in the queue: Kaggle gives no free T4 GPUs at the moment.
- Add the first version of the report `SUMMARY.md` (in Polish, as in project 3). The final results come after `final-v1`.
- `final-v1`, `enc-v6ab` and `enc-v4ab` wait in the Kaggle queue for more than 1 h. Thus the report uses `enc-v4e` (the best tune score, 0.849) as the final model for now.
- Add the mode A+: QEM 10% with subdivision as the base mesh. The network is local, so the model of variant B works on this base without a new training (`final_evaluation(..., variant="a+")`).
- Change the guard: the encoder keeps the network output only if neither the Chamfer distance nor the RMSE angle is worse than without the network.
- Decision on the 10 tune meshes (model `enc-v4e`, ratios to QEM 10%):

  | Mode | Guard | Chamfer mean / median | Angle mean / median | Stored ratio (QEM 10%: 5.37) | Network used |
  |---|---|---|---|---|---|
  | A+ | mean of the ratios | 0.756 / 0.772 | 0.937 / 0.956 | 4.49 | 9 |
  | B | mean of the ratios | 0.993 / 0.833 | 1.227 / 0.974 | 6.98 | 10 |
  | A+ | both metrics | 0.834 / 0.884 | 0.917 / 0.956 | 4.84 | 6 |
  | B | both metrics | 1.142 / 0.965 | 1.205 / 0.974 | 7.71 | 6 |

  With the strict guard, no tune mesh in A+ is worse than QEM 10% in a metric. On the QEM curve at the ratio 4.84, the values are approximately 0.905 (Chamfer) and 0.94 (angle). Thus A+ is better than QEM at the same file size in both metrics. The report gives the two modes A+ and B with the strict guard.
- Change `make_report`: the two modes, a table and renders for each mode, and one plot with the two points. Results in `results/summary/` (6.5 min on the local CPU).
- Test results with `enc-v4e` (10 test meshes):

  | | Chamfer mean / median | RMSE angle mean / median | Stored ratio mean / median |
  |---|---|---|---|
  | QEM 10% | 292.6 / 31.8 | 57.2 / 52.2 | 5.48 / 6.09 |
  | A+ | 278.2 / 29.6 | 54.7 / 50.0 | 5.08 / 5.78 |
- Fill the report `SUMMARY.md` with the results of `enc-v4e` (modes A+ and B), the figures and the conclusions.
- `final-v1`, `enc-v6ab` and `enc-v4ab` complete after approximately 3 h in the Kaggle queue. Best tune scores:

  | Run | Change | Tune score | Chamfer | Angle |
  |---|---|---|---|---|
  | `enc-v4b` | round 4 base (B, 8 codes, 16 points, 40000 steps) | **0.834** | 0.776 | 0.891 |
  | `enc-v4e` | 32 points | 0.849 | 0.791 | 0.908 |
  | `final-v1b` | `angle90both`, 32 points, 30000 steps, seed 1 | 0.868 | 0.821 | 0.916 |
  | `final-v1a` | the same, seed 0 | 0.873 | 0.835 | 0.911 |
  | `enc-v6a` | `final-v1a` with `w_flat=0.01` | 0.883 | 0.839 | 0.927 |
  | `enc-v6b` | `final-v1a` with `w_flat=0.05` | 0.997 | 0.993 | 1.002 |
  | `enc-v4a` | variant A | 1.075 | 0.960 | 1.190 |

  `enc-v4f` (the base with seed 1) has 0.859. Thus the difference between seeds is up to 0.025. The flatness loss does not help.
- Select `enc-v4b` as the final model, because it has the best tune score. With the strict guard on the tune meshes, mode A+ gives Chamfer 0.827 / 0.895 and angle 0.903 / 0.934 (mean / median, stored ratio 4.84). `enc-v4e` gives 0.834 / 0.884 and 0.917 / 0.956.
- Make the report again with `enc-v4b` (`python figures.py results/enc-v4ab/enc-v4b results/summary`). Test results:

  | | Chamfer mean / median | RMSE angle mean / median | Stored ratio mean / median |
  |---|---|---|---|
  | QEM 10% | 292.6 / 31.8 | 57.2 / 52.2 | 5.48 / 6.09 |
  | A+ (`enc-v4b`) | 278.5 / 31.9 | 55.3 / 51.6 | 5.26 / 5.78 |
  | A+ (`enc-v4e`) | 278.2 / 29.6 | 54.7 / 50.0 | 5.08 / 5.78 |
  | B (`enc-v4b`) | 353.3 / 81.9 | 58.7 / 51.6 | 5.83 / 6.09 |

  The network is used on `desk_0255` and `toilet_0393`. On the QEM curve at the ratio 5.26, QEM gives approximately 289 (Chamfer) and 55.8 (angle). Thus A+ is better than QEM at the same file size in the two metrics.
- Update `SUMMARY.md` with the results of `enc-v4b` and the round 6.
- Add the section "Open idea: the network gets the original mesh" for a later test. No implementation.
- Start the open idea with the method "learned simplification". The user selected it.
- Test the QEM of MeshLab (`pymeshlab`) without a network on the 10 tune meshes (means / medians):

  | Method | Compression ratio | Chamfer | RMSE angle (deg) |
  |---|---|---|---|
  | `decimate_mesh` (QEM of trimesh) | 5.37 / 4.51 | 183.4 / 46.9 | 63.8 / 63.9 |
  | MeshLab QEM, target 10% | 8.59 / 8.80 | 83.8 / 12.1 | 41.4 / 43.7 |
  | MeshLab QEM, face count of `decimate_mesh` | 5.40 / 4.57 | 115.5 / 8.7 | 34.0 / 34.9 |

  - MeshLab reaches the target of 10%. The QEM of trimesh stops early on many meshes.
  - At the same face count, MeshLab has a much smaller error. This gain does not come from a network.
  - Thus the network must be compared with MeshLab without weights. The report must give three rows: `decimate_mesh`, MeshLab without a network, MeshLab with the network.
- Add `pymeshlab` to `requirements.txt` and install it with uv.
- Add `simplify.py`:
  - The pipeline keeps steps 1, 2 and 4 of `decimate_mesh` (cleaning, target of 10%, normalization). Step 3 is the QEM of MeshLab with a weight for each vertex.
  - `WeightNet`: 2 message passing layers on the original mesh give a value for each vertex. The start is 0 for all vertices (equal weights).
  - Features: vertex normal, vector to the mean of the neighbours, log mean edge length, spread of the face normals, log degree, boundary flag, log vertex area, log area of the connected part. With `invariant=True`, the two vectors become their length and their dot product.
  - MeshLab maps the vertex values linearly from their minimum and maximum. With equal values, the division is by 0 and the result is random (score 36 times worse). Two unused anchor vertices with the values -log(100) and log(100) fix the range. Then equal values give the result without weights (score 0.988).
  - Training: OpenAI-ES with antithetic pairs, rank shaping and Adam (population 32, 8 train meshes for each generation). The fitness is a fast form of the two metrics, as a ratio to MeshLab without weights.
  - The best tune score selects the parameters. `final_evaluation` gives the task metrics on all meshes for `meshlab10`, `net10` and `net10-guard`. The guard costs 0 bytes, because the stored file is the output mesh.
- Local tests: 10 generations (population 32) take 0.8 min with 8 workers. The tune score changes from 0.988 to 0.912. Both feature variants do all steps, also the final evaluation.
- Add the job `orig-v1ab` (CPU, account `mikoajrowicki`). The job first checks that equal values give the result without weights.
- The job `orig-v1ab` is complete (2 h 35 min). The outputs are in `results/orig-v1ab/`.
  - The ES training is not stable. The tune score goes up and down by a large amount between the evaluations.
  - The best tune score selects the parameters: `orig-v1a` 0.878 (generation 100), `orig-v1b` 0.906 (generation 120). Thus `orig-v1a` is the selected variant.
  - Means on the 10 tune meshes (Chamfer / RMSE angle in degrees): MeshLab without a network 384.8 / 55.6, `orig-v1a` 132.7 / 47.3, `orig-v1a` with the guard 132.2 / 45.8.
  - Test means of the selected variant `orig-v1a` (means / medians):

  | Method | Compression ratio | Chamfer | RMSE angle (deg) |
  |---|---|---|---|
  | `decimate_mesh` (`qem10`) | 5.48 / 6.09 | 292.6 / 31.8 | 57.2 / 52.2 |
  | MeshLab QEM without a network | 9.22 / 9.30 | 55.9 / 13.6 | 53.1 / 43.2 |
  | MeshLab QEM with `orig-v1a` | 9.32 / 9.49 | 51.1 / 20.9 | 53.1 / 49.4 |
  | MeshLab QEM with `orig-v1a` and the guard | 9.22 / 9.41 | 25.3 / 13.6 | 51.0 / 42.6 |

  - Without the guard, the network is better on some meshes and much worse on others (for example `table_0490`: Chamfer 13.4 becomes 207.0).
  - With the guard, the network is used on the test meshes where both metrics are better. The largest gain is on `chair_0984` (Chamfer 332.9 becomes 92.0).
  - `decimate_mesh` stops early on many meshes. Thus it has more faces, a smaller compression ratio and, on some meshes, a smaller error than MeshLab (for example `chair_0984`).
- Correction of the first MeshLab table (tune meshes): that test did not normalize the output (step 4 of `decimate_mesh`). With the normalization, MeshLab gives the Chamfer 384.8 / 23.2 (mean / median) and the mean angle 55.6. Without it, the same code now gives 167.4 / 15.4 and 44.8. The value 83.8 of the first test is not reproduced. The normalization is a part of the task script, so `simplify.py` keeps it.
- Add the section "Dodatkowo: sieć na oryginale" to `SUMMARY.md` with the table of four rows. Add `simplify.py` to the list of files.
- Add `simplify_report` to `figures.py`: renders of the 10 test meshes for `orig-v1a` (`results/summary/test-meshes-meshlab-1.png`, `-2.png`) and the local metrics (`final-local.csv`). The function needs `model.pt` of `orig-v1a` (11 KB, from the Kaggle output). Git ignores `model.pt`, so it is only on the local machine.
- The same network gives different outputs on Windows and on Kaggle (Linux) for 2 of 10 test meshes. The QEM order is very sensitive to small numerical differences.
  - `desk_0255`: Chamfer 25.0 on Kaggle, 210.6 locally. `table_0490`: 207.0 on Kaggle, 114.5 locally. The local outputs do not change between runs.
  - Local test means with the guard: Chamfer 31.7 (Kaggle 25.3), RMSE angle 52.1 (Kaggle 51.0). The guard rejects the network on `desk_0255` locally.
  - The renders use the local guard. `SUMMARY.md` gives both results.
- The lecturer answered two questions of the user:
  - `decimate_mesh` is only the baseline. A method does not have to use it. Thus the MeshLab variant (`orig-v1a`) is a full solution.
  - The Chamfer distance can use all points. We use all vertices of the two meshes as the main form.
- Add `chamfer_vertices` and `add_vertex_chamfer` to `metrics.py`. `evaluate` gives both forms of the Chamfer distance.
- Add the column `chamfer_vertices` to `baselines.csv`, `final-aplus.csv` and `final-b.csv` of `enc-v4b`, and `final-local.csv` of `orig-v1a`. The old columns do not change.
- Test means / medians of the Chamfer distance on vertices:

  | Method | Chamfer (vertices) |
  |---|---|
  | `decimate_mesh` | 27.85 / 10.12 |
  | A+ (`enc-v4b`) | 28.25 / 9.05 |
  | mode B (`enc-v4b`) | 77.99 / 11.87 |
  | MeshLab QEM without a network | 11.87 / 10.37 |
  | MeshLab QEM with `orig-v1a` and the guard (local) | 11.03 / 8.10 |

  - The vertex form gives a good value to a mesh that keeps the original vertices. `decimate_mesh` often stops early, so it keeps many original vertices (`bathtub_0154`: 0.01).
  - The subdivision of A+ adds new vertices. On `desk_0255`, the vertex form increases from 0.95 to 8.05, but the surface form decreases from 243 to 132.
- Change `task_table` in `figures.py`: it accepts a list of methods and shows both forms of the Chamfer distance. Make the tables `table-final-aplus.md`, `table-final-b.md` and the new `table-meshlab.md`.
- Change `SUMMARY.md`: two solutions (A+ and MeshLab with the network), the vertex form as the main Chamfer distance, and the surface form as a second column.
- Add two options to `train_es` in `simplify.py`:
  - `batch=None`: each generation uses all 30 train meshes. The ES training of `orig-v1ab` was not stable, and the random batch of 8 meshes adds noise.
  - `vertex_chamfer=True`: the fitness adds the ratio of the Chamfer distance on vertices, the main form of the report.
- Local smoke test (population 32, all train meshes, 4 workers): approximately 18 s for each generation. Equal weights give the relative score 1.0.
- Add the job `orig-v2ab` (CPU, account `mikoajrowicki`). Select the variant with the task metrics on the tune meshes, because the two fitness forms have different scales. Do the final evaluation also locally (see the platform differences of `orig-v1a`).
- The job `orig-v2ab` is complete. The outputs are in `results/orig-v2ab/`.
  - Best fitness on the tune meshes: `orig-v2a` 0.877 (generation 40), `orig-v2b` 0.837 (generation 130). The train score now decreases steadily, but the tune score still goes up and down.
- Add the parameter `out_name` to `final_evaluation` in `simplify.py`. Do the final evaluation of `orig-v1a`, `orig-v2a` and `orig-v2b` locally on all meshes (`final-local-all.csv`).
- Tune means with the guard (Chamfer on vertices / Chamfer on the surface / RMSE angle):
  - `orig-v1a`: 14.55 / 132.2 / 44.9
  - `orig-v2a`: 14.78 / 141.7 / 46.7
  - `orig-v2b`: 16.76 / 141.7 / 46.7
  - MeshLab without a network: 20.34 / 384.8 / 55.6
- `orig-v1a` has the best tune result in all three metrics. Thus `orig-v1a` stays the selected model. The report does not change.
- For information only (not for a decision), test means with the guard: `orig-v1a` 11.03 / 31.7 / 52.1, `orig-v2b` 10.80 / 53.8 / 50.7. The differences between the models are small, and the order changes between the metrics.
- A guard on all three metrics gives almost the same results as the guard on two metrics.

### 2026-12-14

- Change the order of the solutions in `SUMMARY.md`. The MeshLab variant with the network (`orig-v1a`) is now solution 1, because it agrees with the answer of the lecturer. The A+ mode (`enc-v4b`) is now solution 2: it uses `decimate_mesh` literally, but its Chamfer distance on vertices is worse than the baseline.
- Give each solution its own section with the method, the experiments and the test results. Add the table of the `orig-v1` and `orig-v2` runs on the tune meshes.
- Change `rate_distortion` in `figures.py`: three panels (Chamfer on vertices, Chamfer on the surface, RMSE angle) and the points of the two solutions. The new function `report_plot` makes this plot. `make_report` does not make the plot now.
- Compute `results/qem-curve/qem-curve.csv` again, because the old file did not have the Chamfer distance on vertices. The old columns do not change.
- Write `SUMMARY.md` as a report for the lecturer: remove the author line, the notes about the e-mails and the history of the work. Define the modes A, A+ and B. Use Polish headers in the task tables. Add the first half of the mode B renders.

### 2026-12-16

- Make `SUMMARY.md` shorter (4593 words become approximately 3100 words):
  - Remove the references to the lecture slides.
  - Remove the table of the mode and guard selection. One sentence gives the tune result of the final model.
  - Make the description of the metrics, the methods and the experiment rounds shorter.
  - Remove the renders of mode B. A short paragraph gives its result.
  - Remove the column "Po QEM 2.5%" from the data table.
- Correct the statement about the guard of solution 2. The guard compares the network output with the base mesh with the corrected face orientation, not with `decimate_mesh`. Thus 3 test meshes are a little worse than `decimate_mesh`.
- Use one test table in `SUMMARY.md`, in the form of page 3 of the task: columns mesh, compression ratio, Chamfer, RMSE angle. It has two rows for each test mesh (`decimate_mesh` and `orig-v1a`). The Chamfer column uses the vertex form.
- Remove the test table of mode A+ (`enc-v4b`) and the data table with the face counts. The text gives the important values. The full A+ table stays in `results/summary/table-final-aplus.md`.
- Change the order of the solutions in `SUMMARY.md`. The A+ mode (`enc-v4b`) is now solution 1, and the MeshLab variant (`orig-v1a`) is now solution 2. The limits of solution 1 give the reason for solution 2. The report ends with the best result.
- Move the legend of `rate-distortion.png` below the three panels, because it covered the QEM curve. Change the labels to the new order of the solutions and make the plot again.
- Remove the model names (`enc-v4b`, `orig-v1a`) and the mode names (A, A+, B) from the text of `SUMMARY.md` and from the legend of `rate-distortion.png`. The model names stay only in the experiment table of solution 2 and in its notes.
- Add the paragraph "Dlaczego sieć nie upraszcza siatki sama" to the introduction of `SUMMARY.md`. It gives the reasons for the selected approach: 30 train meshes, the memorization in rounds 1 and 2 of solution 1, and the CAD meshes with sharp edges.
- Correct the caption of `rate-distortion.png` in `SUMMARY.md`. The QEM curve shows 5 points, not 6: the targets 5% and 2.5% give the same meshes on all 10 test meshes. On `bathtub_0154`, `chair_0984`, `desk_0255` and `table_0490`, QEM gives the same face count for all targets from 50% to 2.5%.
- Remove the column "stored base" from the renders of solution 1 (`test-meshes-final-aplus-1.png`, `-2.png`). With the 10% base, the stored mesh has the geometry of `decimate_mesh`, so the column showed the same mesh two times. `make_report` in `figures.py` keeps the column only for the 2.5% base. Make the renders again and change the caption in `SUMMARY.md`.
- Add five notes to `SUMMARY.md`:
  - The cause of the early stop of the QEM of trimesh: it rejects collapses that flip or degenerate a triangle. Thin boxes with 12 triangles stay (`chair_0984` has 12 of them, 144 faces for a target of 48).
  - The number of points of the two Chamfer forms, below the table "Wynik".
  - The size of the stored file does not include the weights of the decoder.
  - The output of solution 1 after the decompression has 4 times more faces than the base mesh (`desk_0255`: 656 faces, the original has 267).
  - The reasons for the worse Chamfer distance of solution 2 on 4 test meshes, below the task table.

### 2026-12-16 (network without QEM)

- Make the branch `pro4-select`. The goal: test a network that simplifies the mesh without QEM. If the result is not useful, the branch stays out of `main`.
- Add the method `select` to `simplify.py`:
  - `cluster`: keep the vertices with the highest values, and move each other vertex to the nearest kept vertex along the edges (vertex clustering). A binary search finds the number of kept vertices for the target of 10% of the faces.
  - The kept vertices stay at their original positions. There is no QEM and no guard.
  - `prior`: the best simple rule on the train meshes. It is the length of the vector to the mean of the neighbours plus 0.5 times the log vertex area.
  - The ES fitness can use the mean of the log ratios, because the ratios of `select` go from 1 to more than 100.
- Local test of simple rules on the tune meshes (geometric mean of the ratio to MeshLab without weights): random network 1 to 157 for each mesh, spread of the face normals 4.12, vector to the neighbours 1.07, `lap-area` 1.03.
- Local smoke test of both variants (3 generations, population 8): all steps work, also the final evaluation. One generation with the population 32 takes approximately 25 s.
- Add the job `sel-v1ab` (CPU, account `mikoajrowicki`).

### 2026-12-16 (results of `sel-v1ab`)

- The job `sel-v1ab` is complete. The outputs are in `results/sel-v1ab/`.
- The best tune score selects the variant: `sel-v1a` -0.115 (generation 140), `sel-v1b` -0.035 (generation 600). Thus `sel-v1a` is the result.
- Test meshes, means, `sel-v1a` against MeshLab without weights and `decimate_mesh`:

  | | Chamfer (vertices) | Chamfer (surface) | Angle RMSE | Ratio (stored file) |
  |---|---:|---:|---:|---:|
  | `decimate_mesh` (QEM 10%) | 27.85 | 292.6 | 57.2° | 5.48 |
  | MeshLab QEM 10% | 11.87 | 55.9 | 53.1° | 9.22 |
  | `sel-v1a` net | 19.36 | 126.9 | 63.2° | 9.02 |
  | `sel-v1a` rule only | 58.63 | 109.2 | 70.7° | 9.10 |

- On the train meshes, the network is better than MeshLab (geometric mean of the vertex Chamfer ratio 0.96 for `sel-v1a`, 0.89 for `sel-v1b`). On the test meshes, it is worse (1.57 and 1.65). The network does not generalize from 30 meshes.
- Conclusion: the network without QEM is not useful. The final solution stays MeshLab + network. Add one paragraph with these numbers to `SUMMARY.md`, below "Dlaczego sieć nie upraszcza siatki sama".
- Move the description of the network without QEM from the paragraph below "Dlaczego sieć nie upraszcza siatki sama" to a new section "5. Próba bez QEM" in `SUMMARY.md`. The section has the method, a table with means and medians on the test meshes and the conclusion. "Wnioski" is now section 6.

### 2026-12-16 (shorter report)

- Make the branch `pro4-report` from `main`.
- `SUMMARY.md`:
  - Replace the paragraph "Dlaczego sieć nie upraszcza siatki sama" with a short paragraph "Sieć bez QEM" at the top of the report.
  - Add the row "Sieć bez QEM" to the table "Wynik" and one bullet below the table.
  - Remove the section "5. Próba bez QEM". "Wnioski" is section 5 again.
  - Make the description of solution 1 shorter: the training, the experiments (one paragraph, no table) and the test results. Remove the paragraph about the 2.5% base mesh.
- `figures.py`:
  - `report_plot` shows the network without QEM in place of solution 1 with the 2.5% base mesh.
  - `make_report` has the argument `only`. It renders only these test meshes in one figure.
- Solution 1 has one render, `test-meshes-final-aplus.png`, with the 2 test meshes that the guard lets through (`desk_0255`, `toilet_0393`). Remove `test-meshes-final-aplus-1.png` and `-2.png`.
- Remove the section "Pliki" from `SUMMARY.md`. The reports of projects 1 and 2 do not have it.
- Add the bullet "Sieć bez QEM nie uogólnia" to "Wnioski" in `SUMMARY.md`.
- Correct the last change: the user wants a separate section for the network without QEM, not a bullet in "Wnioski".
  - Remove the bullet "Sieć bez QEM nie uogólnia" from "Wnioski".
  - Add the short section "3. Sieć bez QEM" before the two solutions: the method and the result in two paragraphs. The table "Wynik" has the numbers.
  - The paragraph at the top of the report is now one sentence with a link to section 3.
  - Solution 1 is section 4, solution 2 is section 5, "Wnioski" is section 6.
- Move the section "Sieć bez QEM" after solution 2, because it uses the network of solution 2. The sections are now: 3. Rozwiązanie 1, 4. Rozwiązanie 2, 5. Sieć bez QEM, 6. Wnioski.

### 2026-12-16 (order of the report)

- Make the branch `pro4-results-order` from `main`.
- Move the section "Wynik" of `SUMMARY.md` from the top to the end, before "Wnioski". It is now section 6, and "Wnioski" is section 7. Change the references to the table in sections 4.3 and 5.
- Update the public explainer page of the project: the new order of the solutions, a section about the network without QEM, 5 methods in the bar charts, and a new render of `desk_0255` without the column of the stored base mesh.

### 2026-12-16 (corrections of the report)

- Make the branch `pro4-report-fixes` from `main`.
- Step 5 of solution 1 in `SUMMARY.md` now tells that the encoder runs the decoder as a test. The guard compares this output with the mesh of step 2.
- Use standard terms in `SUMMARY.md`: "metryki przybliżone" in place of "szybkie metryki" (sections 4.1 and 4.2), "próbkowanie antytetyczne" and "normalizacja rangowa" for the parts of OpenAI-ES. Section 4.1 now tells how the approximate metrics differ from the metrics of the task.
- Remove the list of the parts of OpenAI-ES from section 4.1 of `SUMMARY.md`. Only the name of the method stays.

### 2026-12-16 (table 4.2 of the report)

- Make the branch `pro4-report-fixes-2` from `main`.
- Table 4.2 of `SUMMARY.md` has only the task metrics on the tune meshes. Remove the column of the tune score (approximate metrics, not comparable for `orig-v2b`) and the row `orig-v1b` (it has no task metrics, because the tune score rejected it before the local evaluation).
