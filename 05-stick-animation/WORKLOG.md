# Work log: project 5

## Jobs

| Date | Job | Link | Comment | Status |
|---|---|---|---|---|
| 2026-12-16 | data-v1 | [sigk-p5-data-v1](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-data-v1) | Convert all recordings to windows of shape [48, 15, 3], CPU. Output: `motions.npz` and `recordings.csv`. Result: 12074 walk and 397 jump windows for training, 942 walk and 91 jump windows for the test. 15 min. | complete |
| 2026-12-16 | train-v1ab | [sigk-p5-train-v1ab](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-train-v1ab) | 50000 steps: `train-v1a` (base), `train-v1b` (no velocity loss). It also trains `encoder.pt` for FMD. Result: the two variants are near the row `train` on the test set. The time limit stopped them after approximately 48600 steps. 2.5 h. | complete |
| 2026-12-16 | data-v2 | [sigk-p5-data-v2](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-data-v2) | As `data-v1`, but the jump windows of the train set start at each second frame (and not at each 12th). The test windows do not change. Result: 2323 jump windows for training. CPU, 11 min. | complete |
| 2026-12-16 | train-v2abcd | [sigk-p5-train-v2abcd](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-train-v2abcd) | Tune subjects, 40000 steps: `train-v2a` (base), `train-v2b` (no velocity loss), `train-v2c` (bone length loss), `train-v2d` (only each 12th jump window). Result: on the tune subjects all four are near the row `train`. The bone loss decreases the change of the bone lengths, but FMD is a little worse. 1.8 h. | complete |
| 2026-12-16 | train-v2efgh | [sigk-p5-train-v2efgh](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-train-v2efgh) | Tune subjects, 40000 steps: `train-v2e` (random body size, 10%), `train-v2f` (the network predicts the noise), `train-v2g` (small model), `train-v2h` (large model). Result: `train-v2e` has the best FMD for jump. The prediction of the noise is clearly worse, and the small model is a little worse. `train-v2h` stopped after 33148 steps. 1.8 h. | complete |
| 2026-12-17 | train-v3abcd | [sigk-p5-train-v3abcd](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-train-v3abcd) | Tune subjects, changes of `train-v2e`: `train-v3a` (seed 1), `train-v3b` (body size 20%), `train-v3c` (dropout 0.3), `train-v3d` (bone length loss with weight 30). Result: a body size of 20% gives the best FMD for jump (64), but FMD for walk is worse (8.5). Dropout 0.3 does not help. 1.7 h. | complete |
| 2026-12-17 | train-v3efg | [sigk-p5-train-v3efg](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-train-v3efg) | Tune subjects: `train-v3e` (1000 diffusion steps), `train-v3f` (large model), `train-v3g` (`train-v2a` with seed 1). The first two have a random body size of 10%. Result: 1000 steps and the large model are equal to `train-v3a` or a little better. 1.9 h. | complete |
| 2026-12-17 | evaluate-v1 | [sigk-p5-evaluate-v1](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-evaluate-v1) | Compare all models of `train-v2*` and `train-v3*` on the tune subjects, with 3 random seeds of the generation and 3 guidance values. Output: `scores.csv`. Result: all good models are within 2-6% of the row `train`. The difference between seeds is approximately 2%. The prediction of the noise, the small model and a body size of 20% are worse. 45 min. | complete |
| 2026-12-17 | final-v1 | [sigk-p5-final-v1](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-final-v1) | Train on all train subjects with a random body size of 10%: `final-v1a`, `final-v1b` (large model), `final-v1c` (seed 1). The tune results select the model and the guidance. Result: all three train 40000 steps. 1.8 h. | complete |
| 2026-12-17 | test-v1 | [sigk-p5-test-v1](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-test-v1) | The table of the task on the test subjects with 3 seeds: `final-v1a`, `final-v1b`, `final-v1c`, `train-v1a`, `train-v1b`. The figures of `final-v1a` and a test of the text command. Result: `final-v1a` has FMD 5.6 (walk) and 14.8 (jump). The real train motions have 5.0 and 18.5. All models are equal within the random difference. 20 min. | complete |
| 2026-12-21 | figures-v1 | [sigk-p5-figures-v1](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-figures-v1) | Clear examples of `final-v1a` for the report, seen from the side. Select 3 of 100 walks (longest forward movement) and 3 of 100 jumps (forward, with a flight phase, highest lift). CPU. Result: of 100 generated jumps, 59% go forward, 36% stay in place or go to the side, and 5% go backward. The real jump windows have 66%, 31% and 3%. | complete |
| 2026-12-21 | figures-v2 | [sigk-p5-figures-v2](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-figures-v2) | As `figures-v1`, but with the view of the task, and a selected motion must stay in the axes (-1.5 m to 1.5 m). CPU. Result: the same jumps as `figures-v1`. One walk of `figures-v1` leaves the axes, so another walk replaces it. | complete |

## State (2026-12-17)

The project is complete. The report is `SUMMARY.md`, and the notebook is `experiments.ipynb`.

- The final model is `final-v1a`. Its file `model.pt` is in the output of the job `final-v1` (only on Kaggle).
- All jobs use the data of `data-v2` and the FMD encoder of `train-v1ab`.
- The last step is the merge of `pro5` into `main`, after the approval of the team.

Facts for the report:

- The task does not define the features of FMD or the target of MPJPE. `SUMMARY.md` gives our definitions.
- The test set has only 91 jump windows of 5 persons. Thus FMD for jump is less exact than FMD for walk.
- The frame rate of 141 and 143 is our conclusion from the fall acceleration and the step frequency. The CMU web page gives a different value.
- The text input accepts a text that contains "walk" or "jump". The model uses a label, not a language model.

Facts for the work:

- The token of the second account (`nchoszczyk`, in `~/.kaggle/kaggle2.json`) failed in a test. Only `nataliachoszczyk` works on this machine.
- `kaggle kernels files` shows wrong sizes.

## Log

### 2026-12-16

- Make the branch `pro5` and the folder `05-stick-animation`.
- Add the values of project 5 to `KAGGLE.md`.
- Add `data.py`: the selection of the recordings and the conversion to windows of shape [48, 15, 3].
  - The labels come from the descriptions in the spreadsheet of the dataset, as the task tells.
  - Keep all types of walk and jump. Remove recordings with a second action, for example "run jump" or "walk jump".
  - Result: 533 walk recordings and 113 jump recordings, before the removal of duplicates.
  - Use 24 fps, the value in the drawing code of the task. Thus 48 frames are 2 s.
  - Each window starts with the person turned to +X. The mean pelvis position is the origin. The unit is the meter.
- Add `visualization.py`: the connections and the 3D animation from the code of the task.
- Problems of the dataset that `data.py` corrects:
  - Frame 0 of each file is a T-pose. Remove it.
  - The subjects 74, 75, 77, 141 and 143 have 60 fps, but the files give 120 fps. The CMU web page gives 60 fps only for 74, 75 and 77. With 120 fps, most jumps of 75, 141 and 143 fall with approximately 40 m/s^2.
  - Some motions occur two times with different names. The subjects 102, 103 and 105 are copies of 78, 93 and 91. Compare the content of the files and keep one copy.
- A jump window must have a flight phase: the vertical acceleration is below -6 m/s^2. The first rule used the ankle height. It also accepted walks on uneven terrain.
- Do a local test with 222 recordings: all 99 unique jump recordings and 123 walk recordings.
  - The joint positions agree with a separate calculation of the skeleton. The largest difference is 1.3 mm (40 recordings).
  - The result is 488 jump windows and 2883 walk windows.
  - 10% of the jump windows and 1% of the walk windows go out of the axis limits of the task code (1.5).
- Add two GIF files of real motions in `results/data-check/`.
- Add the split and `prepare` to `data.py`. The test subjects are 7, 13, 35, 82, 83, 104, 139, 141 and 142. No subject is in the two parts.
- Add the job `data-v1`. A local test with 12 recordings of each motion passes.
- Add the list of the recordings of `data-v1` in `results/data-v1/`. The file `motions.npz` stays on Kaggle.
- Add `model.py`: a DDPM with 100 steps and a transformer that predicts the clean motion. The text of the user gives the label `walk` or `jump`.
- Add `metrics.py`. The task does not define these details, so the report must tell them:
  - FMD uses the 32 latent features of an autoencoder. The train set is its only training data. All experiments use the same encoder file.
  - MPJPE is the error between each test motion and the nearest of 500 generated motions, in mm.
  - Var is the variance between the generated motions, in cm^2.
  - The row `train` of the table has the metrics of real train motions. It is the reference value.
- Add `training.py`: training, evaluation, and the generation of a GIF from a text.
  - Each batch has 50% walk and 50% jump. A left-right mirror gives more variety.
  - The evaluations during the training compare with the train set. Only the final evaluation uses the test set.
- Do a local CPU test with a small model, 1500 steps and 1048 train windows. All steps work. The bone lengths change by approximately 5 mm in time. The jumps are not good after this short training.
- Add the job `train-v1ab`.
- Add the tune subjects 16, 81, 85, 124 and 131 (63 jump and 238 walk windows). They are a part of the train set. They select the settings, so the test set has no effect on a decision. The final model uses all train subjects.
- Add more jump windows for the training: one window for each second frame. The number of jump windows goes from 397 to approximately 2300.
- Add options for the experiments: the loss of the bone lengths, the prediction of the noise, the random body size, and a list of guidance values.
- Add mixed precision, because 5000 steps took approximately 15 minutes.
- Add checks of the motions to `metrics.py`: the share with a real walk or jump, the change of the bone lengths, and the distance to the nearest train motion.

### 2026-12-17

- Add the results of the second group of experiments. FMD of the tune jumps is approximately 70 for all models, and also for the real train motions. Thus the difference between persons gives most of the value.
- Correct the check of the nearest train motion. The old check did not use the mirrored motions and the additional jump windows. Do not use the column `nearest` of the jobs `train-v2*`.
- Add the check of the acceleration of the joints.
- Add the third group of experiments. It has two runs with a second seed, to measure the random difference.
- Add the results of the third group. The random body size of 10% decreases FMD for jump by approximately 3 in the two seeds. The difference between two seeds is below 1.
- Add `evaluate_models` to `training.py` and the job `evaluate-v1`.
- Start the job `final-v1`. The decision rule is fixed before the test results are known: the lowest mean of FMD / FMD of the row `train` on the tune subjects. If the difference is smaller than the difference between seeds, use the simpler model.
- Select `final-v1a` with guidance 1. On the tune subjects, the large model and other guidance values are better by less than the difference between seeds. Thus the decision rule selects the simpler model.
- Add `make_figures` to `training.py` and the job `test-v1`. A local test of the text command passes. A text without "walk" or "jump" gives an error message.
- Add the results of `test-v1`, the notebook `experiments.ipynb` and the report `SUMMARY.md`.
- Add the figure of the learning curves in `results/summary/`.
- Add project 5 to the main README.

### 2026-12-21

- The random examples in the report are jumps in place. With the default view, the stickman also looks like it jumps backward.
- Measure the direction of the real jump windows: 324 forward, 127 in place, 22 to the side, 15 backward. Thus a jump to the back is rare in the data.
- Add `make_examples` to `training.py` and a side view to `visualization.py`. The side view shows the +X direction to the right.
- Add the job `figures-v1`.
- The report shows 3 examples of each group: train walk, train jump, generated walk and generated jump. Remove the random examples and the real test jumps from the report.
- Move the results and the examples to the end of the report (section 5), as in projects 1, 2 and 4. Remove the list of files from the report.
- Use the view of the task for all examples, and not the side view. The side view was not clear.
- Add `make_train_examples` to `training.py`. It selects real train examples with the rule of `make_examples`. Each example comes from a different person, and all examples stay in the axes. The jump examples do not use the recordings with special jumps (twists, turns, uneven terrain).
- Add the real examples to `results/train-examples/` (local CPU run, 1 min).
- Add the job `figures-v2`.
- Add the results of `figures-v2` to `results/figures-v2/`. The report uses them. Remove `results/figures-v1/`.

### 2026-12-22

- Edit the report `SUMMARY.md`:
  - Add the full name of DDPM.
  - Put the section of the metrics before the section of the model.
  - Mark in the table of the experiments that a lower value is better.
  - Remove the numbers of windows and the paragraph about the tune subjects from section 1.
  - Remove the table that compares the final models on the test set. The results stay in the results folder.
  - Make the conclusions of the experiments simpler.
  - Add a short description of each group of variants to the section of the experiments.
  - Replace section 5.3 (checks of the motions) with two sentences in the conclusions. Remove the definitions of these checks from section 2.
