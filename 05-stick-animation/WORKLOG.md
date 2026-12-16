# Work log: project 5

## Jobs

| Date | Job | Link | Comment | Status |
|---|---|---|---|---|
| 2026-12-16 | data-v1 | [sigk-p5-data-v1](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-data-v1) | Convert all recordings to windows of shape [48, 15, 3], CPU. Output: `motions.npz` and `recordings.csv`. Result: 12074 walk and 397 jump windows for training, 942 walk and 91 jump windows for the test. 15 min. | complete |
| 2026-12-16 | train-v1ab | [sigk-p5-train-v1ab](https://www.kaggle.com/code/nataliachoszczyk/sigk-p5-train-v1ab) | 50000 steps: `train-v1a` (base), `train-v1b` (no velocity loss). It also trains `encoder.pt` for FMD. | running |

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
