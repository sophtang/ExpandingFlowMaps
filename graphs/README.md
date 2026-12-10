# QM9 molecular graph generation

Run these commands from the release root with Python 3.11 on CPU or CUDA. Set `QM9_RAW` to the directory containing the raw QM9 files.

```bash
python -m pip install -r requirements-qm9.txt --extra-index-url https://download.pytorch.org/whl/cu124
python -m graphs.prepare_cfm_qm9 --raw "$QM9_RAW" --out data_cache/cfm_qm9
```

The raw directory should contain `gdb9.sdf` and `gdb9.sdf.csv` from the QM9 archive, plus the exclusion list saved as `uncharacterized.txt`. [QM9 archive](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip) · [Exclusion list](https://ndownloader.figshare.com/files/3195404)

The preparation command applies the CFM seed-42 partition and writes the retained graphs and canonical reference SMILES for each split. You can also point the replay at an existing prepared directory.

## Camera-ready replay

Set `RUN` to the directory containing the four archived graph checkpoints below and `QM9_DATA` to the prepared CFM directory.

| Flag | Path relative to the run archive | NFE |
| --- | --- | --- |
| `--efm-16000` | `qm9-bfmlm-rollout140000-16000/checkpoints/last.ckpt` | 1 |
| `--efm-14000` | `qm9-bfmlm-rollout140000-intermediate-snapshots/step014000.ckpt` | 2 |
| `--prefix-student` | `qm9-student-step140000-adams-bashforth-targets/student.pt` | 4, 10 |
| `--eflow` | `qm9-teacher-rollout-140000/checkpoints/last.ckpt` | 4, 10, 50, 100 |

```bash
python -m scripts.replay_qm9 --data-root "$QM9_DATA" \
  --efm-16000 "$RUN/qm9-bfmlm-rollout140000-16000/checkpoints/last.ckpt" \
  --efm-14000 "$RUN/qm9-bfmlm-rollout140000-intermediate-snapshots/step014000.ckpt" \
  --prefix-student "$RUN/qm9-student-step140000-adams-bashforth-targets/student.pt" \
  --eflow "$RUN/qm9-teacher-rollout-140000/checkpoints/last.ckpt"
```

The script checks measured NFE and writes one JSON file per seed and budget plus `summary.json` under `outputs/qm9-camera-ready/`. It uses 10,000 attempts per seed and a sampling batch size of 128. The 1-, 2-, 4-, and 10-call rows average seeds 2091 and 2113. The 50- and 100-call rows use seed 2091. Select a subset with `--steps`. A smoke run can use `--samples 16 --batch 16 --device cpu`.

The replay uses the four bond classes saved in the CFM checkpoints (no bond, single, double, and triple). The one-call EFM reads from a size drawn from the training prior, with source time 0.1. The two-call EFM uses staged growth. At 4 and 10 NFE the student produces the growth prefix and the teacher runs the remaining calls. At 50 and 100 NFE the teacher uses its native arrival grid with Adams–Bashforth updates. The replay scores unrepaired argmax graphs and uses `cfm_fcd` for FCD on unique valid largest-fragment SMILES against the CFM validation split.

| Model | NFE | Valid (%) | Unique (%) | FCD |
| --- | ---: | ---: | ---: | ---: |
| EFM | 1 | 72.8 | 98.1 | 1.334 |
| EFM | 2 | 83.0 | 98.0 | 0.857 |
| EFlow | 4 | 89.5 | 97.8 | 0.495 |
| EFlow | 10 | 90.4 | 97.9 | 0.455 |
| EFlow | 50 | 97.3 | 97.1 | 0.329 |
| EFlow | 100 | 97.6 | 97.0 | 0.365 |

## Training entry points

Use `python -m graphs.train_eflow +experiment=post_insert algo.insert_end=0.5` for paired EFlow training. Use `python -m graphs.train_efm algo=efm` for the Lightning EFM student. Both accept Hydra overrides, including `data.data_root="$QM9_DATA" data.aromatic=false algo.num_edge_types=4` for the CFM graphs. Set `algo.teacher_path` to the frozen teacher for EFM training. To resume an archived run, pass its recorded Hydra overrides with local data, checkpoint, and output paths. Use `algo=eflow` in place of `algo=bflm_graph` and `algo=efm` in place of `algo=bfmlm_graph`. The replay accepts the original checkpoint files.

The distilled prefix used at 4 and 10 NFE is trained with the rollout distillation entry point. This command reproduces the archived continuation from the step-80,000 teacher's student.

```bash
python -m graphs.distill \
  --teacher "$RUN/qm9-teacher-rollout-140000/checkpoints/last.ckpt" \
  --init-student "$RUN/qm9-student-step80000/student.pt" \
  --data-root "$QM9_DATA" --out outputs/qm9-prefix-student \
  --teacher-append-growth --train-size-prior --teacher-native-arrivals \
  --teacher-native-arrival-solver adams-bashforth --teacher-steps 65 \
  --one-call-source-time .1 --teacher-samples 16384 --updates 6000 \
  --trajectory-cache outputs/qm9-prefix-student/teacher_trajectories.pt \
  --batch 128 --samples 64 --skip-fcd --reference-split val
```
