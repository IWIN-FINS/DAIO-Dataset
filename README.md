# DAIO Dataset

Sensor recordings, pretrained velocity models and odometry results for an underwater remotely operated vehicle (ROV). The repository includes 55 processed CSV segments from 54 recordings, sampled at 200 Hz.

## 1. Install

Use Python 3.10. Run the following commands from a terminal.

```sh
git clone https://github.com/IWIN-FINS/DAIO-Dataset.git
cd DAIO-Dataset
python -m pip install -r requirements.txt
python verify_release.py
```

Run the remaining commands from the repository root. Use `--device cpu` for CPU evaluation or `--device cuda` with a CUDA-enabled PyTorch installation.

## 2. Read the data

| Split | Directory | Segments | Recordings |
|---|---|---:|---|
| Training | [data/train/](data/train/) | 49 | See the training rows in the index |
| Validation | [data/val/](data/val/) | 2 | `026_demo`, `027_demo` |
| Test | [data/test/](data/test/) | 4 | See the numbered trajectories below |

| Test | CSV |
|---|---|
| 1 | [025_demo__segment_001.csv](data/test/025_demo__segment_001.csv) |
| 2 | [028_demo__segment_001.csv](data/test/028_demo__segment_001.csv) |
| 3 | [029_demo__segment_001.csv](data/test/029_demo__segment_001.csv) |
| 4 | [030_demo__segment_001.csv](data/test/030_demo__segment_001.csv) |

Use [data/index.csv](data/index.csv) to select files by `split` or `test`. Resolve its `file` column relative to `data/`. Each row includes the source recording, sample count and SHA256. The loaders use [config/dataset.yaml](config/dataset.yaml) to locate this index. Source-row mappings and preprocessing records are in [data/metadata/](data/metadata/).

Use `sample_time_s` for time, acceleration in m/s², angular velocity in rad/s and attitude in radians. The `pressure` column gives depth in meters. RPM and throttle commands are signed. Use AprilTag XY and yaw for offline labels and scoring. Fit normalization on the training split and select checkpoints on validation.

## 3. Train a velocity model

Validate the data, then train with one of the four configurations in [config/training/](config/training/).

```sh
python src/main_learning.py validate --config config/training/horizontal_rpm.yaml
python src/main_learning.py train --config config/training/horizontal_rpm.yaml --seed 42
```

| Configuration | Network inputs |
|---|---|
| `horizontal_rpm.yaml` | Horizontal IMU, RPM and depth |
| `full_imu_rpm.yaml` | Six-axis IMU, RPM and depth |
| `horizontal_command.yaml` | Horizontal IMU, thruster commands and depth |
| `no_rpm.yaml` | Horizontal IMU and depth |

Each run writes its frozen configuration, checkpoints and validation metrics to `outputs/runs/<experiment>/<run>/`. To resume, substitute the directory printed by the training command for `RUN_DIRECTORY`.

```sh
python src/main_learning.py resume --run-dir RUN_DIRECTORY
```

For DeepVL training, run `python src/baselines/deepvl/train.py`. For AirIO, run `python src/baselines/train_airio.py` with the released AirIMU weights. To train AirIMU first, run `python src/baselines/airio_3d/prepare.py` followed by `python src/baselines/airio_3d/train.py airimu` and pass the resulting checkpoint to the AirIO trainer using `--airimu`.

## 4. Evaluate and replay

Evaluate the released network on Test 1. Change `--test` to select another trajectory. To evaluate your own weights, add `--checkpoint RUN_DIRECTORY/best.pt` and use the matching configuration.

```sh
python src/main_learning.py evaluate --config config/training/horizontal_rpm.yaml --test 1 --device cpu
```

Run a filter on the same trajectory. Each method uses the first eight seconds for warm-up and begins scoring after a single alignment at eight seconds.

```sh
python src/main_filter.py --method daio --test 1 --device cpu
python src/main_filter.py --method no_rpm --test 1 --device cpu
python src/main_filter.py --method deepvl --test 1 --device cpu
python src/main_filter.py --method airio --test 1 --device cpu
```

The default DAIO weights were trained on the public training split. To reproduce the paper's DAIO trajectory, use its jointly trained checkpoint. The default no-RPM weights also come from joint training. To compare both models using only the public training split, train `no_rpm.yaml` and pass its checkpoint to the no-RPM replay. See [models/index.csv](models/index.csv) for each checkpoint's training scope and hashes.

```sh
python src/main_filter.py --method daio --test 1 --device cpu --checkpoint models/paper/daio.pt --output outputs/paper_daio_test1.csv
```

Network predictions are saved under `outputs/network/`. Filter replays write reference and estimated XY position, XY velocity and yaw to `outputs/<method>_test<number>.csv`. Use `--output` to keep separate files when comparing checkpoints.

## 5. Plot the paper results

Recreate the figures for Tests 1–4 from the archived trajectories in [results/odometry/](results/odometry/).

```sh
python results/odometry/plot_odometry.py
```

Read the figures in `outputs/odometry_figures/`. The archived per-test metrics are in [odometry_metrics_updated.csv](results/odometry/odometry_metrics_updated.csv).

## Licenses

See [LICENSE](LICENSE), [asset reuse terms](LICENSE_STATUS.md) and [third-party notices](THIRD_PARTY.md).
