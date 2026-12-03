# DAIO Dataset

**200 Hz Underwater ROV Inertial, Propulsion & Depth Odometry Dataset, Models, and Benchmarks**

<p align="center">
  <a href="#1-installation">Installation</a> ·
  <a href="#2-dataset-overview">Dataset Overview</a> ·
  <a href="#3-train-a-velocity-model">Training</a> ·
  <a href="#4-evaluate-and-replay">Evaluation & Replay</a> ·
  <a href="#5-reproduce-paper-figures--metrics">Paper Results</a> ·
  <a href="#repository-structure">Repository Structure</a>
</p>

---

The **DAIO Dataset** provides synchronized 200 Hz sensor recordings, pretrained neural velocity models, ESKF odometry filters, baseline implementations (**DeepVL** and **AirIO**), and evaluation scripts for underwater remotely operated vehicle (ROV) inertial odometry. The release includes **55 processed CSV segments** from **54 recordings**, along with metadata, integrity checksums, and paper reproduction scripts.

## 1. Installation

Requires **Python 3.10+**. Clone the repository, install dependencies, and verify data integrity from the repository root:

```sh
git clone <repository-url>
cd DAIO-Dataset
python -m pip install -r requirements.txt
python verify_release.py
```

Run all commands below from the repository root. Pass `--device cpu` for CPU execution or `--device cuda` when using a CUDA-enabled PyTorch installation.

## 2. Dataset Overview

### Splits & Test Trajectories

| Split | Directory | Segments | Recordings |
| --- | --- | ---: | --- |
| **Train** | [`data/train/`](data/train/) | 49 | See `split == train` rows in [`data/index.csv`](data/index.csv) |
| **Validation** | [`data/val/`](data/val/) | 2 | `026_demo`, `027_demo` |
| **Test** | [`data/test/`](data/test/) | 4 | Numbered Tests 1–4 below |

| Test # | CSV Segment |
| :---: | --- |
| **Test 1** | [`data/test/025_demo__segment_001.csv`](data/test/025_demo__segment_001.csv) |
| **Test 2** | [`data/test/028_demo__segment_001.csv`](data/test/028_demo__segment_001.csv) |
| **Test 3** | [`data/test/029_demo__segment_001.csv`](data/test/029_demo__segment_001.csv) |
| **Test 4** | [`data/test/030_demo__segment_001.csv`](data/test/030_demo__segment_001.csv) |

Use [`data/index.csv`](data/index.csv) (referenced by [`config/dataset.yaml`](config/dataset.yaml)) to select segments by `split` or `test` number. Each row records the relative path under `data/`, source recording name, sample count, and SHA-256 digest. Source-row mappings and preprocessing logs are stored in [`data/metadata/`](data/metadata/).

### CSV Schema & Units (200 Hz)

| Column(s) | Description | Unit / Convention |
| --- | --- | --- |
| `sample_time_s` | Elapsed sample timestamp | seconds (200 Hz) |
| `acc_x`, `acc_y`, `acc_z` | 3-axis linear acceleration | m/s² |
| `gyro_x`, `gyro_y`, `gyro_z` | 3-axis angular velocity | rad/s |
| `roll`, `pitch`, `yaw` | Onboard IMU attitude | rad |
| `pressure` | Depth measurement | m |
| `int_rpm_1` … `int_rpm_8` | Signed thruster RPM feedback (8 thrusters) | signed RPM |
| `throttle_1` … `throttle_8` | Signed thruster throttle commands | signed normalized |
| `battery_voltage` | Pack voltage | V |
| `tag_x_m`, `tag_y_m`, `tag_yaw_rad` | AprilTag offline reference pose (labels & scoring) | m, m, rad |

> [!TIP]
> Fit input normalization exclusively on the training split and select checkpoints using the validation split. Use `tag_x_m`, `tag_y_m`, and `tag_yaw_rad` only for offline training labels and test evaluation.

## 3. Train a Velocity Model

Validate the dataset configuration, then train with any of the four ablation configs in [`config/training/`](config/training/):

```sh
python src/main_learning.py validate --config config/training/horizontal_rpm.yaml
python src/main_learning.py train --config config/training/horizontal_rpm.yaml --seed 42
```

| Configuration | Network Inputs |
| --- | --- |
| `horizontal_rpm.yaml` | Horizontal IMU, signed thruster RPM, and depth |
| `full_imu_rpm.yaml` | 6-axis IMU, signed thruster RPM, and depth |
| `horizontal_command.yaml` | Horizontal IMU, thruster throttle commands, and depth |
| `no_rpm.yaml` | Horizontal IMU and depth (no propulsion branch) |

Training writes frozen configs, checkpoints, and validation logs to `outputs/runs/<experiment>/<run>/`. To resume an interrupted run:

```sh
python src/main_learning.py resume --run-dir <RUN_DIRECTORY>
```

### Training Baselines (DeepVL & AirIO)

- **DeepVL:**
  ```sh
  python src/baselines/deepvl/train.py
  ```
- **AirIO (using the released AirIMU weights):**
  ```sh
  python src/baselines/train_airio.py
  ```
- **AirIMU + AirIO from scratch:** run `python src/baselines/airio_3d/prepare.py`, then `python src/baselines/airio_3d/train.py airimu`, and pass the resulting AirIMU checkpoint to `train_airio.py --airimu <CHECKPOINT>`.

## 4. Evaluate and Replay

### Network Velocity Evaluation

Evaluate a velocity network on Test 1 (adjust `--test 1..4` or pass `--checkpoint <RUN_DIRECTORY>/best.pt` with the matching config):

```sh
python src/main_learning.py evaluate --config config/training/horizontal_rpm.yaml --test 1 --device cpu
```

Predictions are written to `outputs/network/`.

### ESKF Odometry Filter Replay

Run any odometry method on Test 1–4. All methods use the first 8 seconds for warm-up and begin scoring after a single alignment at `t = 8.0 s`:

```sh
python src/main_filter.py --method daio --test 1 --device cpu
python src/main_filter.py --method no_rpm --test 1 --device cpu
python src/main_filter.py --method deepvl --test 1 --device cpu
python src/main_filter.py --method airio --test 1 --device cpu
```

Filter outputs (reference and estimated XY position, XY velocity, and yaw) are saved to `outputs/<method>_test<number>.csv` (override with `--output`).

### Released Checkpoints

All 8 pretrained checkpoints and their training scopes are indexed in [`models/index.csv`](models/index.csv):

| Checkpoint | Training Scope | Typical Usage |
| --- | --- | --- |
| `models/daio/horizontal_rpm.pt` | Public split (49 train / 2 val) | Default `--method daio` replay & public-split benchmark |
| `models/daio/full_imu_rpm.pt` | Public split (49 train / 2 val) | 6-axis IMU + RPM ablation |
| `models/daio/horizontal_command.pt` | Public split (49 train / 2 val) | Throttle-command ablation |
| `models/paper/daio.pt` | Paper joint training (125 train / 4 val) | Reproducing the paper's DAIO odometry trajectory |
| `models/paper/no_rpm.pt` | Paper joint training (125 train / 4 val) | Default `--method no_rpm` (paper ablation) |
| `models/deepvl/ensemble.pt` | Public split (49 train / 2 val) | Default `--method deepvl` replay |
| `models/airio/airimu.pt`, `airio.pt` | Public split (49 train / 2 val) | Default `--method airio` replay |

To reproduce the paper's DAIO trajectory directly with its joint-training checkpoint:

```sh
python src/main_filter.py --method daio --test 1 --device cpu --checkpoint models/paper/daio.pt --output outputs/paper_daio_test1.csv
```

To compare DAIO and no-RPM strictly on the public training split, train `config/training/no_rpm.yaml` and pass its checkpoint via `--checkpoint`.

## 5. Reproduce Paper Figures & Metrics

Regenerate the velocity curves and error boxplots for Tests 1–4 from the archived trajectories in [`results/odometry/`](results/odometry/):

```sh
python results/odometry/plot_odometry.py
```

Generated figures are saved under `outputs/odometry_figures/`. Full per-test metrics are archived in [`results/odometry/odometry_metrics_updated.csv`](results/odometry/odometry_metrics_updated.csv):

| Method | Mean XY Velocity RMSE (m/s) | Mean XY Position RMSE (m) | Mean 5 s Rel. Disp. RMSE (m) | Mean Yaw RMSE (rad) |
| --- | :---: | :---: | :---: | :---: |
| **DAIO** | `0.058` | **`0.344`** | **`0.194`** | `0.044` |
| **DAIO (no RPM)** | `0.070` | `0.920` | `0.260` | **`0.034`** |
| **DeepVL** | `0.059` | `0.475` | `0.260` | `0.323` |
| **AirIO** | `0.109` | `1.714` | `0.509` | `0.199` |

*(Mean values across Tests 1–4 under the `full_scoring` scope from `odometry_metrics_updated.csv`.)*

## Repository Structure

```text
DAIO-Dataset/
├── config/            # Dataset index, training ablation configs, and filter parameters
├── data/              # 55 processed 200 Hz CSV segments (train/val/test) + metadata
├── models/            # 8 pretrained checkpoints (DAIO, paper, DeepVL, AirIO) + index.csv
├── results/odometry/  # Archived test trajectories, metrics CSV, and figure plotting script
├── src/               # Velocity learning, ESKF odometry, and DeepVL/AirIO baselines
├── tests/             # Unit and integration tests (pytest)
├── verify_release.py  # Standard-library integrity and SHA-256 verification script
└── SHA256SUMS         # Checksums for all release files
```

## Citation

> **Paper:** *Under double-blind review (citation details will be added upon publication).*

## License

- **Repository software:** [MIT License](LICENSE)
- **Dataset, pretrained weights & third-party components:** See [LICENSE_STATUS.md](LICENSE_STATUS.md) and [THIRD_PARTY.md](THIRD_PARTY.md)
