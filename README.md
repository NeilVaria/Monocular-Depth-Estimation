# Monocular Depth Estimation
### _Learning to predict distance from a single image with ensemble learning and knowledge distillation_

## Table of Contents

- [Introduction](#introduction)
- [Data Pre-processing](#data-pre-processing)
- [Teacher Models](#teacher-models)
- [Knowledge Distillation](#knowledge-distillation)
  - [Learning from a Single Teacher](#learning-from-a-single-teacher)
  - [Combining Teachers with FusionNet](#combining-teachers-with-fusionnet)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Running the Project](#running-the-project)
  - [GPU Setup](#gpu-setup)
  - [Preparing KITTI](#preparing-kitti)
  - [Generating Teacher Predictions](#generating-teacher-predictions)
  - [Training FusionNet](#training-fusionnet)
  - [Training and Evaluating a Student](#training-and-evaluating-a-student)

## Introduction

How far away is the van on the right? From a single photograph, we can tell that it is closer than the trees at the end of the road. Estimating the distance to each of them in metres is harder.

![A KITTI street scene alongside depth maps from FusionNet, U-Net, ResNet-50 and MobileNetV3](docs/figures/student-depth-maps.jpg)

*The same street seen by four models. Dark purple marks nearby objects and yellow marks the most distant parts of the scene.*

I completed this project for my final-year BSc Computer Science & Artificial Intelligence dissertation at **Loughborough University** (COC257, 2025). I wanted to find out how much of the accuracy of three large depth estimation models a single, faster model could retain.

I trained [FusionNet](depth_kd/fusion.py) to combine their predictions and used its depth maps to teach three smaller models. At inference time, each student needs only an RGB image. On the KITTI Eigen test split, **ResNet-50 achieved the lowest student error** at 4.46 m RMSE. **MobileNetV3 was the fastest student** at 10.72 ms per image.

## Data Pre-processing

The [KITTI dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php) pairs street scenes with laser scans. Projecting the LiDAR points into the camera image gives us measured distances at a subset of pixels. The gaps matter. A pixel with no measurement should contribute nothing to the training error.

- **Training** used roughly 40,000 images from the `eigen_zhou` split. The [student loader](depth_kd/data/kitti.py) resizes RGB images to 364 × 1,242 pixels (height × width) and normalises each colour channel using ImageNet statistics.
- **Fusion** uses [16-bit depth maps](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction). The [ensemble loader](depth_kd/data/ensemble.py) divides pixel values by 256 to recover metres, masks missing measurements and matches each frame to its camera.
- **Evaluation** used the 697 images in the Eigen test split. The [split definitions](https://github.com/nianticlabs/monodepth2/tree/master/splits) determine the order of the images and their depth maps.

## Teacher Models

The three teachers often agree on the outline of a car or building while assigning it quite different distances. Look at the colour bars in the first row. ZoeDepth places the scene within a much narrower range than the other two models.

![Three KITTI scenes with predictions from Depth Anything V2, Depth Pro and ZoeDepth, each with its own depth scale](docs/figures/teacher-depth-maps.jpg)

To separate errors in scale from errors in scene structure, I evaluated the raw predictions and then repeated the comparison after matching the median predicted depth of each image to the median measured depth.

| Teacher | Raw RMSE (m) ↓ | Median-scaled RMSE (m) ↓ | Time (ms/image) ↓ |
| --- | ---: | ---: | ---: |
| [Depth Anything V2](depth_kd/teachers/depth_anything.py) | **5.0918** | 4.8815 | **40.72** |
| [Depth Pro](depth_kd/teachers/depth_pro.py) | 10.4240 | **4.0617** | 418.33 |
| [ZoeDepth](depth_kd/teachers/zoe_depth.py) | 15.8452 | 6.0229 | 221.20 |

Depth Pro moved from second to first after scaling. That adjustment requires measured depths for each test image. Depth Anything V2 had the best raw predictions and ran fastest, so I chose it for the first distillation experiments.

## Knowledge Distillation

### Learning from a Single Teacher

Can a ResNet-50 student learn more from a teacher than its final depth map? I compared three ways of supervising the student.

| Training signal | What the student tries to match |
| --- | --- |
| [Output loss](scripts/students/train_baseline.py) | The predicted distance at each pixel, using mean absolute error |
| [Feature loss](scripts/students/train_features.py) | Intermediate spatial patterns in the teacher's feature maps |
| [Gram matrix loss](scripts/students/train.py) | The relationships between channels in those feature maps |

![How the teacher and student outputs, adapted features and normalised Gram matrices enter the three loss terms](docs/figures/distillation-losses.png)

The student learned some of the scene structure but struggled with distances in metres. Adding a decoder to the ResNet-50 encoder improved scale-invariant log error from 22.53 to 21.63, while RMSE stayed close to **19.46 m**. That led to a second question. Would a teacher trained to match the LiDAR measurements give the student better targets?

### Combining Teachers with FusionNet

1. [Calibrate each teacher](scripts/fusion/calibrate.py) by fitting one scale and one offset to its predictions over the available training LiDAR points.
2. [Train FusionNet](scripts/fusion/train.py) to assign a weight to each teacher at each pixel. The weights sum to one. A second output learns a correction to the weighted depth. Training combines absolute error, scale-invariant log error and a smoothness penalty.
3. [Save the fused maps](scripts/fusion/infer.py) in training split order. Each student learns from these dense depth targets and the intermediate features of Depth Anything V2. Saving them once means we can reuse them across experiments.

## Results

The table shows the dissertation results on the **KITTI Eigen test split**. AbsRel measures absolute error relative to the measured distance. RMSE is the root mean squared error in metres. SILog measures how well the predicted depth structure matches the scene after accounting for scale. Lower errors and times are better. The δ₁ column gives the percentage of valid pixels where the ratio between predicted and measured depth, in either direction, is below 1.25.

| Model | AbsRel ↓ | RMSE (m) ↓ | SILog ↓ | δ₁ ↑ | Time (ms/image) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| FusionNet with all three teachers | 0.1053 | 3.7205 | 14.8920 | 89.55% | 685.25 |
| [ResNet-50](depth_kd/students/resnet50.py) | **0.1214** | **4.4567** | **18.6879** | **84.57%** | 16.52 |
| [U-Net](depth_kd/students/unet.py) | 0.1226 | 4.5022 | 18.9079 | 84.19% | 14.91 |
| [MobileNetV3](depth_kd/students/mobilenet_v3.py) | 0.1323 | 4.7828 | 19.8810 | 82.35% | **10.72** |

The best student values are in bold. U-Net came within 0.05 m of ResNet-50's RMSE and saved 1.61 ms per frame. The full ensemble took **about 64 times as long** as MobileNetV3 per image. The fusion network itself took 5.00 ms, with the other 680.25 ms spent running the three teachers.

![Threshold accuracy against time per image on a reversed logarithmic axis, with faster models to the right](docs/figures/accuracy-vs-inference-time.png)

The teacher points in the plot use median scaling. The original timings measured model forward passes on an **NVIDIA RTX 3090 (24 GB)** after warm-up. They exclude image loading. Performance on other hardware and in scenes outside KITTI remains an open question.

*Source – Neil Varia, **Monocular Depth Estimation Using Artificial Intelligence Learning Techniques**, Loughborough University, 2025. Chapters 3–4, Tables 1–8, Figures 11, 24, 28 and 29, and Appendix A.*

## Repository Structure

If you're following a code listing in the dissertation, the [guide to the original filenames](docs/dissertation-code.md) maps each script to its current location and explains how to load older checkpoints.

| Location | Contents |
| --- | --- |
| [depth_kd/data/](depth_kd/data/) | KITTI training, fusion and test datasets |
| [depth_kd/teachers/](depth_kd/teachers/), [depth_kd/fusion.py](depth_kd/fusion.py), [depth_kd/students/](depth_kd/students/) | Teacher wrappers, FusionNet and student architectures |
| [scripts/data/](scripts/data/) and [scripts/teachers/](scripts/teachers/) | Ground truth preparation, teacher inference and HDF5 packing |
| [scripts/fusion/](scripts/fusion/) and [scripts/students/](scripts/students/) | Calibration, training and fused target generation |
| [scripts/evaluation/](scripts/evaluation/), [scripts/tuning/](scripts/tuning/) and [scripts/visualization/](scripts/visualization/) | Metrics, timing, Optuna studies and inspection tools |
| [experiments/reference/](experiments/reference/) | Original calibration tensors and a historical list of missing KITTI frames |
| [docs/figures/](docs/figures/) and [tests/](tests/) | Original dissertation figures and small offline tests |

## Running the Project

The repository contains the experiment code and calibration values. KITTI, generated targets and trained student and fusion checkpoints are separate. The commands below describe a new run. Use a fresh output location for each experiment to avoid replacing existing results.

### GPU Setup

Run these commands in PowerShell using Python 3.12. The [PyTorch CUDA 12.8 build](https://pytorch.org/get-started/previous-versions/#v271) supports the RTX 5070 Ti. Use a compatible NVIDIA driver.

```powershell
git clone https://github.com/NeilVaria/depth_kd_al.git
cd depth_kd_al
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m scripts.check_gpu
python -m unittest discover -s tests -v
```

The GPU check runs a mixed-precision forward and backward pass through FusionNet. The tests use small generated inputs and require no pretrained weights. If PowerShell blocks activation, replace `python` in subsequent commands with `.\.venv\Scripts\python.exe`.

Start with the default batch size of one for teacher generation and two for training on a 16 GB GPU. Reduce `--bs` for FusionNet or `--batch_size` for students if memory runs low. The main training scripts enable `torch.compile` only when you pass `--compile`. Run all commands from the repository root.

### Preparing KITTI

Clone [Monodepth2](https://github.com/nianticlabs/monodepth2) into the directory named `monodepth` for its split lists and LiDAR projection code.

```powershell
git clone https://github.com/nianticlabs/monodepth2.git monodepth
New-Item -ItemType Directory -Force -Path outputs
```

Download the [synchronised and rectified KITTI drives](https://www.cvlibs.net/datasets/kitti/raw_data.php), calibration files and [annotated depth maps](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction). Convert the colour frames to JPEG, retaining the ten-digit filenames. Organise the annotated PNGs by camera and drive. The layout for one frame is shown below.

```text
data/kitti/
├── 2011_09_26/
│   ├── calib_cam_to_cam.txt
│   ├── calib_velo_to_cam.txt
│   └── 2011_09_26_drive_0032_sync/
│       ├── image_02/data/0000000385.jpg
│       ├── image_03/data/0000000385.jpg
│       └── velodyne_points/data/0000000385.bin
└── ground_truths/
    ├── image_02/2011_09_26_drive_0032_sync/0000000385.png
    └── image_03/2011_09_26_drive_0032_sync/0000000385.png
```

Check which training and validation frames need LiDAR projection. The original `missing_entries.txt` describes my local copy of KITTI. Generate your own list.

```powershell
python -m scripts.data.verify_ground_truths --gt_root data/kitti/ground_truths --out_list outputs/missing_entries.txt
```

If the check reports missing frames, run the following command and repeat the check. If your copy of [Monodepth2's projection code](https://github.com/nianticlabs/monodepth2/blob/master/kitti_utils.py) uses `.astype(np.int)`, replace those exact calls with `.astype(int)` for modern NumPy.

```powershell
python -m scripts.data.generate_ground_truths --raw_root data/kitti --gt_root data/kitti/ground_truths --missing_list outputs/missing_entries.txt
```

For student evaluation, export the Eigen test depths. This creates `monodepth/splits/eigen/gt_depths.npz` with one array per frame (`depth_00000`, `depth_00001`, …) in `test_files.txt` order. Skip this if you already have an archive in that format.

```powershell
python -m scripts.data.export_eigen --data_path data/kitti
```

### Generating Teacher Predictions

The wrappers download pretrained weights from Hugging Face on first use. Each teacher writes tensors under `depth/` and, where available, `features/`. Allow substantial disk space for the full split. Keep the default eight feature channels for Depth Anything V2.

```powershell
python -m scripts.teachers.zoe_depth --data_path data/kitti --output_dir outputs/zoe
python -m scripts.teachers.depth_pro --data_path data/kitti --output_dir outputs/pro
python -m scripts.teachers.depth_anything --data_path data/kitti --output_dir outputs/anything
python -m scripts.data.build_teacher_h5 --data_path data/kitti --pt_root outputs/anything --out_h5 outputs/anything.h5
```

### Training FusionNet

**Keep the teacher order fixed** across calibration, training and inference. The original `scales_shifts.pt` uses ZoeDepth, Depth Pro and Depth Anything V2 in that order. The two entries in `scales_shifts2.pt` match the last two teachers. The commands below fit fresh coefficients.

```powershell
python -m scripts.fusion.calibrate --data_path data/kitti --split eigen_zhou --teacher_dirs outputs/zoe outputs/pro outputs/anything --out outputs/calibration.pt
python -m scripts.fusion.train --data_path data/kitti --split eigen_zhou --teacher_dirs outputs/zoe outputs/pro outputs/anything --calib outputs/calibration.pt --ckpt outputs/fusion.ckpt --csv_out outputs/fusion.csv
python -m scripts.fusion.infer --data_path data/kitti --split eigen_zhou --teacher_dirs outputs/zoe outputs/pro outputs/anything --calib outputs/calibration.pt --ckpt outputs/fusion.ckpt --out_h5 outputs/fused.h5
```

The [fusion evaluation script](scripts/evaluation/fusion.py) samples 10% of the training list to inspect the saved maps. Use it as a diagnostic. The dissertation's results above refer to the separate Eigen test split.

### Training and Evaluating a Student

Choose `mobilenet_v3`, `resnet50` or `unet`. The trainer combines the `depth` dataset in `fused.h5` with the `features` group in `anything.h5`. Both archives must follow the same training list in the same order. Pass `--init_ckpt` to start from an existing student checkpoint.

```powershell
python -m scripts.students.train --model mobilenet_v3 --data_path data/kitti --depth_h5 outputs/fused.h5 --feature_h5 outputs/anything.h5
python -m scripts.evaluation.student --model mobilenet_v3 --data_path data/kitti --ckpt outputs/mobilenet_v3/mobilenet_v3_best.pth --out_dir outputs/mobilenet_v3/predictions --out_file outputs/mobilenet_v3/metrics.txt
python -m scripts.evaluation.benchmark --model mobilenet_v3 --data_path data/kitti --ckpt outputs/mobilenet_v3/mobilenet_v3_best.pth
```

Training saves the best checkpoint and a CSV loss history under `outputs/<model>/`. Evaluation computes depth errors on valid pixels and saves colourised JPEGs. The benchmark preloads RGB frames, warms up the model and synchronises the GPU around each forward pass.

For the earlier single-teacher experiments, use `python -m scripts.students.train_baseline --help` or `python -m scripts.students.train_features --help`. Both accept `--depth_dir outputs/anything`.
