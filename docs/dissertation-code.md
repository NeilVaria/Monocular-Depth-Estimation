# Finding the dissertation code

The dissertation uses the filenames from the [original project](https://github.com/NeilVaria/depth_kd_al/tree/aa161f7ad9171a4cc562380627ec4234546ef2fd). This guide maps those names to the current layout. Run the commands from the repository root with `python -m`, for example `python -m scripts.fusion.train --help`.

## Data and model definitions

| Original file | Current file |
| --- | --- |
| `datasets/kitti.py` | [Training images and distillation targets](../depth_kd/data/kitti.py) |
| `datasets/kitti_ensemble_pt.py` | [Teacher maps and LiDAR ground truths](../depth_kd/data/ensemble.py) |
| `models/depth_anything.py` | [Depth Anything V2](../depth_kd/teachers/depth_anything.py) |
| `models/depth_pro.py` | [Depth Pro](../depth_kd/teachers/depth_pro.py) |
| `models/zoe_depth.py` | [ZoeDepth](../depth_kd/teachers/zoe_depth.py) |
| `models/fusionNet.py` | [FusionNet](../depth_kd/fusion.py) |
| `models/student.py` | [ResNet-50 baseline](../depth_kd/students/baseline.py) |
| `models/student_wf.py` | [ResNet-50 with feature adapters and decoder](../depth_kd/students/resnet50.py) |
| `models/student_mobile_net_v3.py` | [MobileNetV3](../depth_kd/students/mobilenet_v3.py) |
| `models/student_U_Net.py` | [U-Net](../depth_kd/students/unet.py) |

## Experiment commands

| Original script | Module and model selection |
| --- | --- |
| `utils/verify_ground_truths.py` | `scripts.data.verify_ground_truths` |
| `utils/gen_gt.py` | `scripts.data.generate_ground_truths` |
| `utils/build_teacher_h5.py` | `scripts.data.build_teacher_h5` |
| `scripts/generate_teacher_depth_anything.py` | `scripts.teachers.depth_anything` |
| `scripts/generate_teacher_depth_pro.py` | `scripts.teachers.depth_pro` |
| `scripts/generate_teacher_zoe_depth.py` | `scripts.teachers.zoe_depth` |
| `utils/teacher_scaler.py` | `scripts.fusion.calibrate` |
| `scripts/train_fusion.py` | `scripts.fusion.train` |
| `scripts/infer_fusion.py` | `scripts.fusion.infer` |
| `scripts/eval_fusion.py` | `scripts.evaluation.fusion` |
| `scripts/train_student_kd.py` | `scripts.students.train_baseline` |
| `scripts/train_student_kd_wf.py` | `scripts.students.train_features` |
| `scripts/train_student_kd_wf_gm.py` | `scripts.students.train --model resnet50` |
| `scripts/train_student_kd_mobile_net.py` | `scripts.students.train --model mobilenet_v3` |
| `scripts/train_student_kd_unet.py` | `scripts.students.train --model unet` |
| `scripts/evaluate_kd.py` | `scripts.evaluation.student --model resnet50` |
| `scripts/measure_infer_time.py` | `scripts.evaluation.benchmark --model mobilenet_v3` |
| `scripts/hyperparam_tuning.py` | `scripts.tuning.baseline` |
| `scripts/hyperparam_tuning_wf.py` | `scripts.tuning.features` |
| `scripts/lr_finder.py` | `scripts.tuning.lr_finder` |
| `utils/diag_gen.py` | `scripts.visualization.network_diagram` |
| `utils/view_fused.py` | `scripts.visualization.view_fused` |
| `utils/view_pt.py` | `scripts.visualization.view_pt` |

## Reusing previous runs

- The original calibration files and missing-frame list moved from `utils/` to [experiments/reference/](../experiments/reference/). Keep the same teacher order when applying saved scales and offsets.
- Older MobileNetV3 and U-Net runs also used the filename `student_resnet50_best_gram.pth`. Select the architecture you actually trained with `--model` when loading these weights. The [student loader](../depth_kd/students/__init__.py) accepts state dictionaries with or without the `_orig_mod.` prefix added by compilation.
- The original ResNet-50 composite-loss experiment loaded `trained_models/student_resnet50_best_gram_ed.pth` before training. To repeat that initialisation, supply `--init_ckpt trained_models/student_resnet50_best_gram_ed.pth`. Without it, the trainer starts with an ImageNet encoder. The ResNet-50 trainer sets the output bias to 30 m in both cases.
- The shared trainer accepts either `--depth_dir` or `--depth_h5` for depth and either `--feature_dir` or `--feature_h5` for features. The older `--depth_h5_dir` and `--feature_h5_dir` spellings also work. Use a new `--out_dir` to keep existing checkpoints and logs.
- The [current defaults](../README.md#gpu-setup) target a 16 GB GPU. Batch sizes, compilation, camera matching and the handling of skipped optimiser steps differ from the original scripts. The tables in the README record the submitted dissertation experiments.
