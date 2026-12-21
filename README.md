# Monocular Depth Estimation
### _Predicting distance from a single image with ensemble learning and knowledge distillation_

**Neil Varia** · BSc Computer Science & Artificial Intelligence · Loughborough University · 2025

How far away is the van on the right? A single photograph tells us that the van is closer than the trees at the end of the road. Can a neural network also tell us how far away each one is in metres?

![A KITTI street scene alongside depth maps from FusionNet, U-Net, ResNet-50 and MobileNetV3](docs/figures/student-depth-maps.jpg)

*Figure 28 from my dissertation. Dark purple marks nearby objects and yellow marks the most distant parts of the scene. Compare the outlines of the parked vehicles in each prediction.*

For my final-year dissertation, I trained smaller networks, called **students**, to copy the predictions of larger **teacher models**. On the KITTI Eigen test split, the ResNet-50 student’s root mean squared error fell from **19.46 m to 4.46 m** when I switched from one teacher to a LiDAR-supervised ensemble. The fastest student, MobileNetV3, predicted depth in **10.72 ms per image** on an RTX 3090.

[Jump to the results](#results) · [All 14 evaluations as CSV](docs/dissertation-results.csv) · [Run the project](#running-the-project)

## Table of Contents

- [Introduction](#introduction)
- [Data Pre-processing](#data-pre-processing)
- [Model Architectures](#model-architectures)
  - [Teacher Models](#teacher-models)
  - [Combining Teachers with FusionNet](#combining-teachers-with-fusionnet)
  - [Student Models](#student-models)
- [Knowledge Distillation](#knowledge-distillation)
  - [Learning from a Single Teacher](#learning-from-a-single-teacher)
  - [Learning from Fused Depth Maps](#learning-from-fused-depth-maps)
- [Training and Hyperparameter Tuning](#training-and-hyperparameter-tuning)
- [Evaluation](#evaluation)
- [Results](#results)
  - [Teacher Accuracy and Scale](#teacher-accuracy-and-scale)
  - [Ablation Study](#ablation-study)
  - [FusionNet and Student Results](#fusionnet-and-student-results)
  - [Inference Speed](#inference-speed)
- [Limitations and Future Work](#limitations-and-future-work)
- [Repository Structure](#repository-structure)
- [Running the Project](#running-the-project)
  - [GPU Setup](#gpu-setup)
  - [Preparing KITTI](#preparing-kitti)
  - [Generating Teacher Predictions](#generating-teacher-predictions)
  - [Training FusionNet](#training-fusionnet)
  - [Training and Evaluating a Student](#training-and-evaluating-a-student)
  - [Inspecting Predictions](#inspecting-predictions)

## Introduction

The three teachers made different mistakes. Could a student learn to estimate distances more accurately by combining what they got right?

In the first experiment, a ResNet-50 student learned the outlines of cars and buildings from Depth Anything V2. Adding a decoder made the cars much easier to recognise, yet the distance error barely changed. A sharp depth map can still put a car at the wrong distance.

I then trained [FusionNet](depth_kd/fusion.py) to combine three teachers using distances measured by LiDAR. I saved its predictions and used them as targets for the students. This is **offline knowledge distillation**. The expensive models run during data preparation, and a trained student can predict depth on its own.

![Three teachers produce maps for FusionNet. The student learns from fused maps and Depth Anything V2 features. At inference it takes only a new RGB frame.](docs/figures/depth-pipeline.svg)

[View the original experiment flowchart from the dissertation (Figure 1)](docs/figures/dissertation-pipeline.png)

## Data Pre-processing

The [KITTI dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php) pairs street scenes with laser scans. Projecting LiDAR points into the camera image gives measured distances at a subset of pixels. The student ultimately needs to predict a distance at **every** pixel, including the gaps between measurements.

| Stage | Data | How I used it |
| --- | --- | --- |
| Training | Roughly 40,000 images from `eigen_zhou` | Generate teacher predictions, calibrate the teachers and train FusionNet and the students |
| Validation | A held-out portion of the training list | Select checkpoints and stop training when validation loss stops improving |
| Final evaluation | 697 images from the Eigen test split | Compare predictions against measured depths at valid pixels |

The [Monodepth2 split files](https://github.com/nianticlabs/monodepth2/tree/master/splits) specify a drive, frame number and camera side for each image. Preserving this order is essential because the HDF5 archives store predictions by row number.

- **RGB images.** The [student loader](depth_kd/data/kitti.py) resizes each frame to 364 × 1,242 pixels (height × width), scales intensities to 0–1 and normalises each channel with ImageNet statistics. The teacher wrappers handle their own image processing.
- **Measured depth.** The [ensemble loader](depth_kd/data/ensemble.py) divides [16-bit KITTI depth values](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction) by 256 to recover metres. A value of 2,560 represents 10 m. Zero marks a missing measurement. I [checked for missing frames](scripts/data/verify_ground_truths.py) and [projected the raw Velodyne scans](scripts/data/generate_ground_truths.py) where necessary.
- **Alignment.** The loader uses bilinear interpolation for dense teacher predictions and nearest-neighbour interpolation for measured depths and their validity masks. This keeps a missing measurement from being blended into a neighbouring distance.
- **Storage.** Teachers save per-frame `.pt` files. [Packing them into HDF5](scripts/data/build_teacher_h5.py) lets each data loader worker open the archive on first use and read just the rows it needs.

## Model Architectures

### Teacher Models

I used three pretrained models with different predictions of the same scene. In the top row below, all three pick out the parked car on the left. Now compare the colour bars. ZoeDepth places the scene within a much narrower range of distances.

![Three KITTI scenes with predictions from Depth Anything V2, Depth Pro and ZoeDepth, each with its own depth scale](docs/figures/teacher-depth-maps.jpg)

*Figure 24. Each column has its own colour scale. Matching colours across two columns can represent very different distances.*

| Teacher | Checkpoint used by the generator | Role in the project |
| --- | --- | --- |
| [Depth Anything V2](depth_kd/teachers/depth_anything.py) | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf` | Direct distillation baseline, feature targets and one input to FusionNet |
| [Depth Pro](depth_kd/teachers/depth_pro.py) | `apple/DepthPro-hf` | A second depth map with sharp object boundaries |
| [ZoeDepth](depth_kd/teachers/zoe_depth.py) | `Intel/zoedepth-nyu-kitti` | A third estimate with a different depth range |

### Combining Teachers with FusionNet

How should the model combine three estimates when one teacher puts an object at 10 m and another puts it at 30 m? I first aligned their scales. I then let the network learn how much weight to give each teacher at each pixel.

#### 1. Calibrate each teacher

The [calibration script](scripts/fusion/calibrate.py) fits a straight line to each teacher's predictions at valid training LiDAR points. It solves a regularised least-squares problem for one scale and one offset per teacher. These coefficients stay fixed across images.

| Teacher in input order | Scale | Offset (m) | Calibrated depth for a 10 m prediction |
| --- | ---: | ---: | ---: |
| ZoeDepth | 1.000000 | 0.000000 | 10.00 m |
| Depth Pro | 0.671996 | 0.309035 | 7.03 m |
| Depth Anything V2 | 0.951902 | 0.216337 | 9.74 m |

*Table 5. The last column illustrates the calculation `scale × prediction + offset` using the [saved coefficients](experiments/reference/scales_shifts.pt). The ZoeDepth coefficients leave its input unchanged.*

#### 2. Learn a weight and a correction

<p align="center">
  <img src="docs/figures/fusionnet.png" width="560" alt="FusionNet splits shared features into a gating head and a residual head. It weights the calibrated maps and adds the residual to produce a single depth map.">
</p>

*Figure 10. The left branch chooses how to combine the predictions. The right branch predicts a correction.*

[FusionNet](depth_kd/fusion.py) stacks the three calibrated maps as channels. Two 3 × 3 convolutions with ReLU produce 64 shared feature channels at the original spatial resolution. Two heads then use those features.

- The **gating head** produces three scores at each pixel. A softmax converts them to positive weights that sum to one.
- The **residual head** predicts a single correction in metres. This lets the output fall outside the range of the three estimates when all teachers make a similar mistake.

For example, suppose the calibrated depths at one pixel are 8, 10 and 14 m. Weights of 0.2, 0.5 and 0.3 give a weighted depth of 10.8 m. A residual of −0.8 m brings the final prediction to **10 m**.

#### 3. Train against LiDAR

The [fusion training loop](scripts/fusion/train.py) combines three losses. The first two use only pixels where LiDAR measured a distance. The third uses the whole prediction.

| Loss | What it penalises | Default weight |
| --- | --- | ---: |
| Masked L1 | Absolute distance errors in metres | 1.0 |
| Scale-invariant log loss | Variation in the difference between predicted and measured log depth | 0.5 |
| Smoothness | Large horizontal and vertical changes between adjacent depth predictions | 0.1 |

<details>
<summary>See one RGB frame, all three teacher predictions and the fused map (Figure 27)</summary>

![A road scene, the three teachers' depth maps and the fused prediction with separate colour scales](docs/figures/fusion-comparison.jpg)

Follow the road sign on the left and the car in the centre. The teachers pick out similar features while assigning different distances to the background.

</details>

### Student Models

My [baseline](depth_kd/students/baseline.py) removes the classification layer from ResNet-50. A 1 × 1 convolution reduces the final encoder features to one depth channel. Bilinear interpolation then enlarges that coarse map to the input resolution.

The three students below use decoders. A decoder brings spatial detail back into the depth map by combining deep features with earlier, higher-resolution features through skip connections.

| Student | Encoder | Decoder | Parameters |
| --- | --- | --- | ---: |
| [ResNet-50](depth_kd/students/resnet50.py) | Four residual stages, 256 to 2,048 channels | Three upsampling blocks with skip connections | 61.00 M |
| [U-Net](depth_kd/students/unet.py) | ResNeXt-50 32×4d | U-Net decoder with a single-channel depth head | 32.01 M |
| [MobileNetV3](depth_kd/students/mobilenet_v3.py) | MobileNetV3-Large, blocks 2, 4, 7 and 15 | Same decoder design as the ResNet-50 student | 17.33 M |

Parameter counts include all weights and biases in the current PyTorch models, including the feature adapters. The three-input FusionNet has **75,780 parameters**, but it needs the three teachers to produce its inputs. Parameter count alone misses that cost.

<details open>
<summary><strong>Inside the ResNet-50 student</strong> · Encoder, adapters and decoder (Figure 8)</summary>

<p align="center">
  <img src="docs/figures/resnet50-decoder.png" width="480" alt="Four ResNet-50 encoder stages feed a decoder with skip connections. Separate 1 by 1 adapters provide features for the distillation loss.">
</p>

The decoder starts with 1,024 channels and reduces them to 512, 256 and 128. A final 1 × 1 convolution produces a single depth channel. The model resizes that map to 364 × 1,242. The adapters supply additional training signals and can be skipped at inference.

</details>

## Knowledge Distillation

### Learning from a Single Teacher

I chose Depth Anything V2 for the first experiment because it had the lowest unadjusted distance error and the fastest inference of the three teachers. I tested three ways to transfer its predictions and intermediate features to a ResNet-50 student.

| Training signal | What the student tries to match |
| --- | --- |
| [Output loss](scripts/students/train_baseline.py) | The teacher's depth at each pixel, using mean absolute error |
| [Feature loss](scripts/students/train_features.py) | Spatial patterns in intermediate feature maps, using mean squared error |
| [Gram matrix loss](scripts/students/train.py) | How strongly pairs of feature channels activate together across the image |

![How adapted features, normalised Gram matrices and depth predictions enter the three losses](docs/figures/distillation-losses.png)

*Figure 11. The feature and Gram losses use the same intermediate maps. The Gram loss compares channel relationships after normalisation.*

#### Matching a transformer to a convolutional network

Depth Anything V2 provides a sequence of tokens for each hidden layer. I removed the classification token, reshaped the patch tokens into a spatial grid and averaged groups of channels down to eight. This made it practical to store features for the training split.

The [composite trainer](scripts/students/train.py) groups 13 teacher maps into four sets. It averages each set, resizes it to match the corresponding student stage and compares it to an eight-channel projection from a 1 × 1 adapter.

| Student stage | Teacher layers, numbered from zero | ResNet-50 and MobileNetV3 feature size (H × W) |
| --- | --- | ---: |
| 1 | 0–2 | 91 × 311 |
| 2 | 3–6 | 46 × 156 |
| 3 | 7–9 | 23 × 78 |
| 4 | 10–12 | 12 × 39 |

These sizes come from a 364 × 1,242 input to the current models. U-Net exposes different skip resolutions, so the trainer resizes each target to match its adapter.

### Learning from Fused Depth Maps

The second experiment changed the source of the depth target. The student still received an RGB frame, and Depth Anything V2 still supplied the feature maps. The new depth target came from [running the trained FusionNet](scripts/fusion/infer.py) over the training split.

The composite loss combines the three signals as follows.

```text
student loss = 80 × (depth MAE / 80 + α × feature MSE + γ × Gram MSE)
```

The 80 m scale puts the depth error on a comparable scale to the auxiliary losses before weighting. The feature and Gram errors are summed over the four stages. For each Gram matrix, the trainer normalises each channel over its spatial dimensions, then calculates the pairwise channel products.

At inference, the student predicts a depth map directly from RGB. It needs neither the teacher features nor LiDAR measurements.

## Training and Hyperparameter Tuning

I ran the dissertation experiments on an RTX 3090 with 24 GB of VRAM, a Ryzen 7 5800X, 64 GB of RAM and a 4 TB NVMe SSD. Caching predictions saved repeated teacher inference but put more pressure on storage and data loading. Mixed precision, pinned memory and persistent data loader workers helped keep the GPU supplied with batches.

The [Optuna study](scripts/tuning/features.py) runs short trials before committing to a full training run. Its defaults use 10% of the training list, hold out 20% of that subset for validation and run 40 trials of three epochs each. The study minimises validation depth L1.

| Parameter | Search range | Sampling |
| --- | --- | --- |
| Learning rate | 0.00001–0.01 | Logarithmic |
| Weight decay | 0.000001–0.001 | Logarithmic |
| Feature weight α | 0–1 | Linear |
| Gram weight γ | 0–1 | Linear |

<details>
<summary>Current training defaults and checkpoint selection</summary>

These are starting values in the reorganised repository. The dissertation used tuned runs on different hardware.

| Setting | [FusionNet](scripts/fusion/train.py) | [Composite student](scripts/students/train.py) |
| --- | --- | --- |
| Optimiser | Adam | AdamW |
| Learning rate | 0.0002 | 0.0001 peak |
| Schedule | Halve the rate when validation L1 plateaus | OneCycleLR with 10% warm-up and cosine decay |
| Maximum epochs | 50 | 40 |
| Batch size | 2 | 2 |
| Validation fraction | 10% | 10% |
| Early stopping patience | 5 epochs | 5 epochs |
| Checkpoint criterion | Validation L1 | Validation composite loss |
| Auxiliary weights | 0.5 log, 0.1 smoothness | 0.10 feature, 0.01 Gram |

The tuning script averages channels before comparing features. The final composite trainer keeps the eight channels separate. A short trial helps narrow the search, but it cannot establish which settings will work best across every architecture and full training run.

</details>

## Evaluation

### How I measured depth accuracy

The dissertation reports final results on the **697-image KITTI Eigen test split**. The [student evaluator](scripts/evaluation/student.py) resizes the prediction to match each ground-truth map, keeps pixels with positive ground truth and clips predictions to 0.001–80 m for scoring. It computes each metric per image and averages the image scores. This gives each frame equal weight even when the number of LiDAR points varies.

| Metric | What it tells us | Better |
| --- | --- | :---: |
| AbsRel | Average absolute error divided by the measured depth at each pixel. A 1 m miss at 5 m counts four times as much as a 1 m miss at 20 m. | ↓ |
| RMSE | Root mean squared error in metres. Large misses have more influence. | ↓ |
| SILog | Standard deviation of log-depth differences, multiplied by 100. It measures how well the scene's relative depths agree. | ↓ |
| δ₁, δ₂, δ₃ | Fraction of valid pixels where the larger of prediction / measurement and measurement / prediction is below 1.25, 1.25² or 1.25³. | ↑ |

At a measured depth of **20 m**, a prediction between 16 and 25 m passes δ₁, excluding the endpoints. Now imagine a model that predicts exactly double the correct distance everywhere, with no clipping. It gets **zero SILog** because every log error is identical, but **zero δ₁ accuracy**. This is why I measured shape and distance separately.

<details>
<summary>Additional error metrics in the evaluation output</summary>

| Output | Calculation |
| --- | --- |
| `sq_rel` | Mean of each squared depth error divided by the measured depth |
| `rmse_log` | Root mean square of the difference between predicted and measured log depth |
| `absErrorRel(%)` | AbsRel multiplied by 100 |
| `sqErrorRel(%)` | Mean squared **relative** error multiplied by 100. The denominator is measured depth **squared**, unlike `sq_rel`. |
| `iRMSE(1/km)` | RMSE of inverse depths multiplied by 1,000. This gives nearby objects more influence. |

</details>

### Where the model makes mistakes

![KITTI image, fused prediction, sparse ground truth and absolute error on the measured pixels](docs/figures/fusion-error-map.jpg)

*Figure 20. The lower-left panel shows where LiDAR supplies a reference. In the lower-right panel, the roadside contains brighter errors than much of the foreground road. Blank regions without a measurement tell us nothing about accuracy.*

### How I measured inference time

The [timing script](scripts/evaluation/benchmark.py) preloads the images into memory, warms up the model on ten batches and synchronises the GPU before and after each timed forward pass. With a batch size of one, this measures model time per frame. It excludes reading files, preprocessing images and writing predictions.

The original timing hardware was an **NVIDIA RTX 3090 (24 GB)**. The [RTX 5070 Ti setup](#gpu-setup) below supports new experiments. All performance tables here use the original dissertation measurements.

## Results

[Download all 14 evaluations from Appendix A](docs/dissertation-results.csv), including the additional error metrics, timing standard deviations and source page for each run. The tables below express threshold accuracy as percentages. The CSV retains the original fractions.

### Teacher Accuracy and Scale

**Which teacher predicts the most accurate distances straight from RGB?** Depth Anything V2 had the lowest raw RMSE and AbsRel. Depth Pro had the lowest SILog, which suggested that it captured the relative layout of the scene well.

| Raw predictions · Table 1 | AbsRel ↓ | RMSE (m) ↓ | SILog ↓ | δ₁ ↑ | ms/image ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth Anything V2 | **0.1571** | **5.0918** | 20.9777 | **78.29%** | **40.72** |
| Depth Pro | 0.5922 | 10.4240 | **17.1344** | 8.71% | 418.33 |
| ZoeDepth | 0.7426 | 15.8452 | 21.6340 | 0.03% | 221.20 |

**What happens if we supply the correct scale for each image?** I multiplied each teacher prediction by the ratio of the measured median depth to the predicted median depth for that image.

| Median-scaled predictions · Table 2 | AbsRel ↓ | RMSE (m) ↓ | SILog ↓ | δ₁ ↑ |
| --- | ---: | ---: | ---: | ---: |
| Depth Anything V2 | 0.1450 | 4.8815 | 20.9774 | 81.40% |
| Depth Pro | **0.0915** | **4.0617** | **17.0373** | **91.68%** |
| ZoeDepth | 0.1453 | 6.0229 | 21.6340 | 80.02% |

Depth Pro's δ₁ rose from **8.71% to 91.68%**. The adjustment uses ground truth from each test image, so these figures describe what the teacher can achieve when given scale information. FusionNet uses one set of coefficients fitted on training data, and the students receive only RGB at inference.

### Ablation Study

I kept the ResNet-50 encoder and Depth Anything V2 teacher fixed while adding feature and Gram losses. I then kept the composite loss and added the decoder.

| Direct distillation · Tables 3–4 | AbsRel ↓ | RMSE (m) ↓ | SILog ↓ | δ₁ ↑ | ms/image ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encoder with output loss | 0.9868 | 19.4651 | 22.6232 | 0.00% | 7.82 |
| Encoder with output and feature losses | 0.9867 | 19.4647 | 23.1043 | 0.00% | 8.57 |
| Encoder with all three losses | 0.9866 | 19.4633 | 22.5254 | 0.00% | 8.56 |
| Encoder and decoder with all three losses | 0.9868 | 19.4625 | 21.6346 | 0.00% | 15.90 |

![Input photograph showing parked cars on both sides of a street and a tall building on the left](docs/figures/decoder-input.jpg)

![The encoder-only prediction is blurry. Adding the decoder makes the nearby cars easier to distinguish.](docs/figures/decoder-comparison.jpg)

*Figures 26 and 25. The car on the right is much clearer with the decoder. The building in the upper left is still difficult to distinguish.*

The decoder reduced SILog from 22.5254 to 21.6346, but changed RMSE by just **0.0008 m**. The extra detail cost 7.34 ms per image. All four runs recorded 0.00% at δ₁. The student could distinguish foreground from background while getting the distances wrong.

### FusionNet and Student Results

FusionNet achieved the lowest RMSE and SILog across the experiments. Median-scaled Depth Pro retained the best AbsRel and δ₁, with access to the test image's median depth. The comparison below uses models that can make predictions without test-time ground truth.

| Model · Tables 6–8 | AbsRel ↓ | RMSE (m) ↓ | SILog ↓ | δ₁ ↑ | ms/image ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| FusionNet with all three teachers | 0.1053 | 3.7205 | 14.8920 | 89.55% | 685.25 |
| ResNet-50 | **0.1214** | **4.4567** | **18.6879** | **84.57%** | 16.52 |
| U-Net | 0.1226 | 4.5022 | 18.9079 | 84.19% | 14.91 |
| MobileNetV3 | 0.1323 | 4.7828 | 19.8810 | 82.35% | **10.72** |

The best **student** values are in bold. The largest change came between the two ResNet-50 encoder–decoder runs. RMSE fell from **19.4625 m with direct distillation to 4.4567 m with fused targets**, a 77.1% reduction. The fused targets incorporated LiDAR supervision through FusionNet. These experiments leave open how much of the gain came from combining teachers and how much came from that extra supervision.

| Model | SqRel ↓ | Log RMSE ↓ | δ₂ ↑ | δ₃ ↑ | iRMSE (1/km) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| FusionNet | 0.6001 | 0.1538 | 97.60% | 99.22% | 13.2537 |
| ResNet-50 | 0.7530 | 0.1993 | 95.42% | 98.18% | 17.4863 |
| U-Net | 0.7548 | 0.2018 | 95.32% | 98.16% | 17.7545 |
| MobileNetV3 | 0.8481 | 0.2125 | 94.58% | 97.94% | 18.6364 |

The gap between FusionNet and MobileNetV3 narrows from **7.20 percentage points at δ₁** to **1.28 points at δ₃**. A more forgiving threshold hides much of the difference between them.

### Inference Speed

![Threshold accuracy versus forward time on a reversed logarithmic axis. Faster models appear to the right.](docs/figures/accuracy-vs-inference-time.png)

*Figure 29. Higher means more accurate. Further right means faster. Teacher points use median-scaled accuracy. The FusionNet point includes all three teachers.*

FusionNet took **5.00 ms** to combine predictions that took **680.25 ms** to generate in sequence. A student avoids all four forward passes. The table uses the full **685.25 ms** as the reference.

| Student | Mean ± SD (ms/image) | Speedup vs. full ensemble | Extra RMSE vs. FusionNet |
| --- | ---: | ---: | ---: |
| ResNet-50 | 16.52 ± 2.39 | 41.5× | 0.7362 m |
| U-Net | 14.91 ± 1.64 | 46.0× | 0.7817 m |
| MobileNetV3 | 10.72 ± 0.82 | 63.9× | 1.0623 m |

U-Net came within **0.0455 m** of ResNet-50's RMSE while saving **1.61 ms** per frame. MobileNetV3 traded another 0.2806 m of RMSE for a further 4.19 ms reduction. Which student to use depends on how much a distance error costs in the intended application.

<details>
<summary>Efficiency score and the original bar chart (Figure 30)</summary>

I divided δ₁, expressed as a percentage, by milliseconds per image. MobileNetV3 scored **7.68**, U-Net **5.65** and ResNet-50 **5.12**. This score rewards speed heavily. A minimum accuracy requirement would change how I selected a model.

![Efficiency score for three median-scaled teachers and three distilled students. MobileNetV3 has the highest score.](docs/figures/efficiency-score.png)

</details>

<details>
<summary>Reading the results CSV and comparing runs</summary>

- Appendix A spans pages 59–72. The CSV preserves the reported precision, including small rounding differences between the appendix and the main tables.
- `forward_ms` and `forward_sd_ms` describe the individual model. For FusionNet, add `teacher_overhead_ms` to the mean for the sequential total. The appendix reports the standard deviation for the fusion network alone.
- Pages 61 and 62 both report 44.7564% for Depth Pro's `sqErrorRel` despite the change in scaling. The CSV retains the printed value and the comparisons above omit that metric. The original predictions would be needed to check it.
- The dissertation discusses published KITTI benchmark entries in Table 9. These experiments used the Eigen split, so I make no claim to an official KITTI leaderboard position.

</details>

## Limitations and Future Work

| What the experiments leave open | How I would test it |
| --- | --- |
| Does the learned scale transfer beyond KITTI road scenes? | Evaluate on indoor NYU Depth V2 scenes and outdoor Make3D scenes before and after domain adaptation. |
| How much does each teacher contribute? | Compare all three teachers with each two-teacher combination and a single calibrated teacher under the same LiDAR supervision. |
| Can direct distillation recover metric scale? | Test scale-aware training with a separate metric loss and compare it with the fused targets under matched training conditions. |
| Does the speed advantage hold on a small device? | Measure latency, memory and power on a Jetson-class device before and after quantisation or pruning. Include image preparation and output processing. |

The most useful lesson for me was the difference between recovering the **shape of a scene** and predicting **distances in metres**. The decoder comparison made that distinction visible. Pairing it with the error tables showed why the training targets mattered.

*Dissertation source — Neil Varia, **Monocular Depth Estimation Using Artificial Intelligence Learning Techniques**, COC257, Loughborough University, 2025. Chapters 3–5 cover the method, results and discussion. [Appendix A data](docs/dissertation-results.csv) and the [guide to the original source files](docs/dissertation-code.md) accompany this README.*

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
| [docs/figures/](docs/figures/) and [results CSV](docs/dissertation-results.csv) | Architecture diagrams, visual comparisons and all Appendix A measurements |
| [tests/](tests/) | Small offline checks for the data loaders, calibration, fusion and student shapes |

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

The [fusion evaluation script](scripts/evaluation/fusion.py) samples 10% of the training list to inspect the saved maps. It cannot reproduce the dissertation’s full Eigen test result. The [student evaluator](scripts/evaluation/student.py) uses the separate test list.

### Training and Evaluating a Student

Choose `mobilenet_v3`, `resnet50` or `unet`. The trainer combines the `depth` dataset in `fused.h5` with the `features` group in `anything.h5`. Both archives must follow the same training list in the same order. Pass `--init_ckpt` to start from an existing student checkpoint.

```powershell
python -m scripts.students.train --model mobilenet_v3 --data_path data/kitti --depth_h5 outputs/fused.h5 --feature_h5 outputs/anything.h5
python -m scripts.evaluation.student --model mobilenet_v3 --data_path data/kitti --ckpt outputs/mobilenet_v3/mobilenet_v3_best.pth --out_dir outputs/mobilenet_v3/predictions --out_file outputs/mobilenet_v3/metrics.txt
python -m scripts.evaluation.benchmark --model mobilenet_v3 --data_path data/kitti --ckpt outputs/mobilenet_v3/mobilenet_v3_best.pth
```

Training saves the best checkpoint and a CSV loss history under `outputs/<model>/`. Evaluation computes depth errors on valid pixels and saves colourised JPEGs. The benchmark preloads RGB frames, warms up the model and synchronises the GPU around each forward pass.

For the earlier single-teacher experiments, use `python -m scripts.students.train_baseline --help` or `python -m scripts.students.train_features --help`. Both accept `--depth_dir outputs/anything`.

### Inspecting Predictions

Before launching a full training run, inspect a few saved teacher maps. The viewer opens each tensor in the selected directory in turn. Point `--dir` at a single drive or use `--path` for one file.

```powershell
python -m scripts.visualization.view_pt --dir outputs/anything/depth/2011_09_26/2011_09_26_drive_0032_sync/image_02/data
```

After fusion, use this command to reproduce the four-panel layout in [Figure 20](#where-the-model-makes-mistakes). It picks a random training frame and displays the image, fused prediction, measured depths and absolute error.

```powershell
python -m scripts.visualization.view_fused --splits_root monodepth --split eigen_zhou --img_root data/kitti --gt_root data/kitti/ground_truths --h5_path outputs/fused.h5 --show_image
```

For a numerical check of the saved archive, sample 10% of its rows and save the seven standard depth metrics.

```powershell
python -m scripts.evaluation.fusion --data_path data/kitti --split eigen_zhou --teacher_dirs outputs/zoe outputs/pro outputs/anything --h5_path outputs/fused.h5 --out_file outputs/fusion-diagnostic.txt
```

| Output | What to check |
| --- | --- |
| `outputs/fusion.csv` | Training and validation L1 by epoch. Check that validation error improves before exporting targets. |
| `outputs/fused.h5` | The `depth` dataset should have one row per training frame, in the same order as the features archive. |
| `outputs/mobilenet_v3/loss_log_gram.csv` | Training and validation composite loss. These values include the auxiliary terms and use a different scale from FusionNet L1. |
| `outputs/mobilenet_v3/metrics.txt` | Eleven depth metrics, prediction and ground-truth summaries, and timing. Compare the depth ranges if a prediction looks plausible but scores poorly. |
| `outputs/mobilenet_v3/predictions/` | Colourised JPEGs. The evaluator stretches each image's colour scale separately, so use the numerical output to compare distances across frames. |

[Back to the table of contents](#table-of-contents)
