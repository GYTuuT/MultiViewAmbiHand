<h1 align="center">MultiViewAmbiHand</h1>

<p align="center">
  <strong>English</strong> · <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="#key-features">Key features</a> ·
  <a href="#release-plan">Release plan</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#model-downloads">Model downloads</a> ·
  <a href="#data-and-training">Data and training</a>
</p>

Official implementation and further development of **"Multi-View 3D Hand Pose Estimation via Spatio-Temporal Consistency for Ambiguity Elimination"**

MultiViewAmbiHand reconstructs 3D hand motion from multi-view RGB video. Given two or more synchronized videos and camera calibration, it recovers the trajectories of both hands in a shared coordinate system. For each hand in each frame, it returns 21 joint positions in 3D and the MANO pose and shape parameters.

https://github.com/user-attachments/assets/174dca52-5ce6-4875-8258-429b4f223327

**3D hand reconstruction in the wild · 40 seconds**<br>
All 12 sequences come from real-world settings **outside the training domain** and span four camera setups. We use all available views for reconstruction and show three per sequence. Each row shows the RGB input, projected joints, a mesh overlay, and the 3D MANO reconstruction.

Use [WebStudio](MultiViewWebStudio/README.md) to import videos, inspect reconstructions, and export trajectories. If you already have compatible single-view predictions, you can run the [multi-view trajectory selector](MultiViewTrajSelect/README.md) independently.

## Key features

- **Resolve single-view ambiguity using geometry and motion.** When fingers are occluded, several 3D poses can explain the same image. The single-view network retains these candidates. The selector checks how well each pose projects onto the joint heatmaps in all views and how closely the views agree on the motion between frames. It searches for the best whole-hand trajectory, then refines each finger individually.
- **Change the camera setup without retraining.** We train the networks on individual views. At inference time, the selector uses camera calibration to relate predictions across views. This lets it handle camera counts and layouts unseen during training.

### Large-scale training on mixed datasets

We train [PoseDynamics](PerViewMethods/AmbiHypoHandSwarm/PoseDynamics/) and [HeatmapTrans](PerViewMethods/AmbiHypoHandSwarm/HeatmapTrans/) on a mixture of **[15 public hand datasets](#public-training-datasets)** and **one synthetic dataset of our own, [SynGraspXL](data/SynGraspXL/)**. The public datasets cover single-hand motion, two-hand interaction, grasping, and tool use. SynGraspXL adds images of virtual hands interacting with objects, annotated with MANO pose and shape parameters and 2D and 3D joint positions. (The paper version was trained using only 9 datasets.)

## Release plan

The paper is under review. We are releasing the code and resources in two stages.

| Stage | Scope |
| --- | --- |
| **First release · Current** | Single-view prediction networks, multi-view trajectory selector, pretrained weights, WebStudio, and eight multi-view recordings |
| **Second release · Planned** | Code to reproduce the benchmark experiments and evaluations in the paper |

## Quick start

Follow the [environment setup guide](MultiViewWebStudio/docs/development.md#运行环境与模型) to install the dependencies. The detailed guides are currently in Chinese. Start WebStudio from the repository root.

```bash
python MultiViewWebStudio/app.py
```

Keep the terminal open and visit [http://127.0.0.1:8096](http://127.0.0.1:8096) in your browser.

> [!TIP]
> To try the [built-in clips](#try-the-built-in-clips), [download both archives](#model-downloads). To [process your own videos](#process-your-own-videos-in-webstudio), you only need `checkpoints.zip`.

### Try the built-in clips

We provide **eight multi-view recordings, each 20 seconds long**, with synchronized videos and camera calibration. After extracting both archives, refresh WebStudio.

To reproduce the example below, click **Import Videos** and choose **ZED + RealSense (4 views) · 15:36** under **Built-in clips**. WebStudio loads the four video streams and their calibration automatically. Run the [processing stages](MultiViewWebStudio/README.md#分阶段处理), then open the **Selection** tab to inspect the reconstructed hands across all four views.

![WebStudio showing the reconstructed hand meshes projected into four synchronized camera views](MultiViewWebStudio/docs/images/zed-realsense.png)

*Four views of the same instant in the ZED + RealSense recording. WebStudio overlays the reconstructed hand meshes on the left and right ZED images (top) and the two RealSense images (bottom).*

<details>
<summary><strong>View all eight clips and their directory layout</strong></summary>

| Clip in WebStudio | Subdirectory under `MultiViewWebStudio/.built_in_clips/` |
| --- | --- |
| ZED + RealSense (4 views) · 15:36 | `zed_realsense_10231536/` |
| ZED + RealSense (4 views) · 15:39 | `zed_realsense_10231539/` |
| Phone (3 views) · Book | `mobile_phone_book_subject_2/` |
| Phone (3 views) · Fruit | `mobile_phone_fruit_subject_2/` |
| Head-mounted (6 views) · Sep 14 | `ego_mocap_2609141353/` |
| Head-mounted (6 views) · Nov 15 | `ego_mocap_2611152055/` |
| Fixed rig (8 views) · Hands | `rig_system_dual_hand/` |
| Fixed rig (8 views) · Interaction | `rig_system_hoi/` |

The clip shown in the screenshot has the following layout after extraction.

```text
MultiViewWebStudio/.built_in_clips/zed_realsense_10231536/
├── zed_left.mp4
├── zed_right.mp4
├── rs_1.mp4
├── rs_2.mp4
└── calibration.json
```

See the [built-in clip guide](MultiViewWebStudio/docs/built-in-clips.md) for frame rates, camera models, and recording setups.

</details>

### Process your own videos in WebStudio

Prepare at least two synchronized videos with the same frame rate and similar durations, along with a [camera calibration JSON file](MultiViewWebStudio/docs/input.md#编写标定-json).

1. **Import the videos.** Click **Import Videos**, select your videos and calibration file, and check that each camera name matches its key in the JSON file.
2. **Run the reconstruction.** Start with a short interval. Sample and rectify the frames, run hand detection, complete both per-view estimation tasks, then run multiview selection. See the [step-by-step guide](MultiViewWebStudio/README.md#分阶段处理) for details.
3. **Inspect and export.** Open the 3D viewer to check the motion of both hands. Click **Selection H5** to download `results.h5`, or [export all results](MultiViewWebStudio/README.md#下载与导出).

## Model downloads

Both archives are available in the [shared Google Drive folder](https://drive.google.com/drive/folders/1ByxyxDJfILTl16kfoCsQVc4Dsx-dkwXx?usp=sharing). **For your own recordings, you only need `checkpoints.zip`.** To run the built-in recordings, download `built_in_clips.zip` as well.

| Download (Google Drive) | Size | Contents | Path relative to the repository root |
| --- | ---: | --- | --- |
| [↓ checkpoints.zip](https://drive.google.com/file/d/1sF7VpvY7F24jyC99ps-zqZ9LS5ADibQB/view?usp=sharing) | 2.20 GiB | Models and weights for inference | `checkpoints/` |
| [↓ built_in_clips.zip](https://drive.google.com/file/d/1xAA_c5InkspxR1sDc-mAEYOHAQd0mpmk/view?usp=sharing) | 270.78 MiB | Eight recordings and camera calibration | `MultiViewWebStudio/.built_in_clips/` |

> [!IMPORTANT]
> Both archives include their directory paths. Place them in the **repository root** alongside `README.md` and extract them there to avoid an extra directory level.

```bash
unzip checkpoints.zip
unzip built_in_clips.zip  # Only needed for the built-in recordings
```

<details>
<summary><strong>Check the extracted model and clip paths</strong></summary>

```text
MultiViewAmbiHand/
├── checkpoints/
│   ├── PerViewMethods/
│   │   ├── AmbiHypoHandSwarm-VitLarge/
│   │   │   ├── PoseDynamics-261201173600/model_weights.pt
│   │   │   └── HeatmapTrans-261128200853/model_weights.pt
│   │   └── WiLoRDetector/detector_state_dict.pt
│   └── mano_models/
│       ├── MANO_LEFT.pkl
│       └── MANO_RIGHT.pkl
└── MultiViewWebStudio/
    └── .built_in_clips/
        ├── zed_realsense_10231536/
        └── ...
```

Linux hides `.built_in_clips` by default because its name starts with a dot. Run `ls -a MultiViewWebStudio/` to see it.

</details>

**Third-party models** · The original detector weights come from the [WiLoR project](https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt). The left and right hand models come from [MANO](https://mano.is.tue.mpg.de/).

## Data and training

### Public training datasets

We use the following 15 public datasets for both single-frame and temporal training. Each name links to the dataset's project page. You can run inference with pretrained weights without downloading any training data.

| Dataset | Scenes and samples |
| --- | --- |
| [ARCTIC](https://arctic.is.tue.mpg.de/) | Two hands manipulating articulated objects |
| [Contact4D](https://jyuntins.github.io/Contact4D/) | External views of furniture assembly and finger contact |
| [DexYCB](https://dex-ycb.github.io/) | Multi-view recordings of hands grasping YCB objects |
| [EgoEMG](https://zhenqis123.github.io/egoemg-site/) | Free-hand motion and hand–object interaction, with images and pose annotations for both hands |
| [H₂O-3D](https://github.com/shreyashampali/ho3d) | Two hands manipulating a shared object under mutual occlusion |
| [HanCo](https://lmb.informatik.uni-freiburg.de/resources/datasets/HanCo.en.html) | Short multi-view hand videos with green-screen and replacement backgrounds |
| [HO-3D v3](https://github.com/shreyashampali/ho3d) | Right-hand object manipulation from the multi-view `HO3Dv3-Mv` variant |
| [HOT3D](https://github.com/facebookresearch/hot3d) | Egocentric hand–object interactions from the Aria sequences |
| [HRDexDB](https://snuvclab.github.io/HRDexDB/) | Human and robotic grasping. We use right-hand samples from the Human subset |
| [InterHand2.6M](https://mks0601.github.io/InterHand2.6M/) | Single-hand motion and interacting hands, sampled separately |
| [OakInk](https://oakink.net/) | Object grasps and interactions with different manipulation intents |
| [OakInk2](https://oakink.net/v2/) | Continuous two-handed manipulation in multi-step tasks |
| [Re:InterHand](https://mks0601.github.io/ReInterHand/) | Interacting hands rendered under varying lighting conditions |
| [SHOW3D](https://show3d-dataset.github.io/) | Everyday object manipulation indoors and outdoors |
| [TACO](https://taco2024.github.io/) | Two-handed tool use, such as stirring food in a bowl with a spoon |

### Sampling and network training

We mix these datasets with [SynGraspXL](data/SynGraspXL/). Adjust the sampling weights for each training stage in the [single-frame recipe](data/MIXTURE/recipes/frame.json) and the [temporal recipe](data/MIXTURE/recipes/temporal.json).

- **PoseDynamics** generates candidate MANO poses and estimates motion between frames. We first train a single-frame pose network, initialize the Pose Sampler and Motion branches from the same checkpoint, train them separately, and then combine them.
- **HeatmapTrans** predicts joint heatmaps, confidence scores, and wrist depth. These predictions provide image evidence for multi-view trajectory selection.
