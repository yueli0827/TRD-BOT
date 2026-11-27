# TRD-BOT: Unsupervised Robotic Trajectory Segmentation via Temporal Relational Distillation and Boundary-Guided Optimal Transport

## Contents

- [Installation](#installation)
- [Datasets](#datasets)
- [Getting Started](#getting-started)
  - [TRD Training](#trd-training)
  - [Feature Extraction](#feature-extraction)
  - [Clustering](#clustering)
  - [BOT Refinement](#bot-refinement)
- [Evaluation](#evaluation)
- [Acknowledgement](#acknowledgement)

## Installation

Clone this repository and install the required dependencies.

```bash
git clone https://github.com/yueli0827/TRD-BOT.git
cd TRD-BOT

conda create -n TRD_BOT python=3.9 -y
conda activate TRD_BOT

pip install -r requirements.txt
```

## Datasets

TRD-BOT is evaluated on six robotic manipulation tasks from three datasets:

- [REASSEMBLE](https://tuwien-asl.github.io/REASSEMBLE_page/)
  - Grasping
  - Insertion
- [JIGSAWS](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/)
  - Suturing
  - Passing
- NursBot
  - Transfer
  - Pouring

The NursBot dataset used in this work is included in this repository.

## Getting Started

The TRD-BOT pipeline consists of four main stages:

1. TRD student training
2. Frame-level feature extraction
3. Initial clustering
4. Boundary-guided optimal transport refinement

### TRD Training

`train_trd.py` trains a TRD or Basic student model using unlabeled videos from a dataset.

Example:

```bash
cd feature_extraction/

mkdir -p checkpoints

python train_trd.py \
    --dataset_dir PATH_TO_YOUR_DATASET \
    --output checkpoints/trd_student.pt \
    --dataset_name YOUR_DATASET_NAME \
    --beta 0.10 \
    --learning_rate 2e-6 \
    --training_steps 1000 \
    --gradient_accumulation_steps 4 \
    --warmup_steps 50 \
    --teacher_timesteps 5 \
    --seed 0
```

For the Basic configuration, set:

```bash
--beta 0
```

### Feature Extraction

After training, use the saved student checkpoint to extract frame-level features.

Example:

```bash
cd feature_extraction/

python feature_extraction.py \
    --video_path PATH_TO_YOUR_VIDEO \
    --ckpt_path checkpoints/trd_student.pt \
    --batch_size 4 \
    --output_base_path PATH_TO_FEATURE_OUTPUT
```

The output includes:

```text
video_features.npy
frame_indices.npy
```

### Clustering

The extracted frame-level features can be clustered using different backends.

The paper evaluates:

- K-means
- Gaussian Mixture Model (GMM)
- Spectral Clustering
- Graph Clustering
- Hierarchical Clustering

DeepDPM estimates the number of clusters from the Basic features of each video. Before the first run:

1. Obtain the [official DeepDPM repository](https://github.com/BGU-CS-VIL/DeepDPM) and install its dependencies according to its README, preferably in a separate environment.
2. Extract both Basic (`--beta 0` during training) and TRD features for the same video. The two feature arrays must have matching frame order and shape.
3. Specify the path to the official DeepDPM repository and the Python executable for its environment using the arguments below. Use absolute paths because the adapter runs in a separate working directory.

Run the following command from the **TRD-BOT repository root**, replacing the example paths:

```bash
python clustering/spectral_clustering/spectral_clustering.py \
    --features PATH_TO_TRD_FEATURES/video_features.npy \
    --basic-features PATH_TO_BASIC_FEATURES/video_features.npy \
    --output PATH_TO_OUTPUT/initial_labels.npy \
    --cache-dir PATH_TO_SHARED_COUNT_CACHE \
    --video-id YOUR_VIDEO_ID \
    --deepdpm-repo /absolute/path/to/DeepDPM \
    --deepdpm-python /absolute/path/to/deepdpm/environment/python \
    --seed 0
```

The main clustering arguments are listed below. Feature inputs must be files rather than directories.

| Argument | Description |
| --- | --- |
| `--features` | Feature file to cluster. |
| `--basic-features` | Basic feature file used to estimate the cluster count. |
| `--video-id` | Identifier for the video. |
| `--cache-dir` | Directory for cached cluster counts. |
| `--deepdpm-repo` | Absolute path to the official DeepDPM repository containing `DeepDPM.py`. |
| `--deepdpm-python` | Absolute path to the Python executable in the DeepDPM environment. |

To cluster Basic features, use the same Basic feature file for both feature arguments. For a given video, reuse the same Basic features, video identifier, and cache directory when comparing Basic with TRD-BOT or comparing clustering backends. This ensures that all configurations use the same estimated cluster count. Once a matching count has been cached, the two DeepDPM path arguments can be omitted.

The shared entry point accepts the same arguments:

```bash
python clustering/pipeline.py
```

Select a backend using one of the following options:

```text
--backend spectral
--backend kmeans
--backend gmm
--backend graph
--backend hierarchical
```

Additional arguments for the official DeepDPM implementation can be passed through the following option. Place this option and all arguments it forwards at the end of the command:

```text
--deepdpm-args
```

The following legacy arguments are not supported:

```text
--k_mode
--k_min
--k_max
```

### BOT Refinement

BOT refines the initial clustering result using boundary-aware temporal consistency in a fused Gromov-Wasserstein optimal transport framework.

Example:

```bash
cd postpromoting/

python postpromoting.py \
    --features PATH_TO/video_features.npy \
    --labels PATH_TO/initial_labels.npy \
    --output PATH_TO/bot_result.npz \
    --kappa 0.15 \
    --structure-weight 0.35 \
    --entropy-weight 0.03 \
    --windows 5 10 20
```

The main hyperparameters used in the paper are:

```text
beta   = 0.10
kappa  = 0.15
lambda = 0.35
eta    = 0.03
W      = {5, 10, 20}
```

The structure-weight parameter corresponds to lambda and controls the contribution of the temporal structural term. The visual term uses the complementary weight, 1 - lambda. By default, the temporal and visual weights are 0.35 and 0.65, respectively.

## Evaluation

The paper reports the following metrics:

- Silhouette Coefficient (SC)
- Adjusted Rand Index (ARI)
- Segmentation Accuracy (SA)
- Segmental F1 at an IoU threshold of 0.50 (F1@50)
- Boundary F1

## Acknowledgement

The clustering and cluster-number estimation components are based on or related to:

- Spectral Clustering
- Gaussian Mixture Model
- K-means
- Graph Clustering
- Hierarchical Clustering
- [DeepDPM](https://github.com/BGU-CS-VIL/DeepDPM)

The experiments use the REASSEMBLE, JIGSAWS, and NursBot datasets. We sincerely thank the authors and maintainers of these datasets and open-source projects for making their work publicly available.
