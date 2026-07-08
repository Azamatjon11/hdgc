# HDGC: HDBSCAN-Guided Deep Clustering

HDGC is a research prototype for learning image representations and clustering them without giving the main method the true number of clusters. The central idea is to use HDBSCAN as an external density-based teacher: it proposes pseudo-labels only for samples it clusters confidently, while noise points remain unknown/outliers.

This first version is intentionally simple and inspectable. It is built to answer whether HDBSCAN-guided fine-tuning improves the learned latent space enough to justify deeper follow-up experiments.

## Research Motivation

Deep clustering often benefits from representation learning, but many classic clustering objectives require a fixed cluster count. HDGC avoids giving true K to the main method. Instead, it trains an autoencoder, clusters the latent embeddings with HDBSCAN, and fine-tunes using only reliable non-noise assignments.

HDBSCAN is useful here because it discovers a variable number of clusters and can mark uncertain regions as noise. HDGC uses that behavior directly: noise samples still contribute to reconstruction, but they do not contribute to pseudo-label classification.

Ground-truth labels are used only for evaluation. True K is used only by KMeans baselines for comparison. HDGC itself does not use true K.

## Method Pipeline

1. Pretrain a convolutional autoencoder with reconstruction loss.
2. Extract latent embeddings from the encoder.
3. L2-normalize embeddings and run HDBSCAN.
4. Keep high-confidence non-noise HDBSCAN assignments as pseudo-labels.
5. Recreate the classification head when HDBSCAN's discovered cluster count changes.
6. Fine-tune with reconstruction loss, confidence-weighted pseudo-label cross entropy, and optional supervised contrastive loss.
7. Repeat clustering, pseudo-labeling, fine-tuning, and evaluation for multiple outer iterations.

If HDBSCAN finds fewer than two clusters, selects too few confident samples, or marks almost everything as noise, the code logs a warning and skips unsafe pseudo-label fine-tuning for that iteration.

## Stable-Core Delayed Contrastive Learning

Naive contrastive loss can hurt iterative pseudo-label learning because early HDBSCAN assignments may drift. If unstable pseudo-labels pull wrong samples together or push related samples apart, those mistakes can be reinforced in the representation.

Stable-core delayed contrastive learning first lets HDGC warm up with reconstruction plus confidence-weighted pseudo-label classification. After a configured outer iteration, contrastive loss is enabled only for stable high-confidence HDBSCAN core samples. A sample is stable only when it stays in the same matched HDBSCAN cluster across two consecutive clustering iterations. Cluster IDs are matched by overlap with Hungarian assignment because HDBSCAN cluster numbers are arbitrary between runs.

The contrastive loss then pulls points from the same stable pseudo-cluster together and pushes points from different stable pseudo-clusters apart. Noise points, low-confidence points, and samples whose matched cluster changed are ignored. This is not post-processing and it is not manual threshold reassignment; it improves representation learning during fine-tuning, not final label cleanup.

Example config:

```yaml
loss:
  lambda_contrastive: 0.01
  contrastive_mode: "stable_core"
  contrastive_start_iteration: 3
  contrastive_confidence_threshold: 0.75
  require_previous_confidence: true
  min_contrastive_samples: 512
```

Example MNIST run:

```bash
python -m src.main --config configs/mnist.yaml --run_name hdgc_mnist_real_v6_stable_core_contrastive
```

## Adaptive Stable-Core Contrastive Activation

Fixed contrastive schedules are dataset-sensitive. Starting contrastive too early can reinforce unreliable pseudo-labels, while starting too late can reinforce an over-split HDBSCAN state that has already drifted. Adaptive HDGC avoids choosing a fixed start iteration by monitoring only unsupervised HDBSCAN stability signals before each pseudo-label fine-tuning round.

Adaptive activation uses no ground-truth labels. ACC, NMI, ARI, and AMI remain evaluation-only metrics and never decide whether contrastive learning is enabled.

The adaptive gate checks:

- `stable_core_fraction`: enough samples stayed in matched high-confidence clusters.
- `label_flip_rate`: matched HDBSCAN assignments are not changing too much.
- `noise_ratio`: the current teacher is not marking too many samples as noise.
- noise trend: noise has not increased sharply from the previous HDBSCAN iteration.
- `selected_fraction`: enough normal pseudo-label samples are available for classification.
- discovered-K trend: before first activation, K must not increase when configured, which helps avoid activating immediately after an over-split.

After contrastive activates once, it can stay latched on for later iterations. Safety checks can still stop contrastive if stable-core support collapses, flip rate gets too high, noise becomes excessive, or K jumps too far.

Example adaptive MNIST run:

```bash
python -m src.main --config configs/mnist.yaml --run_name hdgc_mnist_real_v8_adaptive_contrastive
```

## SigLIP 2 Teacher-Guided HDGC

HDGC can optionally use a frozen SigLIP 2 image encoder as a semantic teacher. The main clustering representation is still the student latent vector `z`; HDBSCAN does not cluster SigLIP features in the main method. SigLIP only adds a distillation signal that encourages the student latent representation to preserve semantic visual information while reconstruction, pseudo-label classification, and stable-core contrastive learning continue as before.

The student autoencoder keeps its decoder and adds a trainable projection head from `z` to the SigLIP feature dimension. Frozen teacher image features are extracted from images, cached once under `teacher.cache_dir`, and then looked up by dataset index during pretraining and HDGC fine-tuning. Ground-truth labels are not used for this alignment.

The SigLIP-guided objective is:

```text
total_loss =
    lambda_rec * reconstruction_loss
  + lambda_siglip * siglip_alignment_loss
  + lambda_cls * pseudo_label_classification_loss
  + lambda_contrastive * stable_core_contrastive_loss
```

Download/cache the teacher model:

```bash
python scripts/download_siglip2.py --model_id google/siglip2-base-patch16-224
```

Example SigLIP 2 teacher-guided MNIST run:

```bash
python -m src.main --config configs/mnist_siglip2.yaml --run_name hdgc_mnist_real_v9_siglip2_teacher
```

For the heavier SigLIP 2 SO400M teacher:

```bash
python scripts/download_siglip2.py --model_id google/siglip2-so400m-patch14-384
```

## MNIST + EMNIST-Letters Outlier Benchmark

The mixed outlier benchmark combines MNIST digits with EMNIST letters. MNIST digits are the inlier clusters with labels 0-9. EMNIST letters are true outliers and use evaluation label `-1`.

The model is not told which samples are outliers during training. Reconstruction uses all images, SigLIP alignment uses only images, and pseudo-label classification uses only HDBSCAN pseudo-labels. HDBSCAN is responsible for deciding which samples become noise. Ground-truth digit labels, source names, and `is_outlier` flags are used only for evaluation.

This benchmark tests HDGC's unknown-K and noise-aware clustering behavior more directly than clean MNIST because good performance means both clustering MNIST inliers and marking many EMNIST letters as HDBSCAN noise.

Setup and checks:

```bash
source .venv/bin/activate
.venv/bin/python scripts/download_siglip2.py --model_id google/siglip2-so400m-patch14-384
.venv/bin/python scripts/download_mnist_emnist.py --data_dir ./data
```

Full outlier benchmark run:

```bash
python -m src.main --config configs/mnist_emnist_outlier_siglip2_so400m.yaml --run_name hdgc_mnist_emnist_outlier_v10_so400m
```

## Project Structure

```text
hdgc/
  README.md
  requirements.txt
  setup_venv.sh
  configs/
    mnist.yaml
    mnist_siglip2.yaml
    mnist_siglip2_so400m.yaml
    mnist_emnist_outlier_siglip2_so400m.yaml
    fashion_mnist.yaml
  scripts/
    download_siglip2.py
    download_mnist_emnist.py
  src/
    __init__.py
    main.py
    datasets.py
    models.py
    train.py
    hdbscan_teacher.py
    losses.py
    metrics.py
    baselines.py
    visualize.py
    utils.py
  outputs/
    .gitkeep
```

## Virtual Environment Setup

All dependency installation and project execution should happen inside `.venv`. Do not use conda for this prototype.

Manual setup commands:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Quick Start from Terminal:

```bash
chmod +x setup_venv.sh
./setup_venv.sh
source .venv/bin/activate
```

Debug run:
```bash
python -m src.main --config configs/mnist.yaml --run_name hdgc_mnist_debug --debug
```

Full MNIST run:
```bash
python -m src.main --config configs/mnist.yaml --run_name hdgc_mnist_full
```

Full Fashion-MNIST run:
```bash
python -m src.main --config configs/fashion_mnist.yaml --run_name hdgc_fashion_full
```

## Additional CLI Options

```bash
python -m src.main \
  --config configs/mnist.yaml \
  --run_name hdgc_mnist_grid \
  --grid_search_hdbscan
```

Useful flags:

- `--device cpu` or `--device cuda`
- `--seed 123`
- `--skip_pretrain --checkpoint outputs/<run_name>/checkpoints/ae_pretrained.pt`
- `--grid_search_hdbscan`
- `--debug`

## Outputs

Each run writes to `outputs/<run_name>/`:

- `config.yaml`: copied resolved config
- `metrics.csv`: ACC, NMI, ARI, AMI, internal metrics, discovered K, noise statistics
- `train_log.csv`: reconstruction, pseudo-label, contrastive, and total losses
- `hdbscan_trials.csv`: fixed HDBSCAN setting or optional grid search trials
- `labels/`: labels, probabilities, and outlier scores per iteration
- `stability/`: matched cluster mappings, stable-core masks, and stability stats
- `embeddings/`: latent embeddings per iteration
- `checkpoints/`: pretrained autoencoder and iteration checkpoints
- `figures/`: 2D embedding plots, histograms, cluster sizes, and training curve
- `run.log`: readable terminal-style log

## Metrics

External metrics:

- `acc`: Hungarian-matched clustering accuracy
- `nmi`: normalized mutual information
- `ari`: adjusted Rand index
- `ami`: adjusted mutual information

Internal metrics:

- `silhouette`
- `davies_bouldin`
- `calinski_harabasz`

For HDBSCAN-style methods, `metrics.csv` includes two views:

- `include_noise=True`: noise label `-1` is included as a predicted label.
- `non_noise_only=True`: only clustered samples are evaluated.

When `evaluation.outlier_evaluation=true` and the dataset provides `is_outlier`, `metrics.csv` also includes outlier-aware fields such as `outlier_recall`, `outlier_precision`, `outlier_f1`, `inlier_rejection_rate`, `outlier_absorption_rate`, AUROC/AUPRC from HDBSCAN outlier scores when available, and inlier-only clustering metrics.

## Baselines

Implemented baselines:

- Raw pixels + KMeans, using true K for comparison only.
- Autoencoder embeddings + KMeans, using true K for comparison only.
- Autoencoder embeddings + HDBSCAN, using no true K.
- Optional PCA pixels + HDBSCAN, using no true K.

The main HDGC method is separate from these baselines and does not use true K.

## What To Inspect

After a run, compare:

- Does HDGC improve NMI/ARI over AE+HDBSCAN?
- Does `discovered_k` become more reasonable over iterations?
- Does `noise_ratio` decrease?
- Do the 2D embedding plots become visually more separable?
- Are the results stable across seeds?

The debug run is only a smoke test. Use it to check that the pipeline and outputs work before interpreting research results.
