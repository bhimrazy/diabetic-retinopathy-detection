---
title: Diabetic Retinopathy Detection App
emoji: 🐢
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.22.0
app_file: app.py
license: mit
---

<div align="center">

# Diabetic Retinopathy Detection

**Sort retinal photos into five diabetic retinopathy grades with transfer learning in PyTorch Lightning.**

<a target="_blank" href="https://lightning.ai/bhimrajyadav/studios/diabetic-retinopathy-detection-utilizing-multiprocessing-for-processing-large-datasets-and-transfer-learning-to-fine-tune-deep-learning-models"><img src="https://pl-bolts-doc-images.s3.us-east-2.amazonaws.com/app-2/studio-badge.svg" alt="Open In Studio"/></a>
[![DOI](https://zenodo.org/badge/776835743.svg)](https://doi.org/10.5281/zenodo.15362035)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

![Diabetic Retinopathy Detection: a fundus photo is cropped and resized, augmented, and passed to a deep neural network that predicts a grade](https://github.com/bhimrazy/diabetic-retinopathy-detection/assets/46085301/bb45b4cf-9441-435f-819a-176226e1ac00)

</div>

A PyTorch Lightning pipeline for the [Kaggle diabetic retinopathy (EyePACS) dataset](https://www.kaggle.com/c/diabetic-retinopathy-detection). It downloads and preprocesses the large image set in parallel, fine-tunes pretrained backbones, tracks training in TensorBoard and serves the model in a Gradio demo.

> [!NOTE]
> This is a research and learning project. It is not a medical device and has not been validated for clinical use.

## What it does

- **Parallel data preparation.** The split Kaggle archives download as parallel jobs. Each photo is then cropped to the retina, padded to a square and resized to 512 × 512 across a thread pool (32 workers by default).
- **Transfer learning.** A pretrained backbone with frozen weights and a new classifier head predicts five grades: No DR, Mild, Moderate, Severe and Proliferative DR. DenseNet-169 is the default; other DenseNet, ResNet and ViT models can be picked by name.
- **Class imbalance.** Class-weighted cross-entropy, or a weighted sampler instead.
- **Tracking.** Validation loss, accuracy and quadratic weighted kappa are logged to TensorBoard, with checkpoints on the best validation loss.
- **Demo.** A Gradio app shows a confidence for each grade.

<div align="center">
  <img src="https://github.com/bhimrazy/diabetic-retinopathy-detection/assets/46085301/9fa28dea-38cd-4fba-abb0-0ed8001a8075" alt="A retinal photo before and after preprocessing: the original with its wide black border, and the cropped and padded version" width="720">
</div>

## Try it

- **Lightning Studio:** duplicate the [Studio](https://lightning.ai/bhimrajyadav/studios/diabetic-retinopathy-detection-utilizing-multiprocessing-for-processing-large-datasets-and-transfer-learning-to-fine-tune-deep-learning-models), which has the dataset prepared, and start training.
- **Demo:** the [Gradio app on Hugging Face Spaces](https://bhimrazy-diabetic-retinopathy-detection.hf.space) takes a retinal photo and returns a confidence for each grade.

[![The Gradio demo: an upload area, a few example retinal photos and an output panel](https://github.com/bhimrazy/diabetic-retinopathy-detection/assets/46085301/4e0788dd-84a1-427e-a38a-e22c2aa86c50)](https://bhimrazy-diabetic-retinopathy-detection.hf.space)

## Run it locally

### 1. Install

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/bhimrazy/diabetic-retinopathy-detection.git
cd diabetic-retinopathy-detection
pip install -r requirements.txt opencv-python-headless matplotlib
```

You need Python 3.9 to 3.12 and about 100 GB of free disk. On Linux, `requirements.txt` installs CPU-only PyTorch; install a CUDA build to train on a GPU.

Downloading the data needs a [Kaggle API key](https://www.kaggle.com/docs/api) and the competition's rules accepted on Kaggle. The images are covered by the competition's rules, not this repo's MIT license.

### 2. Download the dataset

```bash
bash scripts/download-dr-dataset.sh                  # parts into data/diabetic-retinopathy-dataset/
(cd data && bash ../scripts/merge_and_extract.sh)    # merges and extracts train.zip and test.zip
```

This leaves `train/`, `test/` and `trainLabels.csv` in `data/diabetic-retinopathy-dataset/`.

### 3. Preprocess and split

```bash
PYTHONPATH=. python scripts/crop_and_resize.py \
  --src data/diabetic-retinopathy-dataset/train \
  --dest data/diabetic-retinopathy-dataset/resized/train
python scripts/split_dataset.py
```

`split_dataset.py` writes a stratified 80/20 split to `train.csv` and `val.csv`. [`notebook.ipynb`](./notebook.ipynb) shows the cropping and the training augmentations on sample images.

### 4. Train

```bash
python train.py
tensorboard --logdir logs/
```

Settings live in [`conf/config.yaml`](./conf/config.yaml) and can be overridden with [Hydra](https://hydra.cc), for example `python train.py model_name=resnet50 batch_size=64`. The defaults (`batch_size: 128`, `num_workers: 32`) suit a large machine; on a smaller one, try `batch_size=32 num_workers=4`.

### 5. Run the demo

```bash
curl -L -o artifacts/dr-model.ckpt \
  https://huggingface.co/spaces/bhimrazy/diabetic-retinopathy-detection/resolve/main/artifacts/dr-model.ckpt
python app.py
```

The trained checkpoint (68 MB) is downloaded from the Hugging Face Space, because Git LFS is turned off for this GitHub repo.

## Citation

If you use this repository or the associated blog in your work, please cite it:

```bibtex
@misc{yadav2024drdetection,
  author       = {Bhimraj Yadav},
  title        = {Diabetic Retinopathy Detection Utilizing Multiprocessing for Processing Large Datasets and Transfer Learning to Fine-Tune Deep Learning Models},
  year         = {2024},
  version      = {0.1.0},
  doi          = {10.5281/zenodo.15362036},
  howpublished = {\url{https://github.com/bhimrazy/diabetic-retinopathy-detection}},
  note         = {Blog: \url{https://lightning.ai/bhimrajyadav/studios/diabetic-retinopathy-detection-utilizing-multiprocessing-for-processing-large-datasets-and-transfer-learning-to-fine-tune-deep-learning-models}}
}
```

## License

[MIT](./LICENSE)

## Author

- [@bhimrazy](https://www.github.com/bhimrazy)
