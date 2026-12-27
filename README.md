# DECP-LWTV

**Decoupled Exponential Correction Prior and Luminance-Weighted Total Variation Loss for Compact Low-Light Image Enhancement**

Zhanqiang Huo, Shaolei Qin, Yingxu Qiao, Shan Zhao, and Fen Luo

This repository provides PyTorch code for low-light image enhancement and evaluation, together with a [pretrained LOLv1 checkpoint](./DECP_LOLv1.pth). The release does not include the training code or loss implementation.

The model combines three RGB views into a nine-channel input: the DECP exposure prior, the original image, and a CLAHE-enhanced image. A compact encoder–decoder with depthwise separable convolutions and Efficient Channel Attention (ECA) predicts a residual that is added to the exposure prior. The model has approximately **377K trainable parameters**. The luminance-weighted total variation (LWTV) loss is used only during training.

## Results reported in the paper

Tables 2–6 report the following results for DECP-LWTV. Each row uses a model trained on the corresponding dataset. The released checkpoint covers **LOLv1 only**.

| Dataset | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Paper |
|:--------|------------:|-------:|--------:|:------|
| LOLv1 | 23.70 | 0.848 | 0.078 | Table 2 |
| LOLv2-real | 22.23 | 0.851 | 0.116 | Table 3 |
| LOLv2-synthetic | 25.24 | 0.934 | 0.052 | Table 4 |
| SID | 22.70 | 0.579 | 0.316 | Table 5 |
| SICE | 21.62 | 0.736 | 0.208 | Table 6 |

Higher PSNR and SSIM indicate better fidelity. Lower LPIPS indicates greater perceptual similarity. Tables 7 and 8 report the same LOLv1 scores for the full model with an LWTV loss weight of 0.005.

> **Reproducibility note.** A separate CPU evaluation of the released checkpoint on 15 LOLv1 pairs yielded different scores. See the [checkpoint evaluation](#checkpoint-evaluation) below for the recorded values and environment.

## Installation

Run the commands from the repository root. The recorded CPU evaluation used Python 3.10.

```bash
python -m pip install -r requirements.txt
```

For GPU inference, install compatible PyTorch and torchvision builds using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Both scripts accept `--device auto`, `--device cuda`, and `--device cpu`. The default, `auto`, selects CUDA when available and otherwise uses the CPU.

## Pretrained checkpoint

The [LOLv1 checkpoint](./DECP_LOLv1.pth) was trained for 3,000 epochs with an LWTV loss weight of 0.005. The file is in the repository root, while the scripts default to `weights/DECP_LOLv1.pth`. The examples pass `--weights ./DECP_LOLv1.pth` explicitly.

**SHA-256** `5e24ad2c567d410c5ec65e37b65bf213bc633e375a85633233d7f731a7a40d92`

## Enhance images

For a single image, replace the input path with the path to your file.

```bash
python test.py --input path/to/low_light.png --output results/single --weights ./DECP_LOLv1.pth
```

For a folder, place the input images directly inside the specified directory.

```bash
python test.py --input path/to/low_light_images --output results/batch --weights ./DECP_LOLv1.pth
```

The script saves lossless PNG files with the original image dimensions and filename stems.

## Evaluate on LOLv1

Use the 15 paired images in the [LOLv1 test set](https://daooshee.github.io/BMVC2018website/). Each low-light image and its reference must have the same filename and dimensions. Replace `path/to/LOLdataset` with the local dataset directory.

```bash
python evaluate.py --input path/to/LOLdataset/eval15/low --target path/to/LOLdataset/eval15/high --weights ./DECP_LOLv1.pth --device cpu
```

The evaluator processes full-resolution RGB images in their original orientation. It clips predictions to `[0, 1]` for PSNR and SSIM. For LPIPS, it applies `2x - 1` to the raw predictions and references and uses AlexNet v0.1. It averages each metric across the 15 pairs. The first run may download the AlexNet weights.

### Checkpoint evaluation

The previously recorded CPU run for `DECP_LOLv1.pth` produced **23.3666 dB PSNR**, **0.8452 SSIM**, and **0.0822 LPIPS**. The cause of the difference from Table 2 remains unverified.

The run used Python 3.10.20, PyTorch 2.6.0, torchvision 0.21.0, OpenCV 5.0.0, NumPy 2.2.6, scikit-image 0.25.2, and LPIPS 0.1.4.
