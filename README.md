# DECP-LWTV

Decoupled Exponential Correction Prior and Luminance-Weighted Total Variation Loss for Compact Low-Light Image Enhancement.

PyTorch inference and evaluation code for a lightweight low-light image enhancement model. The model uses HSV exposure correction, the original RGB image, and Lab-space CLAHE as its nine-channel input. The network has 377,430 parameters and uses depthwise separable convolutions, Efficient Channel Attention, and a residual connection from the exposure prior.

This release provides inference and evaluation code and pretrained weights. Training code and the loss implementation are not included.

## Installation

Run the commands from the repository root in a Python environment. Python 3.10 was used for the results below.

```bash
python -m pip install -r requirements.txt
```

For CUDA inference, install the PyTorch and torchvision builds for your platform using the official installer. Both scripts accept `--device auto`, `--device cuda`, and `--device cpu`. The default, `auto`, selects CUDA when available and CPU otherwise. [PyTorch installation](https://pytorch.org/get-started/locally/)

## Pretrained checkpoint

The included [DECP_LOLv1.pth](weights/DECP_LOLv1.pth) checkpoint is the epoch-3000 model trained on LOLv1 with masked TV loss weighted by 0.005. Both scripts use this checkpoint by default. Pass `--weights PATH` to load a compatible checkpoint.

SHA-256: `5e24ad2c567d410c5ec65e37b65bf213bc633e375a85633233d7f731a7a40d92`

## Enhance images

```bash
python test.py --input path/to/low_light.png --output results/single
python test.py --input path/to/low_light_images --output results/batch
```

Folder inference reads images directly inside the input directory. The script saves lossless PNGs with the input image stems and original dimensions.

## Evaluate on LOLv1

Place the 15 paired test images in separate low-light and reference directories. Each pair must share the same filename and dimensions. With the original dataset layout, use the `eval15/low` and `eval15/high` folders. [LOL dataset and paper](https://daooshee.github.io/BMVC2018website/)

```bash
python evaluate.py --input path/to/LOLdataset/eval15/low --target path/to/LOLdataset/eval15/high
```

The evaluator uses full-resolution RGB images in their original orientation. PSNR and SSIM use floating-point predictions clipped to `[0, 1]`. LPIPS uses the AlexNet v0.1 model and applies the `2x - 1` transform to the raw predictions and references. The evaluator averages each metric over the image pairs. The first evaluation may download the pretrained AlexNet backbone into the PyTorch cache.

| Checkpoint | Test split | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: |
| DECP-LWTV, epoch 3000 | LOLv1, 15 pairs | 23.3666 dB | 0.8452 | 0.0822 |

Measured on CPU with Python 3.10.20, PyTorch 2.6.0, torchvision 0.21.0, OpenCV 5.0.0, NumPy 2.2.6, scikit-image 0.25.2, and LPIPS 0.1.4.
