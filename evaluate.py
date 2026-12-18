"""Report mean PSNR, SSIM, and AlexNet LPIPS for paired test images."""

import argparse
from pathlib import Path

import cv2
import lpips
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from inference import (
    DEFAULT_WEIGHTS,
    DEVICE_CHOICES,
    list_images,
    load_model,
    predict,
    read_image,
    rgb_tensor,
)


@torch.inference_mode()
def evaluate(model, device, inputs, target_dir):
    targets = {path.name: path for path in list_images(target_dir)}
    missing = [source.name for source in inputs if source.name not in targets]
    if missing:
        raise ValueError(f"Missing targets with matching filenames: {', '.join(missing)}")

    alex_lpips = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(device).eval()
    psnr_sum = ssim_sum = lpips_sum = 0.0
    for source in inputs:
        low = read_image(source)
        target = read_image(targets[source.name])
        if low.shape != target.shape:
            raise ValueError(
                f"Image sizes differ for {source.name}: {low.shape[:2]} vs {target.shape[:2]}"
            )

        prediction = predict(model, low, device)
        reference = rgb_tensor(target).unsqueeze(0).to(device)
        lpips_sum += alex_lpips(prediction * 2 - 1, reference * 2 - 1).item()

        pred_rgb = prediction[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        ref_rgb = reference[0].permute(1, 2, 0).cpu().numpy()
        psnr_sum += peak_signal_noise_ratio(ref_rgb, pred_rgb, data_range=1.0)
        ssim_sum += structural_similarity(ref_rgb, pred_rgb, data_range=1.0, channel_axis=-1)

    count = len(inputs)
    return psnr_sum / count, ssim_sum / count, lpips_sum / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Low-light image directory.")
    parser.add_argument("--target", type=Path, required=True, help="Reference image directory.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    args = parser.parse_args()

    try:
        inputs = list_images(args.input)
        model, device = load_model(args.weights, args.device)
        print(f"Evaluating {len(inputs)} image pair(s) on {device}.", flush=True)
        psnr, ssim, perceptual = evaluate(model, device, inputs, args.target)
        print(f"PSNR : {psnr:.4f} dB")
        print(f"SSIM : {ssim:.4f}")
        print(f"LPIPS: {perceptual:.4f}")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
