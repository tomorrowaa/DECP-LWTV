"""Enhance a single low-light image or a folder of images."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from inference import (
    DEFAULT_WEIGHTS,
    DEVICE_CHOICES,
    list_images,
    load_model,
    predict,
    read_image,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input image or directory.")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Output directory.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    args = parser.parse_args()

    try:
        images = [args.input] if args.input.is_file() else list_images(args.input)
        outputs = [args.output / f"{source.stem}.png" for source in images]
        if len({path.name.casefold() for path in outputs}) != len(outputs):
            raise ValueError("Input images have duplicate stems and would share an output name.")
        sources = {source.resolve() for source in images}
        if any(output.resolve() in sources for output in outputs):
            raise ValueError("Choose an output directory that will not overwrite the input images.")

        model, device = load_model(args.weights, args.device)
        args.output.mkdir(parents=True, exist_ok=True)
        print(f"Enhancing {len(images)} image(s) on {device}.")
        for source, output in zip(images, outputs):
            prediction = predict(model, read_image(source), device)
            rgb = prediction[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            bgr = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            success, png = cv2.imencode(".png", bgr)
            if not success:
                raise ValueError(f"Cannot encode output image: {output}")
            output.write_bytes(png.tobytes())
        print(f"Saved {len(outputs)} PNG image(s) to {args.output.resolve()}")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
