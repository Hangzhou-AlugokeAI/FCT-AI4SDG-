#!/usr/bin/env python3
"""Generate a synthetic RGB PNG for smoke-testing the inference CLI input path."""
from pathlib import Path
import cv2
import numpy as np


def main() -> None:
    out = Path(__file__).with_name("demo_sample.png")
    image = np.full((512, 512, 3), (104, 132, 86), dtype=np.uint8)
    cv2.rectangle(image, (0, 235), (511, 275), (65, 65, 65), -1)
    cv2.rectangle(image, (227, 0), (270, 511), (72, 72, 72), -1)
    for x, y, w, h in [(48, 48, 52, 36), (118, 55, 43, 58), (322, 60, 67, 45),
                       (55, 330, 66, 52), (335, 342, 54, 72), (402, 310, 50, 45)]:
        cv2.rectangle(image, (x, y), (x + w, y + h), (174, 158, 133), -1)
    if not cv2.imwrite(str(out), image):
        raise RuntimeError(f"Failed to write {out}")
    print(f"Wrote synthetic smoke-test image: {out}")


if __name__ == "__main__":
    main()
