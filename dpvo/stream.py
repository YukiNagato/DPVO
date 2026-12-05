from itertools import chain
from pathlib import Path

import cv2
import numpy as np


def _prepare_frame(image, calib, mask_path, half_size):
    mask = None
    h, w = image.shape[:2]
    if mask_path is not None:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise ValueError(f"Could not read dynamic mask {mask_path}")
        if mask.shape != (h, w):
            raise ValueError(f"Expected a single-channel {h} x {w} mask at {mask_path}, got {mask.shape}")
        mask = (mask != 0).astype(np.uint8)

    fx, fy, cx, cy = calib[:4]
    if len(calib) > 4:
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        if mask is None:
            image = cv2.undistort(image, K, calib[4:])
        else:
            maps = cv2.initUndistortRectifyMap(K, calib[4:], None, K, (w, h), cv2.CV_32FC1)
            image = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR)
            mask = cv2.remap(mask, *maps, interpolation=cv2.INTER_NEAREST)

    intrinsics = np.array([fx, fy, cx, cy])
    if half_size:
        image = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        intrinsics *= 0.5
        if mask is not None:
            mask = cv2.resize(mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)

    h, w = image.shape[:2]
    h, w = h-h%16, w-w%16
    frame = (image[:h, :w], intrinsics)
    return frame if mask is None else (*frame, mask[:h, :w])


def image_stream(queue, imagedir, calib, stride, skip=0, maskdir=None):
    """Stream images with optional original-resolution, same-stem PNG masks."""
    calib = np.loadtxt(calib, delimiter=" ")
    img_exts = ["*.png", "*.jpeg", "*.jpg"]
    image_list = sorted(chain.from_iterable(Path(imagedir).glob(e) for e in img_exts))[skip::stride]

    for t, imfile in enumerate(image_list):
        image = cv2.imread(str(imfile))
        if image is None:
            raise ValueError(f"Could not read image {imfile}")
        mask_path = None if maskdir is None else Path(maskdir) / (imfile.stem + ".png")
        queue.put((t, *_prepare_frame(image, calib, mask_path, half_size=False)))

    queue.put((-1, None, None))


def video_stream(queue, imagedir, calib, stride, skip=0, maskdir=None):
    """Stream video with optional PNG masks named by zero-based source frame number."""
    calib = np.loadtxt(calib, delimiter=" ")
    cap = cv2.VideoCapture(str(imagedir))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video {imagedir}")

        for _ in range(skip):
            cap.read()

        t = 0
        while True:
            for _ in range(stride):
                ret, image = cap.read()
                if not ret:
                    break
            if not ret:
                break

            source_index = skip + (t + 1) * stride - 1
            mask_path = None if maskdir is None else Path(maskdir) / f"{source_index:06d}.png"
            queue.put((t, *_prepare_frame(image, calib, mask_path, half_size=True)))
            t += 1
    finally:
        cap.release()

    queue.put((-1, None, None))
