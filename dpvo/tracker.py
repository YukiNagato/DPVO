import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation


class DPVOTracker:
    """Track one sequence of undistorted BGR frames with fixed pinhole intrinsics."""

    def __init__(self, intrinsics, weights="dpvo.pth", *, config=None):
        """Accept (fx, fy, cx, cy) or a standard 3 x 3 camera matrix in pixels.

        weights is a DPVO checkpoint path. config optionally selects a YAML file.
        """
        camera = np.asarray(intrinsics, dtype=np.float32)
        if camera.shape == (3, 3):
            (fx, skew, cx), (yx, fy, cy), last_row = camera
            if not np.allclose([skew, yx], 0) or not np.allclose(last_row, [0, 0, 1]):
                raise ValueError("Expected a pinhole camera matrix with zero skew and last row [0, 0, 1]")
            camera = np.array([fx, fy, cx, cy], dtype=np.float32)
        if camera.shape != (4,) or not np.isfinite(camera).all() or np.any(camera[:2] <= 0):
            raise ValueError("Expected finite (fx, fy, cx, cy) with positive focal lengths")
        self._camera = torch.tensor(camera)
        self._weights = os.fspath(weights)
        self._config = config
        self._slam = None
        self._shape = None
        self._poses = None

    @torch.no_grad()
    def __call__(self, image: np.ndarray, mask: np.ndarray | None = None) -> None:
        """Add a uint8 H x W x 3 image. True in the aligned bool mask means dynamic."""
        if self._poses is not None:
            raise RuntimeError("This trajectory has been finalized")
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("image must be a uint8 NumPy array")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must have shape (H, W, 3)")
        h, w = image.shape[:2]
        if self._shape is not None and (h, w) != self._shape:
            raise ValueError(f"Expected frame size {self._shape}, got {(h, w)}")
        if mask is not None:
            if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
                raise TypeError("mask must be a bool NumPy array")
            if mask.shape != (h, w):
                raise ValueError(f"Expected mask shape {(h, w)}, got {mask.shape}")

        # Match the demo's bottom/right crop. The principal point stays in place.
        ht, wd = h - h % 16, w - w % 16
        if min(ht, wd) == 0:
            raise ValueError("Frames must be at least 16 pixels in each dimension")
        if self._slam is None:
            from .config import cfg
            from .dpvo import DPVO

            settings = cfg.clone()
            if self._config is not None:
                settings.merge_from_file(os.fspath(self._config))
            self._camera = self._camera.cuda()
            self._slam = DPVO(settings, self._weights, ht=ht, wd=wd)
            self._shape = (h, w)

        frame = torch.from_numpy(np.ascontiguousarray(image[:ht, :wd])).permute(2, 0, 1).cuda()
        if mask is not None:
            mask = np.ascontiguousarray(mask[:ht, :wd])
        self._slam(self._slam.counter, frame, self._camera, mask=mask)

    @torch.no_grad()
    def finish(self) -> np.ndarray:
        """Return float32 camera-to-world matrices with shape (N, 4, 4) in input order."""
        if self._poses is None:
            if self._slam is None:
                self._poses = np.empty((0, 4, 4), dtype=np.float32)
            else:
                trajectory, _ = self._slam.terminate()  # tx, ty, tz, qx, qy, qz, qw
                poses = np.tile(np.eye(4, dtype=np.float32), (len(trajectory), 1, 1))
                poses[:, :3, :3] = Rotation.from_quat(trajectory[:, 3:]).as_matrix()
                poses[:, :3, 3] = trajectory[:, :3]
                self._poses = poses
                self._slam = None
        return self._poses.copy()
