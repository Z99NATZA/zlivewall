"""Read, transform, and composite premultiplied image layers."""

from dataclasses import dataclass
import json

import cv2
import numpy as np

cv2.setNumThreads(2)


def read_image(path, flags=cv2.IMREAD_UNCHANGED):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise RuntimeError(f'Could not read {path}')
    return image


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f'Could not write {path}')


def blend(canvas, piece, x, y):
    height, width = canvas.shape[:2]
    h, w = piece.shape[:2]
    left, top, right, bottom = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
    if left >= right or top >= bottom:
        return
    target = canvas[top:bottom, left:right]
    foreground = piece[top - y:bottom - y, left - x:right - x]
    cover = cv2.cvtColor(255 - foreground[:, :, 3], cv2.COLOR_GRAY2BGR)
    cv2.add(cv2.multiply(target, cover, scale=1 / 255), foreground[:, :, :3], dst=target)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def premultiply(bgra):
    rgb = cv2.multiply(bgra[:, :, :3], cv2.cvtColor(bgra[:, :, 3], cv2.COLOR_GRAY2BGR), scale=1 / 255)
    return np.dstack((rgb, bgra[:, :, 3]))


@dataclass
class Cutout:
    pixels: np.ndarray
    x: int
    y: int
    padding: int

    def pose_matrix(self, dx, dy, angle=0, pivot=(0, 0), vertical_scale=1):
        center = (pivot[0] + self.padding - self.x, pivot[1] + self.padding - self.y)
        transform = cv2.getRotationMatrix2D(center, angle, 1)
        transform[1, :2] *= vertical_scale
        transform[1, 2] = transform[1, 2] * vertical_scale + center[1] * (1 - vertical_scale)
        transform[:, 2] += (dx, dy)
        return transform

    def rigid(self, dx, dy, angle=0, pivot=(0, 0), vertical_scale=1, pixels=None):
        transform = self.pose_matrix(dx, dy, angle, pivot, vertical_scale)
        source = self.pixels if pixels is None else pixels
        return cv2.warpAffine(source, transform, source.shape[1::-1], flags=cv2.INTER_LINEAR)

    def region(self, bounds):
        left, top, right, bottom = bounds
        x, y = self.x - self.padding, self.y - self.padding
        return np.s_[top - y:bottom - y, left - x:right - x]


def load_cutouts(directory, names, padding):
    locations = json.loads((directory / 'positions.json').read_text())
    return {
        name: Cutout(premultiply(read_image(directory / f'{name}.png')), *locations[name], padding)
        for name in names
    }


def compose(background, layers, padding):
    """Composite posed cutouts from back to front and crop away the working border."""
    canvas = background.copy()
    for cutout, pixels in layers:
        blend(canvas, pixels, cutout.x, cutout.y)
    height, width = canvas.shape[:2]
    return canvas[padding:height - padding, padding:width - padding].copy()
