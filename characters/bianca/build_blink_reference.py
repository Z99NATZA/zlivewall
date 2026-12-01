#!/usr/bin/env python3
"""Register the two v3 blinks to the original face and save just their color changes."""

import argparse
from pathlib import Path
from subprocess import PIPE, Popen

import cv2
import numpy as np

from engine.layers import read_image, smoothstep

from .settings import FPS, HEIGHT, ROOT, SOURCE, WIDTH

FACE = (700, 194, 950, 393)
EYES = (736, 236, 900, 324)
TRACKS = ((147, 190), (507, 552))
ANCHORS = (
    (735, 198, 893, 236), (719, 248, 752, 275), (798, 259, 833, 325),
    (759, 321, 894, 367), (883, 238, 917, 306), (747, 309, 832, 323),
)
EYELID_AREAS = (
    ((742, 309), (744, 293), (752, 282), (768, 273), (785, 271), (799, 274),
     (806, 282), (806, 294), (798, 304), (780, 312), (763, 319), (746, 318)),
    ((822, 277), (824, 265), (836, 250), (850, 242), (867, 239), (883, 239),
     (893, 243), (891, 258), (881, 272), (862, 278), (840, 283), (825, 282)),
)


def crop(rect, origin):
    x0, y0, x1, y1 = rect
    x, y = origin
    return np.s_[y0 - y:y1 - y, x0 - x:x1 - x]


def registered_eyes(video):
    x, y, right, bottom = FACE
    width, height = right - x, bottom - y
    original = read_image(SOURCE, cv2.IMREAD_COLOR)[y:bottom, x:right]
    reference = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    mouth_rect = (816, 323, 862, 352)
    mouth = reference[crop(mouth_rect, (x, y))]
    mask = np.zeros_like(reference)
    for anchor in ANCHORS:
        mask[crop(anchor, (x, y))] = 255
    frames = {i for first, last in TRACKS for i in range(first - 9, last + 10)}
    result = {}
    args = [
        'ffmpeg', '-nostdin', '-v', 'error', '-threads', '2', '-i', str(video), '-an',
        '-vf', f'scale={WIDTH}:{HEIGHT}:flags=lanczos,crop={width}:{height}:{x}:{y}:exact=1',
        '-frames:v', str(max(frames) + 1), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-',
    ]
    with Popen(args, stdout=PIPE) as decoder:
        for i, data in enumerate(iter(lambda: decoder.stdout.read(width * height * 3), b'')):
            if i not in frames:
                continue
            source = np.frombuffer(data, np.uint8).reshape(height, width, 3)
            gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
            _, _, _, match = cv2.minMaxLoc(cv2.matchTemplate(gray, mouth, cv2.TM_CCOEFF_NORMED))
            initial = np.float32([[1, 0, match[0] - (mouth_rect[0] - x)],
                                  [0, 1, match[1] - (mouth_rect[1] - y)]])
            shifted_mask = cv2.warpAffine(mask, initial, (width, height))
            score, affine = cv2.findTransformECC(
                reference, gray, initial, cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 0.00004), shifted_mask, 3,
            )
            if score < 0.99:
                raise ValueError(f'Cannot align the v3 face at {i / FPS:.3f} s (correlation {score:.3f})')
            aligned = cv2.warpAffine(source, affine, (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
            result[i] = aligned[crop(EYES, (x, y))].astype(np.float32)
        if decoder.wait():
            raise RuntimeError(f'Cannot decode {video}')
    if set(result) != frames:
        raise ValueError(f'{video} does not contain both reference blinks')
    return result


def eyelid_mask():
    x, y, right, bottom = EYES
    mask = np.zeros((bottom - y, right - x), np.uint8)
    for points in EYELID_AREAS:
        cv2.fillPoly(mask, [np.asarray(points, np.int32) - (x, y)], 255, cv2.LINE_AA)
    return cv2.GaussianBlur(mask.astype(np.float32) / 255, (11, 11), 1.65)


def blink_track(frames, first, last, matte, original):
    # Interpolating the open-eye reference on either side cancels alignment and color drift.
    before = np.median([frames[i] for i in range(first - 9, first - 1)], axis=0)
    after = np.median([frames[i] for i in range(last + 2, last + 10)], axis=0)
    delta = []
    for i in range(first, last + 1):
        fraction = (i - first) / (last - first)
        base = before * (1 - fraction) + after * fraction
        change = frames[i] - base
        correction = original - base
        color = cv2.GaussianBlur(correction, (9, 9), 1.8)
        # Replace the open-eye detail where the reference actually moves an edge.
        strength = smoothstep((np.max(np.abs(change), axis=2) - 4.8) / 17)
        strength = cv2.GaussianBlur(cv2.dilate(strength, np.ones((3, 3), np.uint8)), (5, 5), 0.9)
        clean = change - strength[:, :, None] * (correction - color)
        delta.append(cv2.GaussianBlur(clean, (3, 3), 0.48))
    delta = np.stack(delta)

    # Keep changes visible across nearby poses, discarding background and compression noise.
    envelope = np.quantile(np.max(np.abs(delta), axis=3), 0.8, axis=0)
    activity = cv2.dilate(smoothstep((envelope - 3.3) / 6.2), np.ones((3, 3), np.uint8))
    support = (matte * cv2.GaussianBlur(activity, (5, 5), 1.05))[:, :, None]
    samples = np.arange(len(delta), dtype=np.float32)
    fade = smoothstep(np.minimum(samples, len(delta) - 1 - samples) / 3)[:, None, None, None]
    adjacent = np.pad(delta, ((1, 1), (0, 0), (0, 0), (0, 0)), mode='edge')
    delta = 0.17 * adjacent[:-2] + 0.66 * adjacent[1:-1] + 0.17 * adjacent[2:]
    return np.rint(delta * support * fade).clip(-255, 255).astype(np.int16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('v3', type=Path)
    args = parser.parse_args()
    frames = registered_eyes(args.v3)
    matte = eyelid_mask()
    original = read_image(SOURCE, cv2.IMREAD_COLOR)[crop(EYES, (0, 0))].astype(np.float32)
    first, second = [blink_track(frames, start, end, matte, original) for start, end in TRACKS]
    output = ROOT / 'blink-v3.npz'
    np.savez_compressed(output, box=EYES, first=first, second=second)
    print(f'Saved {len(first)} and {len(second)} reference frames to {output}')


if __name__ == '__main__':
    main()
