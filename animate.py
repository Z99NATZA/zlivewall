#!/usr/bin/env python3
"""Build cutouts from the hand-drawn mattes and animate them over a clean background."""

import argparse
from dataclasses import dataclass
import json
from math import cos, sin, tau
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import cairo
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'assets' / 'bianca_03.png'
LAYERS = ROOT / 'layers'
MANIFEST = LAYERS / 'positions.json'
WIDTH, HEIGHT = 1672, 941
PADDING = 36
FPS = 60
DURATION = 12.8
SIZE = (WIDTH + 2 * PADDING, HEIGHT + 2 * PADDING)
PIECES = (
    'rear-hair', 'right-lock', 'cloak', 'underarm-cloth', 'left-lock-high', 'left-lock-mid',
    'left-lock-low', 'torso', 'raised-arm', 'head', 'crown', 'reaching-arm',
    'front-lock', 'bird-front',
)
PATH_WORDS = re.compile(r'[MLCQZ]|-?\d+(?:\.\d+)?')
PATH_SIZE = {'M': 2, 'L': 2, 'C': 6, 'Q': 4}
SKY_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
STRAND_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
OVERLAP_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
CROWN_TIP = (628, 242, 716, 292)
CROWN_ARM_CONTACT = (625, 224, 705, 295)
cv2.setNumThreads(2)


def read_image(path, flags=cv2.IMREAD_UNCHANGED):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise RuntimeError(f'Could not read {path}')
    return image


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f'Could not write {path}')


def draw_matte(path):
    """Rasterize the absolute move, line, and Bézier commands in rig.svg."""
    surface = cairo.ImageSurface(cairo.FORMAT_A8, *SIZE)
    pen = cairo.Context(surface)
    pen.translate(PADDING + 0.5, PADDING + 0.5)
    if path.get('fill-rule') == 'evenodd':
        pen.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
    tokens = PATH_WORDS.findall(path.attrib['d'])
    index = 0
    command = None
    while index < len(tokens):
        word = tokens[index]
        if word.isalpha():
            command = word
            index += 1
        if command == 'Z':
            pen.close_path()
            continue
        length = PATH_SIZE[command]
        coord = list(map(float, tokens[index:index + length]))
        index += length
        if command == 'M':
            pen.move_to(*coord)
            command = 'L'
        elif command == 'L':
            pen.line_to(*coord)
        elif command == 'C':
            pen.curve_to(*coord)
        else:
            x, y = pen.get_current_point()
            qx, qy, end_x, end_y = coord
            pen.curve_to(
                x + (qx - x) * 2 / 3, y + (qy - y) * 2 / 3,
                end_x + (qx - end_x) * 2 / 3, end_y + (qy - end_y) * 2 / 3,
                end_x, end_y,
            )
    pen.fill()
    surface.flush()
    data = np.ndarray((SIZE[1], surface.get_stride()), dtype=np.uint8, buffer=surface.get_data())
    # Extend only the original edge pixels where a cutout leaves the canvas.
    return cv2.copyMakeBorder(
        data[PADDING:-PADDING, PADDING:PADDING + WIDTH],
        PADDING, PADDING, PADDING, PADDING, cv2.BORDER_REPLICATE,
    )


def extend_pixels(source, known, area):
    """Extend a piece's own paint into the part normally hidden by other pieces."""
    if not np.any(known):
        raise ValueError('Cutout has no unoccluded source pixels')
    missing = (~known).astype(np.uint8)
    distance, labels = cv2.distanceTransformWithLabels(
        missing, cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    colors = np.zeros((int(labels.max()) + 1, 3), dtype=np.uint8)
    colors[labels[known]] = source[known]
    result = source.copy()
    needed = area & ~known
    result[needed] = colors[labels[needed]]
    edge = needed & (distance <= 22)
    soft = cv2.inpaint(result, edge.astype(np.uint8) * 255, 3, cv2.INPAINT_NS)
    result[edge] = soft[edge]
    return result


def paint_background(source, known):
    """Continue the surrounding scenery without sampling paints from the removed silhouette."""
    weights = known.astype(np.float32)
    observed = source * weights[:, :, None]
    pyramid = [(observed, weights)]
    while min(weights.shape) > 30:
        observed, weights = cv2.pyrDown(observed), cv2.pyrDown(weights)
        pyramid.append((observed, weights))

    colors = np.full_like(observed, np.mean(source[known], axis=0))
    for observed, weights in reversed(pyramid):
        height, width = weights.shape
        colors = cv2.resize(colors, (width, height), interpolation=cv2.INTER_LINEAR)
        open_area = 1 - weights[:, :, None]
        # The taller kernel continues the arches and vertical stonework inside a newly exposed strip.
        colors = observed + colors * open_area
        for _ in range(24):
            propagated = cv2.GaussianBlur(colors, (5, 7), sigmaX=1.0, sigmaY=1.45)
            colors = observed + propagated * open_area
    return np.rint(colors).clip(0, 255).astype(np.uint8)


def limits(alpha, border):
    x, y, w, h = cv2.boundingRect(alpha)
    return (
        max(0, x - border), max(0, y - border),
        min(SIZE[0], x + w + border), min(SIZE[1], y + h + border),
    )


def isolate_dark_edges(source, sky, outline, key_area, threshold):
    """Extract fine edges against the sky where indicated by the drawn cutout."""
    x0, y0, x1, y1 = limits(outline, 0)
    box = np.s_[y0:y1, x0:x1]
    reference = sky[box].astype(np.float32)
    delta = source[box].astype(np.float32) - reference
    strongest = np.max(np.abs(delta), axis=2)
    key = smoothstep((strongest - threshold) / 9.0)
    key = cv2.morphologyEx(key, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

    x = np.arange(x0 - PADDING, x1 - PADDING, dtype=np.float32)[None, :]
    y = np.arange(y0 - PADDING, y1 - PADDING, dtype=np.float32)[:, None]
    transition = key_area(x, y)
    opacity = 1 - (1 - key) * transition
    matte = outline.copy()
    matte[box] = np.rint(outline[box] * opacity)

    # The original edge pixels already contain sky. Remove that component before moving them.
    isolated = source.copy()
    isolated[box] = np.rint(reference + delta / np.maximum(opacity[:, :, None], 0.15)).clip(0, 255)
    return matte, isolated


def right_hair_key(x, y):
    """Keep the solid temple hair opaque and recover the separate strand outside it."""
    mass = np.interp(y, (205, 219, 224, 234, 244, 254, 264, 274, 284, 294, 302),
                     (924, 929, 934, 942, 950, 955, 965, 975, 984, 993, 1000))
    return smoothstep((x - mass + 1) / 2.5) * smoothstep((y - 205) / 10) * smoothstep((310 - y) / 9)


def continue_wing(sky, source, arm):
    """Continue stationary feather edges into the strip exposed by the moving forearm."""
    top, bottom = 133, 384
    left, right = 500, 683
    # The hanging wrist ornament above this range has a separate contour.
    rows = np.arange(132, 400)
    arm_rows = arm[rows + PADDING, PADDING:PADDING + WIDTH]
    edge = np.argmax(arm_rows >= 128, axis=1).astype(np.float32)
    edge = cv2.GaussianBlur(edge[None, :], (5, 1), 0.8).ravel()
    y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
    offset = x - np.interp(y, rows, edge)
    reach = np.maximum(0, offset + 2.8)

    # The upper fan and the long lower feathers meet the arm at different angles.
    slope = np.interp(y, (133, 154, 191, 211, 250, 282, 304, 340, 380),
                         (0.43, 0.45, 0.18, -0.42, -0.56, -0.28, 0.35, 0.53, 0.50))
    sample_y = np.maximum(rows[0], y - reach * slope)
    sample_x = np.interp(sample_y, rows, edge) - 2.8 - 0.22 * reach
    continued = cv2.remap(source, (sample_x + PADDING).astype(np.float32),
                           (sample_y + PADDING).astype(np.float32), cv2.INTER_LINEAR)
    box = np.s_[top + PADDING:bottom + PADDING, left + PADDING:right + PADDING]
    feather = smoothstep((offset + 4.6) / 3.0)[:, :, None]
    repair = source[box] * (1 - feather) + continued * feather
    amount = (smoothstep((offset + 21) / 7) * smoothstep((25 - offset) / 9)
              * smoothstep((y - top) / 12) * smoothstep((bottom - y) / 20))[:, :, None]
    plate = sky[box] * (1 - amount) + repair * amount

    # At the wrist, extend the wing's leading edge using a clean section of the same feather.
    profile_x = (500, 510, 520, 530, 535, 547, 567, 683)
    profile_y = (146.4, 151.2, 156.6, 162.3, 166.3, 174.8, 188.7, 266.0)
    donor_x = np.clip(505 + 0.45 * (x - 525), 504, 517)
    donor_y = y - np.interp(x, profile_x, profile_y) + np.interp(donor_x, profile_x, profile_y)
    leading_edge = cv2.remap(source, (donor_x + PADDING).astype(np.float32),
                              (donor_y + PADDING).astype(np.float32), cv2.INTER_LINEAR)
    joint = (smoothstep((x - 523) / 10) * smoothstep((564 - x) / 9)
             * smoothstep((y - 145) / 8) * smoothstep((185 - y) / 10))[:, :, None]
    sky[box] = np.rint(plate * (1 - joint) + leading_edge * joint).clip(0, 255)


def remove_arm_dash(colors, origin):
    """Repaint the short dark stroke between the forearm shading and its silver trim."""
    left, top, right, bottom = (632, 239, 653, 267)
    x0, y0 = origin
    y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
    center = np.interp(y, (239, 243, 246, 250, 254, 258, 262, 266),
                       (636.5, 637.7, 638.6, 640.4, 642.2, 644.1, 646.1, 647.8))
    donor = cv2.remap(colors, (x + PADDING - x0 - 7).astype(np.float32),
                      (y + PADDING - y0).astype(np.float32), cv2.INTER_LINEAR).astype(np.float32)
    area = np.s_[top + PADDING - y0:bottom + PADDING - y0,
                 left + PADDING - x0:right + PADDING - x0]
    original = colors[area].astype(np.float32)
    difference = cv2.cvtColor(donor - original, cv2.COLOR_BGR2GRAY)
    stroke = smoothstep((3.9 - np.abs(x - center)) / 1.8)
    ends = smoothstep((y - 239.5) / 3.5) * smoothstep((266 - y) / 3.2)
    weight = (stroke * ends * smoothstep((difference - 2.5) / 20))[:, :, None]
    colors[area] = np.rint(original * (1 - weight) + donor * weight).clip(0, 255)


def continue_lower_hair(colors, source, known, hidden, origin, name):
    """Extend hair along the painted strands where the wing or another lock covers it."""
    x0, y0 = origin
    left, top = max(305 + PADDING, x0), max(612 + PADDING, y0)
    right, bottom = min(520 + PADDING, x0 + colors.shape[1]), min(759 + PADDING, y0 + colors.shape[0])
    area = np.s_[top - y0:bottom - y0, left - x0:right - x0]
    y, x = np.mgrid[area].astype(np.float32)
    if name == 'rear-hair':
        slope = -0.84
    else:
        slope = np.interp(x + x0 - PADDING, (305, 370, 423, 453, 495, 520),
                          (0.66, 0.42, 0.17, -0.08, -0.42, -0.65)).astype(np.float32)
    valid = cv2.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8))
    targets = hidden[area]
    total = np.zeros_like(colors[area], dtype=np.float32)
    weight = np.zeros_like(x)
    for direction in (-1, 1):
        pending = targets.copy()
        for distance in range(2, 57):
            moved_x = x + direction * distance
            moved_y = y + direction * distance * slope
            hit = pending & (cv2.remap(valid, moved_x, moved_y, cv2.INTER_NEAREST) != 0)
            if not np.any(hit):
                continue
            sample = cv2.remap(source, moved_x, moved_y, cv2.INTER_LINEAR)
            total[hit] += sample[hit] / distance
            weight[hit] += 1 / distance
            pending[hit] = False
            if not np.any(pending):
                break
    influence = smoothstep(weight * 24) * 0.92
    estimate = cv2.GaussianBlur(total, (5, 5), 0.95)
    density = cv2.GaussianBlur(weight, (5, 5), 0.95)
    estimate /= np.maximum(density[:, :, None], 0.001)
    colors[area] = np.rint(colors[area] * (1 - influence[:, :, None]) + estimate * influence[:, :, None]).clip(0, 255)


def build_layers():
    original = read_image(SOURCE, cv2.IMREAD_COLOR)
    if original.shape[:2] != (HEIGHT, WIDTH):
        raise ValueError(f'{SOURCE.name} must be {WIDTH}×{HEIGHT}')
    source = cv2.copyMakeBorder(original, PADDING, PADDING, PADDING, PADDING, cv2.BORDER_REPLICATE)
    paths = ET.parse(ROOT / 'rig.svg').getroot()
    masks = {path.attrib['id']: draw_matte(path) for path in paths.iter() if path.tag.endswith('}path')}
    foreground = np.maximum.reduce([masks[name] for name in PIECES if name != 'bird-front'])
    cleanup = np.maximum.reduce([mask for name, mask in masks.items() if name.startswith('scene-')])
    strands = np.maximum.reduce([masks[name] for name in PIECES if name.startswith('left-lock') or name == 'right-lock'])
    detail = cv2.max(strands, masks['crown'])
    cleared = np.maximum.reduce((cv2.dilate(foreground, SKY_KERNEL), cv2.dilate(detail, STRAND_KERNEL), cleanup))
    cleared = cv2.morphologyEx(cleared, cv2.MORPH_CLOSE, SKY_KERNEL)
    outside = (cleared < 7).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
    # Reject small source-color islands trapped between pieces, often fine strokes outside the mattes.
    known = (outside > 0) & (stats[labels, cv2.CC_STAT_AREA] > 1100)
    sky = paint_background(source, known)
    continue_wing(sky, source, masks['raised-arm'])
    keyed_sources = {}
    for name, key_area, threshold in (
        ('crown', lambda _, y: smoothstep((176 - y) / 27), 2.4),
        ('reaching-arm', lambda _, y: smoothstep((291 - y) / 17), 2.4),
        ('head', right_hair_key, 6.0),
    ):
        masks[name], keyed_sources[name] = isolate_dark_edges(source, sky, masks[name], key_area, threshold)

    LAYERS.mkdir(exist_ok=True)
    above = np.zeros(source.shape[:2], dtype=np.uint8)
    transforms = {}
    for name in reversed(PIECES):
        matte = masks[name]
        x0, y0, x1, y1 = limits(matte, PADDING)
        box = np.s_[y0:y1, x0:x1]
        alpha = matte[box]
        cropped = keyed_sources.get(name, source)[box]
        hidden = cv2.dilate(above[box], OVERLAP_KERNEL) > 40
        if name == 'head':
            # Preserve shared crown paint except beneath the retucked lower tip.
            left, top, right, bottom = CROWN_TIP
            x = np.arange(x0, x1)[None, :] - PADDING
            y = np.arange(y0, y1)[:, None] - PADDING
            tip = (x >= left) & (x < right) & (y >= top) & (y < bottom)
            hidden &= (masks['crown'][box] < 128) | tip
        known = (alpha > 175) & ~hidden
        covered = (alpha > 0) & hidden
        cutout = extend_pixels(cropped, known, covered)
        if name == 'raised-arm':
            remove_arm_dash(cutout, (x0, y0))
        elif name in ('rear-hair', 'left-lock-low'):
            continue_lower_hair(cutout, cropped, known, covered, (x0, y0), name)
        write_image(LAYERS / f'{name}.png', np.dstack((cutout, alpha)))
        transforms[name] = [x0, y0]
        above = cv2.max(above, matte)

    write_image(LAYERS / 'background.png', sky)
    MANIFEST.write_text(json.dumps(transforms, indent=2) + '\n')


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

    def rigid(self, dx, dy, angle=0, pivot=(0, 0), vertical_scale=1, pixels=None):
        center = (pivot[0] + PADDING - self.x, pivot[1] + PADDING - self.y)
        transform = cv2.getRotationMatrix2D(center, angle, 1)
        transform[1, :2] *= vertical_scale
        transform[1, 2] = transform[1, 2] * vertical_scale + center[1] * (1 - vertical_scale)
        transform[:, 2] += (dx, dy)
        source = self.pixels if pixels is None else pixels
        return cv2.warpAffine(source, transform, source.shape[1::-1], flags=cv2.INTER_LINEAR)

    def region(self, bounds):
        left, top, right, bottom = bounds
        x, y = self.x - PADDING, self.y - PADDING
        return np.s_[top - y:bottom - y, left - x:right - x]


def tuck_crown_tip(crown):
    """Shape the lower crown point once so it extends beneath the arm."""
    left, top, right, bottom = CROWN_TIP
    y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
    weight = smoothstep((y - 244) / 28) * smoothstep((712 - x) / 31)
    mapped_x = x + PADDING - crown.x + 12.5 * weight
    mapped_y = y + PADDING - crown.y - 2.5 * weight
    crown.pixels[crown.region(CROWN_TIP)] = cv2.remap(crown.pixels, mapped_x, mapped_y, cv2.INTER_LINEAR)


def occlude_crown(crown, crown_pose, arm, arm_pose):
    """Use the raised arm's posed alpha to cover the crown at the contact."""
    tip = crown_pose[crown.region(CROWN_ARM_CONTACT)]
    coverage = arm_pose[arm.region(CROWN_ARM_CONTACT)][:, :, 3:4].astype(np.uint16)
    tip[:] = (tip.astype(np.uint16) * (255 - coverage) + 127) // 255


class Hair:
    def __init__(self, cutout, root, length, direction):
        self.cutout = cutout
        y, x = np.indices(cutout.pixels.shape[:2], dtype=np.float32)
        source_x = x + cutout.x - PADDING
        source_y = y + cutout.y - PADDING
        coordinate = source_y if direction == 'down' else source_x
        u = (root - coordinate) if direction == 'left' else (coordinate - root)
        self.bend = smoothstep(u / length).astype(np.float32)
        self.edge_hold = smoothstep((HEIGHT - 1 - source_y) / 56) if direction == 'right' else 1
        self.x = x
        self.y = y

    def move(self, dx, dy, curl_x, curl_y):
        # The root follows its attachment. Only this cutout's free end bends.
        map_x = self.x - self.edge_hold * (dx + self.bend * curl_x)
        map_y = self.y - self.edge_hold * (dy + self.bend * curl_y)
        return cv2.remap(self.cutout.pixels, map_x, map_y, cv2.INTER_LINEAR)


class BlinkTrack:
    """Apply the registered v3 eyelids in the v4 head's local coordinates."""

    def __init__(self, head):
        with np.load(ROOT / 'blink-v3.npz') as archive:
            self.region = head.region(archive['box'])
            self.tracks = ((2.45, archive['first']), (8.60, archive['second']))

    def paint(self, pixels, time):
        for start, frames in self.tracks:
            position = (time % DURATION - start) * FPS
            if not 0 <= position < len(frames) - 1:
                continue
            index = int(position)
            fraction = position - index
            delta = frames[index] * (1 - fraction) + frames[index + 1] * fraction
            painted = pixels.copy()
            colors = painted[self.region][:, :, :3]
            colors[:] = np.rint(colors + delta).clip(0, 255)
            return painted
        return pixels


class Animation:
    def __init__(self):
        locations = json.loads(MANIFEST.read_text())
        self.background = read_image(LAYERS / 'background.png')
        self.pieces = {
            name: Cutout(premultiply(read_image(LAYERS / f'{name}.png')), *locations[name])
            for name in PIECES
        }
        tuck_crown_tip(self.pieces['crown'])
        self.strands = {
            name: Hair(self.pieces[name], root, length, direction)
            for name, root, length, direction in (
                ('left-lock-high', 620, 218, 'left'), ('left-lock-mid', 595, 283, 'left'),
                ('left-lock-low', 557, 273, 'left'), ('right-lock', 1115, 445, 'right'),
                ('front-lock', 557, 318, 'down'),
            )
        }
        self.blink = BlinkTrack(self.pieces['head'])

    def frame(self, time):
        phase = tau * (time % DURATION) / DURATION
        breath = (1 - cos(3 * phase)) / 2
        dx = 1.10 * sin(phase) + 0.48 * sin(2 * phase)
        head_dx = dx + 0.50 * sin(2 * phase - 0.26)
        head_y = -12.7 * breath + 0.55 * sin(3 * phase - 0.35)
        head_tilt = 0.34 * sin(3 * phase - 0.33) + 0.12 * sin(phase)
        wave = 2 * phase
        pose = {
            'rear-hair': (dx * 0.48, 0, 0, (778, 924), 1 + 0.020 * breath),
            'cloak': (dx * 0.72, 0, 0, (769, 847), 1 + 0.022 * breath),
            'underarm-cloth': (dx, 0, 0, (1174, 841), 1 + 0.027 * breath),
            'torso': (dx, 0, 0, (921, 834), 1 + 0.029 * breath),
            'raised-arm': (dx * 0.75, -12.5 * breath, 0.43 * sin(3 * phase - 0.48), (692, 391)),
            'head': (head_dx, head_y, head_tilt, (841, 390)),
            'crown': (head_dx, head_y, head_tilt, (841, 390)),
            'reaching-arm': (dx, -12.2 * breath, -0.34 * sin(3 * phase + 0.33), (1168, 397)),
        }
        curls = {
            'left-lock-high': (dx * 0.8, -10.9 * breath, 2.8 * sin(wave - 0.31), 11.5 * sin(wave - 0.42)),
            'left-lock-mid': (dx * 0.8, -9.7 * breath, 3.5 * sin(wave - 0.60), 15.5 * sin(wave - 0.75) + 2.7 * sin(3 * phase)),
            'left-lock-low': (dx * 0.8, -8.7 * breath, 4.7 * sin(wave - 0.93), 17.5 * sin(wave - 1.08) + 2.6 * sin(3 * phase - 0.35)),
            'right-lock': (dx * 0.65, -5.5 * breath, 3.0 * sin(wave - 0.95), 9.0 * sin(wave - 1.12)),
            'front-lock': (dx * 0.72, -8.4 * breath, 6.2 * sin(wave - 1.00), 7.9 * sin(wave - 1.25)),
        }
        canvas = self.background.copy()
        arm = self.pieces['raised-arm']
        raised = arm.rigid(*pose['raised-arm'])
        for name, piece in self.pieces.items():
            if name in curls:
                motion = self.strands[name].move(*curls[name])
            elif name == 'raised-arm':
                motion = raised
            elif name == 'head':
                motion = piece.rigid(*pose[name], pixels=self.blink.paint(piece.pixels, time))
            elif name == 'crown':
                motion = piece.rigid(*pose[name])
                occlude_crown(piece, motion, arm, raised)
            elif name in pose:
                motion = piece.rigid(*pose[name])
            else:
                motion = piece.pixels
            blend(canvas, motion, piece.x, piece.y)
        return canvas[PADDING:-PADDING, PADDING:-PADDING].copy()


def encode(animation, destination, preview):
    fps = 24 if preview else FPS
    size = '960:540' if preview else '1920:1080'
    args = [
        'ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s', f'{WIDTH}x{HEIGHT}', '-framerate', str(fps), '-i', '-', '-an', '-filter_threads', '2',
        '-vf', f'scale={size}:flags=lanczos:out_color_matrix=bt709,setsar=1', '-c:v', 'libx264',
        '-threads', '5', '-crf', '16' if preview else '13', '-preset', 'veryfast' if preview else 'medium',
        '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-movflags', '+faststart', str(destination),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        for number in range(round(DURATION * fps)):
            process.stdin.write(animation.frame(number / fps).tobytes())
            if number % fps == fps - 1:
                print(f'{(number + 1) // fps}/{DURATION:g} s', flush=True)
        process.stdin.close()
        if process.wait():
            raise SystemExit(process.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('build', help='recreate the editable cutout PNGs from rig.svg')
    export = actions.add_parser('encode', help='export the wallpaper loop as MP4')
    export.add_argument('destination', type=Path)
    export.add_argument('--preview', action='store_true')
    still = actions.add_parser('frame', help='export one pose as PNG')
    still.add_argument('time', type=float)
    still.add_argument('destination', type=Path)
    args = parser.parse_args()
    if args.action == 'build':
        build_layers()
    elif args.action == 'encode':
        encode(Animation(), args.destination, args.preview)
    else:
        write_image(args.destination, Animation().frame(args.time))


if __name__ == '__main__':
    main()
