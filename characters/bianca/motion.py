"""Bianca's breathing, hair, blink, and layer occlusion."""

from math import cos, sin, tau

import cv2
import numpy as np

from engine.layers import compose, load_cutouts, read_image, smoothstep

from .settings import CROWN_ARM_CONTACT, CROWN_TIP, DURATION, FPS, HEIGHT, LAYERS, PADDING, PIECES, ROOT, WIDTH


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
    source_size = (WIDTH, HEIGHT)
    duration = DURATION
    fps = FPS

    def __init__(self):
        self.background = read_image(LAYERS / 'background.png')
        self.pieces = load_cutouts(LAYERS, PIECES, PADDING)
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
        return compose(self.background, self.posed_cutouts(time), PADDING)

    def posed_cutouts(self, time):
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
            yield piece, motion
