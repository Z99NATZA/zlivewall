"""Bianca's breathing, hair, blink, and layer occlusion."""

from math import cos, sin, tau

import cv2
import numpy as np

from engine.layers import compose, load_cutouts, premultiply, read_image, smoothstep

from .settings import CROWN_ARM_CONTACT, CROWN_TIP, DURATION, FPS, HEIGHT, LAYERS, PADDING, PIECES, ROOT, WIDTH


def fit_crown_spire(crown, bounds, base, source_tip, target_tip):
    """Aim the painted shaft at the new tip while keeping its base in place."""
    left, top, right, bottom = bounds
    y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
    source_axis = np.subtract(source_tip, base, dtype=np.float32)
    target_axis = np.subtract(target_tip, base, dtype=np.float32)
    source_length = np.linalg.norm(source_axis)
    target_length = np.linalg.norm(target_axis)
    sx, sy = source_axis / source_length
    tx, ty = target_axis / target_length
    dx = x - base[0]
    dy = y - base[1]
    distance = dx * tx + dy * ty
    weight = smoothstep(distance / 12)
    cross = dy * tx - dx * ty

    original_distance = distance * source_length / target_length
    mapped_x = x - left + weight * (sx * original_distance - sy * cross - dx)
    mapped_y = y - top + weight * (sy * original_distance + sx * cross - dy)
    region = crown.pixels[crown.region(bounds)]
    fitted = cv2.remap(region, mapped_x, mapped_y, cv2.INTER_LINEAR)
    region[:] = fitted


def lower_crown_arch(crown):
    """Set the upper filigree lower between the long points, anchored above the hair."""
    bounds = (666, -PADDING, 882, 99)
    left, top, right, bottom = bounds
    y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
    shift = 9 * smoothstep((x - left) / 28) * smoothstep((right - x) / 28) * smoothstep((bottom - y) / 29)
    crown.pixels[crown.region(bounds)] = cv2.remap(
        crown.pixels, x + PADDING - crown.x, y + PADDING - crown.y - shift, cv2.INTER_LINEAR,
    )


def attach_crown_crest(crown):
    """Fit the front-view crest between the two painted side arches."""
    left, top, right, bottom = 656, -PADDING, 809, 134
    region = crown.pixels[crown.region((left, top, right, bottom))]
    y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
    joint = np.interp(x, (663, 682, 698, 716, 735, 745, 768, 781, 799),
                      (115, 125, 124, 115, 110, 103, 98, 88, 84))
    remove = smoothstep((x - 663) / 8) * smoothstep((800 - x) / 12) * smoothstep((joint - y) / 7)
    crest = premultiply(read_image(ROOT / 'assets' / 'crown-crest.png'))
    # Crop-local landmarks: central apex, left thorn, and the blue point over the brow.
    source = np.float32([(92, 4), (30, 133), (92, 248)])
    target = np.float32([(696, 16), (685, 78), (742, 107)]) - (left, top)
    transform = cv2.getAffineTransform(source, target.astype(np.float32))
    width, height = right - left, bottom - top
    fitted = cv2.warpAffine(crest, 2 * transform, (width * 2, height * 2))
    fitted = cv2.resize(fitted, (width, height), interpolation=cv2.INTER_AREA)
    under = (1 - remove) * (1 - fitted[:, :, 3] / 255)
    region[:] = np.rint(fitted + region * under[:, :, None]).clip(0, 255)


def set_crown_jewel(crown):
    """Seat the faceted stone in the existing chain setting above Bianca's brow."""
    jewel = premultiply(read_image(ROOT / 'assets' / 'crown-jewel.png'))
    height, width = jewel.shape[:2]
    setting = crown.pixels[crown.region((787, 218, 787 + width, 218 + height))]
    setting[:] = np.rint(jewel + setting * (1 - jewel[:, :, 3:4] / 255)).clip(0, 255)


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


class ChestLock:
    """Keep the root with the head and let the lower curl follow the chest."""

    def __init__(self, cutout):
        self.cutout = cutout
        y, x = np.indices(cutout.pixels.shape[:2], dtype=np.float32)
        self.grid = np.dstack((x, y))
        source_y = y + cutout.y - PADDING
        self.torso_weight = (0.82 * smoothstep((source_y - 415) / 145))[:, :, None]
        self.swing_weight = smoothstep((source_y - 424) / 107)
        self.lag = 0.62 * smoothstep((source_y - 424) / 155)
        self.pivot = np.float32((854 + PADDING - cutout.x, 428 + PADDING - cutout.y))

    def move(self, head_pose, torso_pose, phase):
        head = cv2.transform(self.grid, cv2.invertAffineTransform(self.cutout.pose_matrix(*head_pose)))
        torso = cv2.transform(self.grid, cv2.invertAffineTransform(self.cutout.pose_matrix(*torso_pose)))
        mapping = head + (torso - head) * self.torso_weight

        # Rotate the lower curl around the collar with a delay toward its tip.
        drift = 3.1 * np.sin(2 * phase - 0.62 - self.lag)
        breathing = 0.65 * np.sin(3 * phase - 0.4 - self.lag)
        angle = np.deg2rad((drift + breathing) * self.swing_weight, dtype=np.float32)
        sine, cosine = np.sin(angle), np.cos(angle)
        x, y = (mapping - self.pivot).transpose(2, 0, 1)
        map_x = self.pivot[0] + cosine * x - sine * y
        map_y = self.pivot[1] + sine * x + cosine * y
        return cv2.remap(self.cutout.pixels, map_x, map_y, cv2.INTER_LINEAR)


class UnderarmCloth:
    """Attach the upper seam to the arm and the lower folds to the torso."""

    def __init__(self, cutout):
        self.cutout = cutout
        y, x = np.indices(cutout.pixels.shape[:2], dtype=np.float32)
        self.grid = np.dstack((x, y))
        source_x = x + cutout.x - PADDING
        source_y = y + cutout.y - PADDING
        seam = np.interp(source_x, (1096, 1124, 1149, 1180, 1210, 1230),
                         (385, 407, 437, 422, 408, 396)).astype(np.float32)
        self.arm_weight = (1 - smoothstep((source_y - seam - 5) / 60))[:, :, None]

    def move(self, arm_pose, torso_pose):
        arm_inverse = cv2.invertAffineTransform(self.cutout.pose_matrix(*arm_pose))
        torso_inverse = cv2.invertAffineTransform(self.cutout.pose_matrix(*torso_pose))
        arm = cv2.transform(self.grid, arm_inverse)
        torso = cv2.transform(self.grid, torso_inverse)
        mapping = torso + (arm - torso) * self.arm_weight
        return cv2.remap(self.cutout.pixels, mapping, None, cv2.INTER_LINEAR)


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
        crown = self.pieces['crown']
        fit_crown_spire(crown, (796, 15, 869, 82), (830, 69), (854, 26), (855.5, 32))
        lower_crown_arch(crown)
        attach_crown_crest(crown)
        set_crown_jewel(crown)
        fit_crown_spire(crown, (586, 122, 665, 156), (658, 150), (605, 135), (602, 135))
        fit_crown_spire(crown, (909, 95, 989, 157), (920, 143), (972, 114), (971, 120))
        tuck_crown_tip(crown)
        self.underarm = UnderarmCloth(self.pieces['underarm-cloth'])
        self.chest_lock = ChestLock(self.pieces['chest-lock'])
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
            elif name == 'chest-lock':
                motion = self.chest_lock.move(pose['head'], pose['torso'], phase)
            elif name == 'underarm-cloth':
                motion = self.underarm.move(pose['reaching-arm'], pose['torso'])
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
