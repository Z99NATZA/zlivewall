"""Extract Bianca's layers and paint the regions revealed by their motion."""

import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from engine.layers import read_image, smoothstep, write_image
from engine.mattes import draw_matte, extend_pixels, isolate_dark_edges, limits, paint_background

from .settings import CROWN_TIP, HEIGHT, LAYERS, PADDING, PIECES, ROOT, SOURCE, WIDTH

SKY_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
STRAND_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
OVERLAP_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def right_hair_key(x, y):
    """Keep the solid temple hair opaque and recover the separate strand outside it."""
    mass = np.interp(y, (205, 219, 224, 234, 244, 254, 264, 274, 284, 294, 302),
                     (924, 929, 934, 942, 950, 955, 965, 975, 984, 993, 1000))
    return smoothstep((x - mass + 1) / 2.5) * smoothstep((y - 205) / 10) * smoothstep((310 - y) / 9)


def crown_edge_key(x, y):
    """Keep traced spires and openings stable while keying the looser lower edges."""
    traced_top = 1 - smoothstep((y - 111) / 15)
    left_arch = (1 - smoothstep((x - 697) / 13)) * smoothstep((y - 71) / 12)
    right_arch = smoothstep((x - 836) / 12) * smoothstep((y - 95) / 15)
    arch = np.maximum(left_arch, right_arch)
    return smoothstep((176 - y) / 27) * (1 - 0.88 * traced_top * (1 - arch))


def highlight_crown_bridge(colors, alpha, origin):
    """Carry the silver edge of the small thorn across the reshaped upper band."""
    x0, y0 = origin
    x = np.arange(747, 795, dtype=np.float32)[None, :]
    y = np.arange(51, 89, dtype=np.float32)[:, None]
    left, top = 747 + PADDING - x0, 51 + PADDING - y0
    height, width = y.size, x.size
    area = np.s_[top:top + height, left:left + width]
    above = alpha[top - 2:top + height - 2, left:left + width]
    rim = np.maximum(alpha[area].astype(np.float32) - above, 0) / 255
    fade = smoothstep((x - 747) / 6) * smoothstep((795 - x) / 8) * smoothstep((89 - y) / 5)
    weight = (0.55 * rim * fade)[:, :, None]
    silver = np.array((155, 144, 136), dtype=np.float32)
    colors[area] = np.rint(colors[area] * (1 - weight) + silver * weight)


def continue_wing(sky, source, arm):
    """Continue stationary feather edges into the strip exposed by the moving forearm."""
    top, bottom = 133, 384
    left, right = 500, 683
    # Ignore the ornament tip when measuring the forearm edge.
    rows = np.arange(132, 400)
    arm_start = 507
    arm_rows = arm[rows + PADDING, arm_start + PADDING:PADDING + WIDTH]
    edge = (arm_start + np.argmax(arm_rows >= 128, axis=1)).astype(np.float32)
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


def restore_wing_below_wrist(sky, source):
    """Remove the stationary ornament ghost while carrying the same feather edge through it."""
    left, top, right, bottom = 474, 127, 519, 164
    y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
    edge_x = (450, 460, 470, 480, 490, 500, 510, 520)
    edge_y = (127.5, 131.5, 134.5, 138.5, 142.0, 145.5, 150.5, 156.0)
    donor_x = np.clip(x - 22, 452, 474)
    from_edge = y - np.interp(x, edge_x, edge_y)
    donor_y = from_edge + np.interp(donor_x, edge_x, edge_y)
    feather = cv2.remap(source, donor_x + PADDING, (donor_y + PADDING).astype(np.float32), cv2.INTER_LINEAR)
    weight = (smoothstep((x - left) / 10) * smoothstep((right - x) / 11)
              * smoothstep((from_edge + 9) / 6) * smoothstep((bottom - y) / 10))[:, :, None]
    box = np.s_[top + PADDING:bottom + PADDING, left + PADDING:right + PADDING]
    sky[box] = np.rint(sky[box] * (1 - weight) + feather * weight).clip(0, 255)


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


def shade_wrist_edge(colors, alpha, origin):
    """Continue the wrist paint and shading to the cutout edge at the wing."""
    left, top, right, bottom = 514, 110, 565, 209
    x0, y0 = origin
    y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
    area = np.s_[top + PADDING - y0:bottom + PADDING - y0,
                 left + PADDING - x0:right + PADDING - x0]
    edge = left + np.argmax(alpha[area] >= 128, axis=1)[:, None]
    depth = x - edge
    original = colors[area].astype(np.float32)

    # Carry paint from just inside the source wrist into the widened silhouette.
    paint_edge = np.interp(y, (154, 157, 160, 163, 166, 169, 173, 179),
                           (533, 539, 540, 541, 540, 539, 537.5, 538))
    donor_x = np.maximum(x, paint_edge + 1.5)
    wrist = cv2.remap(original, (donor_x - left).astype(np.float32), y - top, cv2.INTER_LINEAR)
    repaint = (smoothstep((paint_edge + 2 - x) / 2) * smoothstep((y - 153) / 4)
               * smoothstep((182 - y) / 10))[:, :, None]
    original += (wrist - original) * repaint

    luma = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    shadow = smoothstep((55 - luma) / 29)
    band = smoothstep((depth + 1.6) / 2.0) * smoothstep((10 - depth) / 8.0)
    sky_contact = smoothstep((y - top) / 12) * smoothstep((174 - y) / 13)
    sky_weight = (0.82 * shadow * band * sky_contact)[:, :, None]
    sky_tone = np.array((61, 52, 46), dtype=np.float32)
    shaded = original + (sky_tone - original) * sky_weight

    wing_contact = smoothstep((y - 156) / 13) * smoothstep((bottom - y) / 19)
    wing_shadow = smoothstep((91 - luma) / 46)
    wing_weight = (0.80 * wing_shadow * band * wing_contact)[:, :, None]
    wing_tone = np.array((116, 99, 86), dtype=np.float32)
    colors[area] = np.rint(shaded + (wing_tone - shaded) * wing_weight).clip(0, 255)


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


def restore_under_chest_lock(source, matte):
    """Recover the neck, skin, and cloth revealed by the long lock."""
    x0, y0, x1, y1 = limits(matte, 24)
    box = np.s_[y0:y1, x0:x1]
    original = source[box]
    repair_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    repair = cv2.dilate((matte[box] > 0).astype(np.uint8), repair_kernel)
    painted = cv2.inpaint(original, repair, 5, cv2.INPAINT_NS).astype(np.float32)
    y, x = np.mgrid[y0 - PADDING:y1 - PADDING, x0 - PADDING:x1 - PADDING].astype(np.float32)

    # Sample across the visible seams and carry their profiles through the covered sections.
    for rows, edges, width in (
        ((411, 423, 436, 446), (828, 840, 850, 856), 12),
        ((518, 530, 555, 584, 605, 625), (778, 786, 799, 812, 825, 839), 11),
    ):
        offset = x - np.interp(y, rows, edges).astype(np.float32)
        above = cv2.remap(original, offset + edges[0] + PADDING - x0,
                          np.full_like(y, rows[0] + PADDING - y0), cv2.INTER_LINEAR)
        below = cv2.remap(original, offset + edges[-1] + PADDING - x0,
                          np.full_like(y, rows[-1] + PADDING - y0), cv2.INTER_LINEAR)
        along = smoothstep((y - rows[0]) / (rows[-1] - rows[0]))[:, :, None]
        continued = above * (1 - along) + below * along
        weight = (repair * smoothstep((width - np.abs(offset)) / 8)
                  * smoothstep((y - rows[0]) / 7) * smoothstep((rows[-1] - y) / 7))
        painted += (continued - painted) * weight[:, :, None]

    restored = np.rint(painted).clip(0, 255).astype(np.uint8)
    return restored, box, repair.astype(bool)


def build_layers():
    original = read_image(SOURCE, cv2.IMREAD_COLOR)
    if original.shape[:2] != (HEIGHT, WIDTH):
        raise ValueError(f'{SOURCE.name} must be {WIDTH}×{HEIGHT}')
    source = cv2.copyMakeBorder(original, PADDING, PADDING, PADDING, PADDING, cv2.BORDER_REPLICATE)
    paths = ET.parse(ROOT / 'rig.svg').getroot()
    masks = {path.attrib['id']: draw_matte(path, WIDTH, HEIGHT, PADDING) for path in paths.iter() if path.tag.endswith('}path')}
    under_lock, lock_box, lock_repair = restore_under_chest_lock(source, masks['chest-lock'])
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
    restore_wing_below_wrist(sky, source)
    keyed_sources = {}
    for name, key_area, threshold in (
        ('crown', crown_edge_key, 2.4),
        ('reaching-arm', lambda _, y: smoothstep((291 - y) / 17), 2.4),
        ('head', right_hair_key, 6.0),
        ('underarm-cloth', lambda x, y: smoothstep((y - 581) / 10) * smoothstep((x - 1136) / 5), 2.4),
    ):
        masks[name], keyed_sources[name] = isolate_dark_edges(source, sky, masks[name], key_area, threshold, PADDING)

    LAYERS.mkdir(exist_ok=True)
    above = np.zeros(source.shape[:2], dtype=np.uint8)
    transforms = {}
    below_chest_lock = False
    for name in reversed(PIECES):
        matte = masks[name]
        x0, y0, x1, y1 = limits(matte, PADDING)
        box = np.s_[y0:y1, x0:x1]
        alpha = matte[box]
        layer_source = keyed_sources.get(name, source)
        repair = lock_repair & (matte[lock_box] > 0)
        if below_chest_lock and np.any(repair):
            layer_source = layer_source.copy()
            layer_source[lock_box][repair] = under_lock[repair]
        cropped = layer_source[box]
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
        if name == 'crown':
            highlight_crown_bridge(cutout, alpha, (x0, y0))
        elif name == 'raised-arm':
            remove_arm_dash(cutout, (x0, y0))
            shade_wrist_edge(cutout, alpha, (x0, y0))
        elif name in ('rear-hair', 'left-lock-low'):
            continue_lower_hair(cutout, cropped, known, covered, (x0, y0), name)
        write_image(LAYERS / f'{name}.png', np.dstack((cutout, alpha)))
        transforms[name] = [x0, y0]
        if name == 'chest-lock':
            # Lower layers use the repaired paint beneath this strand.
            below_chest_lock = True
        else:
            above = cv2.max(above, matte)

    write_image(LAYERS / 'background.png', sky)
    (LAYERS / 'positions.json').write_text(json.dumps(transforms, indent=2) + '\n')
