"""Rasterize SVG masks and fill parts of an illustration that are normally hidden."""

import re

import cairo
import cv2
import numpy as np

from .layers import smoothstep

PATH_WORDS = re.compile(r'[MLCQZ]|-?\d+(?:\.\d+)?')
PATH_SIZE = {'M': 2, 'L': 2, 'C': 6, 'Q': 4}


def draw_matte(path, width, height, padding):
    """Rasterize the absolute move, line, and Bézier commands in rig.svg."""
    surface = cairo.ImageSurface(cairo.FORMAT_A8, width + 2 * padding, height + 2 * padding)
    pen = cairo.Context(surface)
    pen.translate(padding + 0.5, padding + 0.5)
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
    data = np.ndarray((surface.get_height(), surface.get_stride()), dtype=np.uint8, buffer=surface.get_data())
    # Extend only the original edge pixels where a cutout leaves the canvas.
    return cv2.copyMakeBorder(
        data[padding:padding + height, padding:padding + width],
        padding, padding, padding, padding, cv2.BORDER_REPLICATE,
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
        # The taller kernel carries vertical detail into newly exposed strips.
        colors = observed + colors * open_area
        for _ in range(24):
            propagated = cv2.GaussianBlur(colors, (5, 7), sigmaX=1.0, sigmaY=1.45)
            colors = observed + propagated * open_area
    return np.rint(colors).clip(0, 255).astype(np.uint8)


def limits(alpha, border):
    x, y, w, h = cv2.boundingRect(alpha)
    height, width = alpha.shape
    return (
        max(0, x - border), max(0, y - border),
        min(width, x + w + border), min(height, y + h + border),
    )


def isolate_dark_edges(source, sky, outline, key_area, threshold, padding):
    """Extract fine edges against the sky where indicated by the drawn cutout."""
    x0, y0, x1, y1 = limits(outline, 0)
    box = np.s_[y0:y1, x0:x1]
    reference = sky[box].astype(np.float32)
    delta = source[box].astype(np.float32) - reference
    strongest = np.max(np.abs(delta), axis=2)
    key = smoothstep((strongest - threshold) / 9.0)
    key = cv2.morphologyEx(key, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

    x = np.arange(x0 - padding, x1 - padding, dtype=np.float32)[None, :]
    y = np.arange(y0 - padding, y1 - padding, dtype=np.float32)[:, None]
    transition = key_area(x, y)
    opacity = 1 - (1 - key) * transition
    matte = outline.copy()
    matte[box] = np.rint(outline[box] * opacity)

    # The original edge pixels already contain sky. Remove that component before moving them.
    isolated = source.copy()
    isolated[box] = np.rint(reference + delta / np.maximum(opacity[:, :, None], 0.15)).clip(0, 255)
    return matte, isolated
