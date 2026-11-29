"""Instance colours and labels of the review pictures: they show which box is which, and change no geometry."""

import colorsys
import hashlib

import numpy as np
from PIL import Image, ImageDraw

OVERLAY_OPACITY = 0.35  # share of the instance colours in the overlay on the photograph
MIN_LABEL_PIXELS = 32  # an instance with fewer visible pixels gets no label


def instance_color(object_id):
    """A colour that depends only on the id, so an object keeps its colour over views and revisions."""
    hue = int.from_bytes(hashlib.sha256(object_id.encode()).digest()[:4], "big") / 2**32
    return np.rint(np.asarray(colorsys.hsv_to_rgb(hue, 0.65, 0.95)) * 255).astype(np.uint8)


def mask_boundary(mask):
    """The pixels of a mask that have a neighbour outside it."""
    interior = np.zeros_like(mask)
    interior[1:-1, 1:-1] = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    return mask & ~interior


def instance_review(result):
    """The render with every object in its instance colour and a darker outline."""
    rgb = result.rgb.copy()
    for index, object_id in enumerate(result.object_ids, 1):
        mask = result.instance == index
        color = instance_color(object_id)
        rgb[mask] = color
        rgb[mask_boundary(mask)] = np.rint(color * 0.45).astype(np.uint8)
    return rgb


def overlay_sheet(rgb, review_rgb, result, frame):
    """The instance colours over the photograph at its resolution, under a title bar, each id written inside the
    visible part of its instance."""
    width, height = rgb.size
    sheet = Image.new("RGB", (width, height + 28), "#202630")
    sheet.paste(Image.blend(rgb, Image.fromarray(review_rgb), OVERLAY_OPACITY), (0, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 7), f"Frame {frame} | instance overlay 35%", fill="white")
    for index, oid in enumerate(result.object_ids, 1):
        y, x = np.where(result.instance == index)
        if len(x) < MIN_LABEL_PIXELS:
            continue
        center = np.argmin((x - np.median(x)) ** 2 + (y - np.median(y)) ** 2)
        draw.text(
            (int(x[center]), int(y[center]) + 28), oid, fill="white", stroke_width=1, stroke_fill="#172635", anchor="mm"
        )
    return sheet
