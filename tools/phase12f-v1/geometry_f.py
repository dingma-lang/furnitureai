"""Phase 11B image frame and inverse of the native OWLv2 pad-then-resize transform."""
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image


def _pixels(values, n):
    values = np.asarray(values)
    if values.shape != (n,) or values.dtype.kind not in 'iu':
        raise ValueError('Expected integer pixel coordinates')
    return tuple(map(int, values))


def load_photo(path, sha256, dims):
    """Decode the exact checked bytes. 11B caches require the original upright frame."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError('Photo content changed')
    with Image.open(io.BytesIO(raw)) as im:
        if im.getexif().get(274, 1) != 1 or im.size != _pixels(dims, 2):
            raise ValueError('Photo frame does not match the historical cache')
        return im.convert('RGB')


def map_boxes(square_cxcywh, crop, dims):
    """Return normalized photo xyxy, usable flags and clearance to artificial edges in px.

    The continuous xyxy coordinates are pixel edges, like PIL crop boundaries.
    Keep query indices unchanged. Ignore invalid rows when forming detections.
    """
    width, height = _pixels(dims, 2)
    l, t, r, b = _pixels(crop, 4)
    if not (0 <= l < r <= width and 0 <= t < b <= height):
        raise ValueError('Crop outside source or degenerate')
    raw = np.asarray(square_cxcywh, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 4 or not np.all((raw >= 0) & (raw <= 1)):
        raise ValueError('Invalid normalized OWLv2 predictions')

    # OWLv2 pads on bottom/right only. Multiplying by the padded side reverses
    # both normalized-to-960 conversion and uniform resize by 960/side.
    w, h = r-l, b-t
    center, half = raw[:, :2], raw[:, 2:]/2
    local = np.column_stack((center-half, center+half)) * max(w, h)
    np.clip(local, 0., [w, h, w, h], out=local)
    valid = np.all(local[:, 2:] > local[:, :2], axis=1)

    # Real image edges can carry legitimate truncation. Only a new crop edge
    # indicates possible loss of context due to this pass.
    clearance = np.full(len(raw), 1e9, dtype=np.float64)
    for internal, distances in ((l > 0, local[:, 0]), (t > 0, local[:, 1]),
                                (r < width, w-local[:, 2]), (b < height, h-local[:, 3])):
        if internal:
            np.minimum(clearance, distances, out=clearance)
    full = (local + [l, t, l, t]) / [width, height, width, height]
    valid &= np.all(full[:, 2:] > full[:, :2], axis=1)
    return full, valid, clearance
