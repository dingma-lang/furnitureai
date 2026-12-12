"""Ground-truth-assisted coverage only. Never run this inside the detector."""
from collections import deque

import numpy as np


def maximum(edges):
    """Return a maximum-cardinality target -> query assignment for one photo.

    Each query has one ID across all classes. Use shortest augmenting paths,
    visiting targets and candidate IDs in input order to break ties. Preferences
    do not imply a global maximum of IoU or score.
    """
    rows = []
    for row in edges:
        ids = []
        for q in row:
            if isinstance(q, bool) or not isinstance(q, (int, np.integer)) or q < 0:
                raise ValueError('Expected nonnegative integer query IDs')
            ids.append(int(q))
        rows.append(ids)

    owner, assigned = {}, {}
    for start in range(len(rows)):
        pending = deque([start])
        predecessor = {}
        while pending:
            target = pending.popleft()
            for q in rows[target]:
                if q in predecessor:
                    continue
                predecessor[q] = target
                if q in owner:
                    pending.append(owner[q])
                    continue
                # Reassign along the alternating path from the free query.
                while q is not None:
                    t = predecessor[q]
                    previous = assigned.get(t)
                    assigned[t] = q
                    owner[q] = t
                    q = previous
                break
            else:
                continue
            break
    return assigned


def _boxes(boxes, *, target):
    b = np.asarray(boxes)
    if b.shape == (0,):
        return np.empty((0, 4), dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != 4 or b.dtype.kind not in 'iuf':
        raise ValueError('Expected an N x 4 numeric array')
    if not np.all(np.isfinite(b) & (b >= 0) & (b <= 1)):
        raise ValueError('Invalid normalized coordinates')
    if np.any(b[:, 2:] < b[:, :2]) or (target and np.any(b[:, 2:] == b[:, :2])):
        raise ValueError('Reversed box or zero-area target')
    return b.astype(np.float64, copy=False)


def overlaps(target_boxes, query_boxes):
    """Pairwise normalized XYXY IoU. Clipped zero-area queries keep their IDs."""
    t = _boxes(target_boxes, target=True)
    q = _boxes(query_boxes, target=False)
    wh = np.minimum(t[:, None, 2:], q[:, 2:]) - np.maximum(t[:, None, :2], q[:, :2])
    inter = np.maximum(wh, 0).prod(axis=2)
    union = (t[:, 2:] - t[:, :2]).prod(axis=1)[:, None] + (q[:, 2:] - q[:, :2]).prod(axis=1) - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
