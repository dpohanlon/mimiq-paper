import hashlib
import json

import numpy as np


def counts_int32(matrix):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or min(matrix.shape) < 2:
        raise ValueError("counts must have at least two cells and two genes")
    if (not np.isfinite(matrix).all() or matrix.min() < 0 or
            matrix.max() > np.iinfo(np.int32).max or np.any(matrix != np.floor(matrix))):
        raise ValueError("counts must be nonnegative integers in the int32 range")
    return np.asarray(matrix, dtype=np.int32, order="C")


def counts_digest(path):
    with np.load(path, allow_pickle=False) as archive:
        counts = np.asarray(archive["counts"], dtype="<i4", order="C")
        digest = hashlib.sha256()
        digest.update(np.asarray(counts.shape, dtype="<i8").tobytes())
        digest.update(counts.tobytes())
        labels = {key: archive[key].astype(str).tolist() for key in ("genes", "donors")}
        digest.update(json.dumps(labels, ensure_ascii=False, separators=(",", ":")).encode())
    return digest.hexdigest()
