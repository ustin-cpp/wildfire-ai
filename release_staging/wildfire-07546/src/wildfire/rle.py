"""Competition RLE: row-major, one-based, canonical non-touching runs."""
import re
import numpy as np


def encode(mask):
    flat = np.asarray(mask).reshape(-1, order="C")
    if not np.isin(flat, [0, 1]).all():
        raise ValueError("RLE requires a binary mask")
    changes = np.flatnonzero(np.diff(np.r_[0, flat, 0].astype(np.int16)))
    return " ".join(str(int(v)) for pair in zip(changes[::2] + 1, changes[1::2] - changes[::2]) for v in pair)


def decode(text, shape):
    if not isinstance(text, str):
        raise ValueError("Missing RLE field; empty masks must be encoded as an empty string")
    result = np.zeros(int(np.prod(shape)), dtype=np.uint8)
    if text == "":
        return result.reshape(shape)
    if not re.fullmatch(r"[1-9][0-9]*( [1-9][0-9]*)*", text):
        raise ValueError("RLE must contain positive integers separated by single spaces")
    values = [int(v) for v in text.split()]
    if len(values) % 2:
        raise ValueError("RLE requires start/length pairs")
    previous_end = -1
    for start, length in zip(values[::2], values[1::2]):
        offset = start - 1
        if offset <= previous_end or offset + length > result.size:
            raise ValueError("RLE runs overlap, touch, or exceed raster bounds")
        result[offset:offset + length] = 1
        previous_end = offset + length
    return result.reshape(shape)
