from __future__ import annotations

import hashlib
import hmac
import os
import struct
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image


def canonicalize_query(image_or_path) -> bytes:
    """Canon(Q): fixed decoded RGB plus explicit dimensions and row-major uint8 bytes."""
    if isinstance(image_or_path, (str, Path)):
        img = Image.open(image_or_path).convert('RGB')
    elif isinstance(image_or_path, Image.Image):
        img = image_or_path.convert('RGB')
    else:
        arr = np.asarray(image_or_path)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError('Expected an HxWx3 query image.')
        img = Image.fromarray(arr.astype(np.uint8), mode='RGB')
    arr = np.asarray(img, dtype=np.uint8)
    h, w, c = arr.shape
    header = struct.pack('<III', int(w), int(h), int(c))
    return header + arr.tobytes(order='C')


def cache_identifier(image_or_path, session_key: bytes) -> str:
    if not session_key:
        raise ValueError('session_key must be non-empty.')
    return hmac.new(session_key, canonicalize_query(image_or_path), hashlib.sha256).hexdigest()


class SessionQueryCache:
    def __init__(self, session_key: bytes | None = None):
        self.session_key = os.urandom(32) if session_key is None else bytes(session_key)
        self._cache: dict[str, Any] = {}

    def identifier(self, image_or_path) -> str:
        return cache_identifier(image_or_path, self.session_key)

    def get(self, image_or_path):
        return self._cache.get(self.identifier(image_or_path))

    def put(self, image_or_path, privatized_descriptor) -> str:
        uid = self.identifier(image_or_path)
        self._cache[uid] = privatized_descriptor
        return uid

    def clear(self) -> None:
        self._cache.clear()
        self.session_key = b''
