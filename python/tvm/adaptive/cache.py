"""Bounded artifact cache primitives with explicit integrity and failure handling."""

import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path


class CacheIndex:
    def __init__(self, root, capacity):
        if int(capacity) < 1:
            raise ValueError("cache capacity must be positive")
        self.root, self.capacity = Path(root), int(capacity)
        self.root.mkdir(parents=True, exist_ok=True)
        self.entries = OrderedDict()
        for path in sorted(self.root.glob("*.so"), key=lambda p: p.stat().st_mtime):
            self.entries[path.stem] = path.stat().st_mtime
        self.trim()

    def trim(self):
        while len(self.entries) > self.capacity:
            key, _ = self.entries.popitem(last=False)
            try:
                (self.root / f"{key}.so").unlink()
            except FileNotFoundError:
                pass

    def touch(self, key):
        self.entries.pop(key, None)
        self.entries[key] = time.time()
        self.trim()

    def digest(self, payload):
        encoded = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha256(encoded).hexdigest()

    def get(self, key):
        path = self.root / f"{key}.so"
        if not path.is_file() or path.stat().st_size == 0:
            self.entries.pop(key, None)
            return None
        self.touch(key)
        return path
