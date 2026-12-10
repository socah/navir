import hashlib
import math
import threading


def resolve_cache_limit(total, item_limit=0, fraction=0.0):
    """Resolve a fraction and optional item cap to a bounded item count."""
    total = int(total)
    item_limit = int(item_limit)
    fraction = float(fraction)
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")
    if item_limit < 0:
        raise ValueError(f"item_limit must be >= 0, got {item_limit}")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be between 0 and 1, got {fraction}")

    if fraction > 0.0:
        fraction_limit = math.ceil(total * fraction)
        requested = min(fraction_limit, item_limit) if item_limit > 0 else fraction_limit
    else:
        requested = item_limit
    return min(total, requested)


def select_cache_keys(keys, limit):
    """Select a stable, well-distributed subset of keys for a partial cache."""
    limit = int(limit)
    if limit <= 0:
        return set()
    unique_keys = set(keys)
    ranked = sorted(
        unique_keys,
        key=lambda key: hashlib.sha256(repr(key).encode("utf-8")).digest(),
    )
    return set(ranked[:limit])


class PartialMemoryCache:
    """Thread-safe read-through cache restricted to a fixed set of keys."""

    def __init__(self, keys=()):
        self.keys = frozenset(keys)
        self._values = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.bytes = 0

    def get_or_load(self, key, loader):
        if key not in self.keys:
            return loader()

        with self._lock:
            value = self._values.get(key)
            if value is not None:
                self.hits += 1
                return value

        value = loader()
        with self._lock:
            existing = self._values.get(key)
            if existing is not None:
                self.hits += 1
                return existing
            self._values[key] = value
            self.misses += 1
            self.bytes += int(getattr(value, "nbytes", 0))
            return value

    def __len__(self):
        return len(self._values)
