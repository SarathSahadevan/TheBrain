# Memory system with embedding model, ANN vector store, and memory tiers.

import hashlib
import json
import math
import os
from copy import deepcopy

from config import CURIOSITY_MEMORY_WINDOW


class HashEmbeddingModel:
    def __init__(self, dim=64):
        self.dim = dim

    def encode(self, text):
        text = str(text or "")
        if not text.strip():
            return [0.0] * self.dim

        words = text.lower().split()
        vec = [0.0] * self.dim
        for word in words:
            for i in range(self.dim):
                digest = hashlib.sha256(f"{word}:{i}".encode("utf-8")).hexdigest()
                value = int(digest[:8], 16) / 0xFFFFFFFF
                vec[i] += (value * 2.0) - 1.0

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]


class VectorStore:
    """Approximate nearest-neighbor store using sign-hash buckets."""

    def __init__(self, dim=64, bucket_bits=12):
        self.dim = dim
        self.bucket_bits = min(bucket_bits, dim)
        self.items = {}
        self.buckets = {}

    def _bucket_key(self, vector):
        bits = ["1" if v >= 0 else "0" for v in vector[: self.bucket_bits]]
        return "".join(bits)

    def _cosine(self, a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)

    def add(self, item_id, text, vector, metadata):
        self.items[item_id] = {
            "id": item_id,
            "text": text,
            "vector": vector,
            "metadata": metadata,
        }
        key = self._bucket_key(vector)
        self.buckets.setdefault(key, set()).add(item_id)

    def search(self, query_vector, top_k=5, metadata_filter=None):
        key = self._bucket_key(query_vector)
        candidate_ids = set(self.buckets.get(key, set()))

        # Backoff: if bucket is sparse, expand to whole set.
        if len(candidate_ids) < max(10, top_k * 3):
            candidate_ids = set(self.items.keys())

        scored = []
        for item_id in candidate_ids:
            item = self.items[item_id]
            if metadata_filter:
                matched = True
                for k, v in metadata_filter.items():
                    if item["metadata"].get(k) != v:
                        matched = False
                        break
                if not matched:
                    continue

            score = self._cosine(query_vector, item["vector"])
            scored.append({
                "id": item_id,
                "text": item["text"],
                "metadata": item["metadata"],
                "score": score,
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


class Memory:
    def __init__(self, path="memory.json"):
        self.path = path
        self.embedding = HashEmbeddingModel(dim=64)
        self.working_memory = []
        raw = self._load_raw()
        self.data = self._normalize_schema(raw)
        self.vector_store = VectorStore(dim=64)
        self._build_index()

    def _load_raw(self):
        if not os.path.exists(self.path):
            return {"episodic": [], "semantic": []}
        try:
            with open(self.path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {"episodic": [], "semantic": []}

    def _normalize_schema(self, data):
        # Backward compatibility with old list-only memory format.
        if isinstance(data, list):
            return {
                "episodic": [
                    {
                        "id": f"e{i}",
                        "text": json.dumps(entry),
                        "metadata": {"type": "episodic"},
                        "raw": entry,
                    }
                    for i, entry in enumerate(data)
                ],
                "semantic": [],
            }

        episodic = data.get("episodic", []) if isinstance(data, dict) else []
        semantic = data.get("semantic", []) if isinstance(data, dict) else []
        return {"episodic": episodic, "semantic": semantic}

    def _build_index(self):
        for entry in self.data["episodic"]:
            text = entry.get("text", "")
            vec = self.embedding.encode(text)
            self.vector_store.add(entry["id"], text, vec, entry.get("metadata", {}))

        for entry in self.data["semantic"]:
            text = entry.get("text", "")
            vec = self.embedding.encode(text)
            self.vector_store.add(entry["id"], text, vec, entry.get("metadata", {}))

    def _next_id(self, prefix):
        total = len(self.data["episodic"]) + len(self.data["semantic"]) + len(self.working_memory)
        return f"{prefix}{total + 1}"

    def reset_working_memory(self, task):
        self.working_memory = [{"task": task}]

    def add_working_memory(self, note):
        self.working_memory.append({"note": str(note)})

    def store_episode(self, entry, tags=None):
        item_id = self._next_id("e")
        text = json.dumps(entry, ensure_ascii=True)
        payload = {
            "id": item_id,
            "text": text,
            "metadata": {
                "type": "episodic",
                "tags": tags or [],
            },
            "raw": deepcopy(entry),
        }
        self.data["episodic"].append(payload)
        self.vector_store.add(item_id, text, self.embedding.encode(text), payload["metadata"])
        self.save()

    def store_semantic(self, text, source="reflector", tags=None):
        item_id = self._next_id("s")
        payload = {
            "id": item_id,
            "text": str(text),
            "metadata": {
                "type": "semantic",
                "source": source,
                "tags": tags or [],
            },
        }
        self.data["semantic"].append(payload)
        self.vector_store.add(item_id, payload["text"], self.embedding.encode(payload["text"]), payload["metadata"])
        self.save()

    def store(self, entry):
        # Compatibility API used by controller.
        self.store_episode(entry)

    def retrieve(self, query, top_k=5):
        query_vec = self.embedding.encode(query)
        hits = self.vector_store.search(query_vec, top_k=top_k)
        return [
            {
                "memory_id": h["id"],
                "score": round(h["score"], 4),
                "type": h["metadata"].get("type", "unknown"),
                "text": h["text"][:240],
            }
            for h in hits
        ]

    def novelty_score(self, text, window=CURIOSITY_MEMORY_WINDOW):
        query_vec = self.embedding.encode(text)

        recent_entries = (self.data["episodic"] + self.data["semantic"])[-window:]
        if not recent_entries:
            return 1.0

        similarities = []
        for entry in recent_entries:
            candidate_vec = self.embedding.encode(entry.get("text", ""))
            dot = sum(a * b for a, b in zip(query_vec, candidate_vec))
            similarities.append(dot)

        best_similarity = max(similarities) if similarities else 0.0
        return max(0.0, 1.0 - best_similarity)

    def save(self):
        payload = {
            "episodic": self.data["episodic"],
            "semantic": self.data["semantic"],
        }
        with open(self.path, "w") as f:
            json.dump(payload, f, indent=2)
