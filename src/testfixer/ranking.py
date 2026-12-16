"""Rank immutable code chunks with BM25, dense cosine similarity or RRF."""

from collections import Counter, defaultdict
from dataclasses import asdict
from math import log1p
import re

from testfixer.rag import DeterministicRetriever, SentenceTransformerEmbedding


BACKENDS = ('bm25', 'vector', 'rrf')


def _terms(text):
    text = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', text)
    return re.findall(r'[a-z0-9]+', text.lower())


class RankedRetriever:
    def __init__(self, snapshot: DeterministicRetriever, backend: str, model_path: str | None = None, *, embedding=None):
        if backend not in BACKENDS:
            raise ValueError(f'Unknown retrieval backend: {backend}')
        self.backend = backend
        self.manifest = {**snapshot.manifest, 'ranking': backend}
        self.chunks = tuple(snapshot.chunks)
        scope = (self.manifest['repo_id'], self.manifest['commit_sha'])
        if any((chunk.repo_id, chunk.commit_sha) != scope for chunk in self.chunks):
            raise ValueError('All chunks must belong to the index snapshot')
        self.postings = defaultdict(list)
        self.lengths = []
        if backend != 'vector':
            for i, chunk in enumerate(self.chunks):
                counts = Counter(_terms(f'{chunk.symbol}\n{chunk.path}\n{chunk.text}'))
                self.lengths.append(sum(counts.values()))
                for term, count in counts.items():
                    self.postings[term].append((i, count))
            self.average_length = sum(self.lengths) / max(1, len(self.chunks)) or 1
        if backend != 'bm25':
            if embedding is None:
                from pathlib import Path
                if not model_path or not Path(model_path).is_dir():
                    raise ValueError('Set TESTFIXER_EMBEDDING_MODEL to a local model directory')
                embedding = SentenceTransformerEmbedding(str(Path(model_path).resolve()), 384)
            self.embedding = embedding
            if not self.embedding.available:
                raise ValueError(self.embedding.error or 'Local embedding model unavailable')
            self.vectors = self._encode([f'{c.symbol}\n{c.path}\n{c.text}' for c in self.chunks]) if self.chunks else None

    def _encode(self, texts):
        import numpy as np
        vectors = np.asarray(self.embedding.encode(texts), dtype=np.float32)
        if vectors.shape != (len(texts), self.embedding.dimension) or not np.isfinite(vectors).all():
            raise ValueError('Invalid embedding shape or values')
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError('Zero embedding vector')
        return vectors / norms

    @staticmethod
    def _rank(scores, limit):
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]

    def _bm25(self, text, limit):
        scores = defaultdict(float)
        for term in sorted(set(_terms(text))):
            hits = self.postings.get(term, [])
            idf = log1p((len(self.chunks) - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                norm = 1.2 * (0.25 + 0.75 * self.lengths[i] / self.average_length)
                scores[i] += idf * tf * 2.2 / (tf + norm)
        return self._rank(scores, limit)

    def _dense(self, text, limit):
        scores = self.vectors @ self._encode([text])[0]
        return self._rank(dict(enumerate(scores)), limit)

    def query(self, text, *, repo_id, commit_sha, top_k=10):
        filters = {'repo_id': repo_id, 'commit_sha': commit_sha}
        data = {'results': [], 'retrieval': self.backend, 'filters': filters}
        if top_k <= 0 or not text.strip() or not self.chunks or any(self.manifest[key] != value for key, value in filters.items()):
            return {'status': 'success', 'data': data, 'error': None}
        if self.backend == 'bm25':
            ranked = self._bm25(text, top_k)
        elif self.backend == 'vector':
            ranked = self._dense(text, top_k)
        else:
            pool_size = max(30, top_k)
            scores = defaultdict(float)
            for pool in (self._bm25(text, pool_size), self._dense(text, pool_size)):
                for rank, (i, _) in enumerate(pool, 1):
                    scores[i] += 1 / (60 + rank)
            ranked = self._rank(scores, top_k)
        data['results'] = [{'score': float(score), 'chunk': asdict(self.chunks[i]), 'retrieval': self.backend} for i, score in ranked]
        return {'status': 'success', 'data': data, 'error': None}
