from __future__ import annotations

import pytest

from glm_product.corpus.retailrocket import is_archive_corpus
from glm_product.runtime.paths import retailrocket_corpus_path


def archive_available() -> bool:
    corpus = retailrocket_corpus_path()
    return corpus is not None and is_archive_corpus(corpus)


def require_archive():
    corpus = retailrocket_corpus_path()
    if corpus is None or not is_archive_corpus(corpus):
        pytest.skip("archive not present")
    return corpus


requires_archive = pytest.mark.skipif(not archive_available(), reason="archive not present")
