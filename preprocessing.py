"""
preprocessing.py — Shared text preprocessing utilities.

Single source of truth for stemming and stopword removal.
Imported by Task_1.py (training pipeline) and Task_4.py (evaluation / LIAR).

Keeping this logic in one place ensures that training data and any external
evaluation dataset (e.g. LIAR) receive *identical* text normalisation.
A mismatch here would silently corrupt cross-domain experiments: the
vectoriser vocabulary was fitted on stems from this function, so a different
stemming behaviour at inference time produces out-of-vocabulary tokens.

Design notes
------------
- STOPWORDS and _STEMMER are module-level singletons, materialised once at
  import time.  They are read-only and therefore safe to share across
  multiprocessing workers (each worker re-imports the module).
- Tokens beginning with '<' (e.g. <URL>, <EMAIL>, <PHONE>) are passed through
  unstemmed.  They were inserted by the cleaning pipeline in Task_1 as
  positional placeholders; stemming them would corrupt the feature (e.g.
  <URL> -> <url> -> stem("url") = "url", losing the placeholder semantics).
"""

import nltk

# Download once if not already present; subsequent calls are instant.
for _resource in ["stopwords"]:
    try:
        nltk.data.find(f"corpora/{_resource}")
    except LookupError:
        nltk.download(_resource, quiet=True)

from nltk.corpus import stopwords as _nltk_sw
from nltk.stem import SnowballStemmer as _SnowballStemmer

# Materialised once at module load — safe for read-only multiprocessing workers.
# Snowball (English) is preferred over Porter for better handling of non-English
# loan words common in news corpora.
STOPWORDS: frozenset = frozenset(_nltk_sw.words("english"))
_STEMMER = _SnowballStemmer("english")


def stem_text(text: str) -> str:
    """Snowball-stem and stopword-filter a pre-cleaned, whitespace-tokenised string.

    Parameters
    ----------
    text : str
        A string of whitespace-separated tokens.  Typically the output of the
        cleaning pipeline in Task_1 (_fast_clean), but also usable directly on
        raw external text such as LIAR statements.

    Returns
    -------
    str
        Space-joined string of stemmed, stopword-free tokens.
        Placeholder tokens (starting with '<') are preserved without stemming.

    Examples
    --------
    >>> stem_text("running quickly through the forests")
    'run quickli forest'
    >>> stem_text("visit <URL> for more details")
    '<URL> detail'
    """
    return " ".join(
        tok if tok.startswith("<") else _STEMMER.stem(tok)
        for tok in str(text).split()
        if tok and tok not in STOPWORDS
    )
