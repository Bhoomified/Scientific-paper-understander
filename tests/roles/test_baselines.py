
import numpy as np

from papertrace.roles.baselines import MajorityBaseline, TfidfLogRegBaseline
from papertrace.roles.dataset import load_csabstruct


def test_baselines(tiny_csabstruct):
    tr = load_csabstruct(tiny_csabstruct / "train.jsonl")
    te = load_csabstruct(tiny_csabstruct / "test.jsonl")
    maj = MajorityBaseline().fit(tr).predict(te)
    assert len(set(maj)) == 1 and len(maj) == sum(len(d.sentences) for d in te)
    tfidf = TfidfLogRegBaseline().fit(tr).predict(te)
    gold = [y for d in te for y in d.labels]
    assert np.mean(np.array(tfidf) == np.array(gold)) > 0.5
