import numpy as np

from indictax.analyze import paired
from indictax.data import LANGS, load, prompt


def test_sample_is_parallel_and_stratified():
    items = load()
    assert len(items) == 342
    assert len({i["subject"] for i in items}) == 57
    for it in items:
        assert it["answer"] in "ABCD"
        for lang in LANGS:
            assert it[lang]["question"].strip()
            assert len(it[lang]["choices"]) == 4


def test_translations_are_actually_in_their_script():
    items = load()
    deva = sum(any("ऀ" <= ch <= "ॿ" for ch in it["hi"]["question"]) for it in items)
    beng = sum(any("ঀ" <= ch <= "৿" for ch in it["bn"]["question"]) for it in items)
    assert deva / len(items) > 0.9
    assert beng / len(items) > 0.9


def test_prompt_lists_four_options():
    p = prompt(load()[0], "hi")
    assert all(f"\n{L}. " in p for L in "ABCD")
    assert p.endswith("Answer:")


def test_paired_difference_detects_real_gap_and_not_noise():
    a = np.ones(300, dtype=bool)
    b = np.zeros(300, dtype=bool)
    b[:150] = True
    d = paired(a, b)
    assert abs(d["diff"] - 0.5) < 1e-9 and d["significant"]
    same = paired(a, a)
    assert same["diff"] == 0 and not same["significant"]
