"""Unit tests for src/voynich_lib.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    CONTROL_FILES,
    HISTORICAL_40_CORPORA,
    IT_PATH,
    ZL_PATH,
    abjad_skeleton,
    fast_edit_le2,
    is_clean_eva,
    load_control_words,
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
    split_parts,
)


def main() -> None:
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    zl_clean = [t.word for loc in zl.loci if loc.is_para for t in loc.tokens if is_clean_eva(t.word)]
    it_clean = [t.word for loc in it.loci if loc.is_para for t in loc.tokens if is_clean_eva(t.word)]
    zl_all = [t.word for loc in zl.loci for t in loc.tokens if is_clean_eva(t.word)]

    assert len(zl.page_order) == 227, f"ZL pages={len(zl.page_order)}"
    assert len(it.page_order) == 225, f"IT pages={len(it.page_order)}"
    assert len(zl_clean) == 34855, f"ZL clean={len(zl_clean)}"
    assert len(it_clean) == 34409, f"IT clean={len(it_clean)}"
    assert len(zl_all) > 37000, f"ZL all={len(zl_all)}"

    zl_z_labels = sum(
        1
        for loc in zl.loci
        if loc.is_label and zl.pages_meta.get(loc.page, {}).get("I") == "Z"
    )
    it_z_labels = sum(
        1
        for loc in it.loci
        if loc.is_label and it.pages_meta.get(loc.page, {}).get("I") == "Z"
    )
    assert zl_z_labels >= 290, f"ZL Z labels={zl_z_labels}"
    assert it_z_labels >= 290, f"IT Z labels={it_z_labels}"

    assert split_parts("qokeedy") == ("qo", "k", "eedy"), split_parts("qokeedy")
    assert split_parts("daiin") == ("d", "-", "aiin"), split_parts("daiin")

    sk1 = peel_skeleton("qokeedy")
    assert sk1["core_skel"] == "k" and sk1["end_skel"] == "edy", sk1
    sk2 = peel_skeleton("ycheol", is_line_first=True)
    assert sk2["edge_stripped"] == "1" and sk2["core_skel"] == "B" and sk2["end_skel"] == "ol", sk2

    assert fast_edit_le2("qokeey", "qokey") == 1
    assert fast_edit_le2("qokeey", "qokedy") == 1
    assert fast_edit_le2("qokeey", "daiin") == 3

    ctrl_counts = {}
    for lang in CONTROL_FILES:
        ws = load_control_words(lang)
        assert len(ws) >= 10000, f"{lang} only {len(ws)}"
        ctrl_counts[lang] = (len(ws), abjad_skeleton(ws[0], lang))

    assert len(HISTORICAL_40_CORPORA) == 40
    min_h_words = min(len(load_historical_words(k, max_words=5000)) for k in HISTORICAL_40_CORPORA)
    assert min_h_words >= 3000, f"min_h_words={min_h_words}"

    tsv_rows = load_tokens_tsv("standing_stem")
    assert len(tsv_rows) > 30000

    print(
        f"OK: ZL({len(zl.page_order)} folios, {len(zl_clean)} toks, Zlbl={zl_z_labels}), "
        f"IT({len(it.page_order)} folios, {len(it_clean)} toks, Zlbl={it_z_labels}), "
        f"TSV({len(tsv_rows)} rows), 12 controls >= 10k, 40 historical >= {min_h_words}"
    )


if __name__ == "__main__":
    main()
