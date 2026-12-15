"""Shared dual-transcription (ZL3b-n & IT2a-n) and control-corpus utilities."""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = Path(os.environ.get("VOYNICH_EXTERNAL_DIR", REPO_ROOT / "external"))
ZL_PATH = EXTERNAL_DIR / "lets_crack_voynich/data/ZL3b-n.txt"
IT_PATH = EXTERNAL_DIR / "voynich-research/voynich_20261028/data/IT2a-n.txt"
TOKENS_TSV_PATH = EXTERNAL_DIR / "lets_crack_voynich/data/corpus/tokens.tsv"
DATA_DIR = EXTERNAL_DIR / "lets_crack_voynich/data"
PERIOD_DIR = DATA_DIR / "period"

HISTORICAL_40_CORPORA: dict[str, Path] = {
    "northit_bologna_ricettario": PERIOD_DIR / "italianmed_ricettario_galante_sec16.txt",
    "lombard_mantova": PERIOD_DIR / "lombard_schivenoglia_cronaca_mantovana_1445_1484.txt",
    "lombard_bonvesin": PERIOD_DIR / "lombard_bonvesin_opere_minori.txt",
    "venetian_brendano": PERIOD_DIR / "venetian_navigatio_brendani.txt",
    "friulian_joppi": PERIOD_DIR / "friulian_joppi_testi_inediti_sec14_16.txt",
    "italian_herbal_crescenzi": PERIOD_DIR / "italianmed_crescenzi_libro_sesto_orti_erbe_volgarizzamento.txt",
    "italian_tuscan_boccaccio": DATA_DIR / "italian_boccaccio.txt",
    "sicilian_lentini": PERIOD_DIR / "sicilian_simone_da_lentini_conquesta_di_sicilia.txt",
    "sardinian_carta": PERIOD_DIR / "sardinian_carta_de_logu_1392.txt",
    "romansh_psalter": PERIOD_DIR / "romansh_chiampel_psalter_1562.txt",
    "latin_herbal_egerton747": PERIOD_DIR / "latin_herbarium_egerton747.txt",
    "latin_trotula": PERIOD_DIR / "latin_trotula.txt",
    "latin_platearius": PERIOD_DIR / "latin_platearius_practica.txt",
    "latin_astro_mscot": PERIOD_DIR / "latin_michael_scot_liber_introductorius.txt",
    "latin_bacon_secretum": PERIOD_DIR / "latin_bacon_secretum_secretorum.txt",
    "occitan_thesaur_pauvres": PERIOD_DIR / "occitan_thesaur_de_pauvres.txt",
    "french_menagier": PERIOD_DIR / "frm_menagier_de_paris.txt",
    "francoitalian_macaire": PERIOD_DIR / "francoitalian_macaire_venise.txt",
    "catalan_tirant": PERIOD_DIR / "catalan_tirant_lo_blanch.txt",
    "aragonese_albeiteria": PERIOD_DIR / "aragonese_libro_albeiteria_dies.txt",
    "castilian_macer_herbal": PERIOD_DIR / "castilian_macer_herbolario_ms.txt",
    "castilian_lapidario_astro": PERIOD_DIR / "castilian_lapidario_alfonso_x.txt",
    "portuguese_duarte": PERIOD_DIR / "portuguese_duarte_leal_conselheiro_ensinanca.txt",
    "enhg_hortus_sanitatis": PERIOD_DIR / "enhg_hortus_sanitatis_johann_wonnecke_von_cube_kaub.txt",
    "enhg_iatromath_hausbuch": PERIOD_DIR / "enhg_iatromathematisches_hausbuch_heinrich_stegmuller_von_wiesensteig.txt",
    "enhg_krauterbuch": PERIOD_DIR / "enhg_krauterbuch_rezeptsammlung.txt",
    "mhg_salomons_zeichen": PERIOD_DIR / "mhg_salomons_haus_von_den_zeichen.txt",
    "oldczech_herbar": PERIOD_DIR / "oldczech_herbar_se_zdravovedou.txt",
    "oldczech_zenske_lekarstvi": PERIOD_DIR / "oldczech_zenske_lekarstvi_sbirka_pojednani.txt",
    "oldczech_hvezdarstvi": PERIOD_DIR / "oldczech_hvezdarstvi_krale_jana.txt",
    "polish_zofia": PERIOD_DIR / "polish_biblia_krolowej_zofii.txt",
    "greek_dioscorides": PERIOD_DIR / "greek_dioscorides_materia_medica.txt",
    "arabic_avicenna_qanun": PERIOD_DIR / "arabic_ibn_sina_qanun.txt",
    "arabic_ibn_baytar_herbal": PERIOD_DIR / "arabic_ibn_baytar_jami.txt",
    "hebrew_maimonides_astro": PERIOD_DIR / "hebrew_maimonides_mishneh_torah_madda_astronomy.txt",
    "persian_mansuri_med": PERIOD_DIR / "persian_ibn_ilyas_kifaya_mansuri.txt",
    "armenian_heratsi_fevers": PERIOD_DIR / "armenian_mkhitar_heratsi_jermants_mkhitarutiun.txt",
    "hungarian_muncheni": PERIOD_DIR / "hungarian_muncheni_kodex.txt",
    "basque_gero": PERIOD_DIR / "basque_axular_gero.txt",
    "turkish_dede_korkut": PERIOD_DIR / "turkish_dede_korkut_dresden.txt",
}

CONTROL_FILES: dict[str, str] = {
    "latin": "latin_caesar.txt",
    "italian": "italian_boccaccio.txt",
    "occitan": "occitan.txt",
    "catalan": "catalan.txt",
    "spanish": "spanish_lucanor.txt",
    "german": "german_ackermann.html.txt",
    "czech": "czech_dalimil.txt",
    "arabic": "arabic.txt",
    "hebrew": "hebrew.txt",
    "basque": "basque_gero.txt",
    "hungarian": "hungarian.txt",
    "finnish": "finnish.txt",
}

HEADER_RE = re.compile(r"^<(f[^.>]+)>\s+<!\s*(.*?)>\s*$")
LOCUS_RE = re.compile(r"^<(f[^.>]+)\.(\d+),([^>]+)>\s+(.*)$")
META_KV_RE = re.compile(r"\$([A-Z])=([A-Za-z0-9]+)")
COMMENT_RE = re.compile(r"<!([^>]*)>")
ALT_RE = re.compile(r"\[([^:\]]+):[^\]]*\]")
CURLY_RE = re.compile(r"\{([^}]*)\}")
GLYPH_RE = re.compile(r"c[ktpf]h|ch|sh|i+|.")
HTML_TAG_RE = re.compile(r"<[^>]+>")
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

PREFIXES: tuple[tuple[str, ...], ...] = (
    ("q", "o"),
    ("o",),
    ("q",),
    ("d",),
    ("y",),
    ("s",),
)

ENDINGS: tuple[tuple[str, ...], ...] = tuple(
    sorted(
        [
            ("e", "e", "d", "y"),
            ("e", "d", "y"),
            ("e", "e", "y"),
            ("e", "y"),
            ("d", "y"),
            ("y",),
            ("a", "iii", "n"),
            ("a", "ii", "n"),
            ("a", "i", "i", "n"),
            ("a", "i", "n"),
            ("o", "l"),
            ("a", "r"),
            ("o", "r"),
            ("a", "l"),
            ("a", "m"),
            ("n",),
            ("l",),
            ("r",),
        ],
        key=len,
        reverse=True,
    )
)

BENCH_MAP: dict[str, str] = {
    "ckh": "B_k",
    "cth": "B_t",
    "cph": "B_p",
    "cfh": "B_f",
    "ch": "B",
    "sh": "S",
}

ABJAD_STRIP_RE = re.compile(r"[aeiouyáéíóúýäöüàèìòùěůâêîôûãõőűı]", re.IGNORECASE)


@dataclass
class TokenEntry:
    word: str
    after_break: bool
    before_break: bool
    seg_idx: int
    sep_before: str | None


@dataclass
class LocusEntry:
    page: str
    line_no: int
    tag: str
    is_para: bool
    is_pt: bool
    is_para_start: bool
    is_para_end: bool
    is_label: bool
    tokens: list[TokenEntry]
    is_ring: bool = False


@dataclass
class Corpus:
    pages_meta: dict[str, dict[str, str]]
    page_order: list[str]
    loci: list[LocusEntry]


def clean_word(raw: str) -> str:
    """Normalize an EVA token (first bracket reading, strip comments/tags)."""
    w = raw.replace("<%>", "").replace("<$>", "").replace("<~>", "")
    w = ALT_RE.sub(r"\1", w)
    w = CURLY_RE.sub(r"\1", w)
    return w.replace("'", "").strip()


def is_clean_eva(w: str) -> bool:
    return bool(w) and "?" not in w and "@" not in w and "<" not in w and ">" not in w


def load_ivtff(path: Path) -> Corpus:
    """Parse an IVTFF file (ZL3b-n.txt or IT2a-n.txt) preserving <-> breaks and separators."""
    pages_meta: dict[str, dict[str, str]] = {}
    page_order: list[str] = []
    loci: list[LocusEntry] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            hm = HEADER_RE.match(line)
            if hm:
                page = hm.group(1)
                pages_meta[page] = dict(META_KV_RE.findall(hm.group(2)))
                if page not in pages_meta or page not in page_order:
                    page_order.append(page)
                continue
            lm = LOCUS_RE.match(line)
            if not lm:
                continue
            page, line_no, tag, body = lm.group(1), int(lm.group(2)), lm.group(3), lm.group(4)
            is_para_start = "<%>" in body or tag.startswith("@P") or "*P" in tag
            is_para_end = "<$>" in body
            stripped = COMMENT_RE.sub("", body).replace("<%>", "").replace("<$>", "").replace("<~>", "")
            segs = stripped.split("<->")
            toks: list[TokenEntry] = []
            for seg_idx, seg in enumerate(segs):
                parts = re.split(r"([.,])", seg)
                first_in_seg = True
                pending_sep: str | None = None
                for part in parts:
                    if part in (".", ","):
                        pending_sep = part
                        continue
                    w = clean_word(part)
                    if not w:
                        continue
                    toks.append(
                        TokenEntry(
                            word=w,
                            after_break=(seg_idx > 0 and first_in_seg),
                            before_break=False,
                            seg_idx=seg_idx,
                            sep_before=pending_sep,
                        )
                    )
                    first_in_seg = False
                    pending_sep = None
                if seg_idx < len(segs) - 1 and toks and toks[-1].seg_idx == seg_idx:
                    toks[-1].before_break = True
            is_para = "P" in tag
            is_pt = "=Pt" in tag
            is_label = ("L" in tag) and ("P" not in tag)
            is_ring = (("C" in tag) or ("R" in tag)) and ("P" not in tag)
            loci.append(
                LocusEntry(
                    page=page,
                    line_no=line_no,
                    tag=tag,
                    is_para=is_para,
                    is_pt=is_pt,
                    is_para_start=is_para_start,
                    is_para_end=is_para_end,
                    is_label=is_label,
                    tokens=toks,
                    is_ring=is_ring,
                )
            )
    return Corpus(pages_meta=pages_meta, page_order=page_order, loci=loci)


def tokenize_glyphs(word: str) -> tuple[str, ...]:
    return tuple(GLYPH_RE.findall(word))


def split_parts(word: str) -> tuple[str, str, str]:
    """Split EVA word into (prefix, core, ending), using '-' when empty."""
    glyphs = tokenize_glyphs(word)
    prefix: tuple[str, ...] = next(
        (p for p in PREFIXES if glyphs[: len(p)] == p and len(glyphs) > len(p)), ()
    )
    rest = glyphs[len(prefix) :]
    ending: tuple[str, ...] = next(
        (e for e in ENDINGS if rest[-len(e) :] == e and len(rest) >= len(e)), ()
    )
    core = rest[: len(rest) - len(ending)]
    return (
        "".join(prefix) or "-",
        "".join(core) or "-",
        "".join(ending) or "-",
    )


def extract_gallows(word: str) -> str | None:
    """Return single gallows type ('k','t','p','f') if unambiguous, else 'multi' or None."""
    found = [ch for ch in word if ch in ("k", "t", "p", "f")]
    if not found:
        return None
    if len(found) == 1:
        return found[0]
    return "multi"


def peel_skeleton(
    word: str,
    is_line_first: bool = False,
    is_line_last: bool = False,
    is_para_start: bool = False,
) -> dict[str, str | None]:
    """Peel scribal surface layers (edge markers, e/i multiplicity, bench ligatures)."""
    w = word
    edge_stripped = False
    if is_para_start and len(w) >= 4 and w[0] in ("p", "t") and w[1] not in ("h",):
        w = w[1:]
        edge_stripped = True
    elif is_line_first and len(w) >= 4 and w[0] in ("y", "d", "s"):
        w = w[1:]
        edge_stripped = True

    pref, core, end = split_parts(w)

    def norm_seq(seq: str) -> str:
        if seq == "-":
            return "-"
        gs = tokenize_glyphs(seq)
        out: list[str] = []
        for g in gs:
            if g in BENCH_MAP:
                if out and out[-1] == "e":
                    out.pop()
                out.append(BENCH_MAP[g])
            elif g.startswith("i"):
                out.append("I")
            elif g == "e":
                if not out or (out[-1] != "e" and not out[-1].startswith("B") and out[-1] != "S"):
                    out.append("e")
            else:
                out.append(g)
        return "".join(out)

    core_skel = norm_seq(core)
    end_skel = norm_seq(end)
    if is_line_last and end_skel in ("am", "om"):
        end_skel = end_skel[0] + "M"

    full_skel = "|".join(p for p in (core_skel, end_skel) if p != "-") or "-"
    return {
        "prefix": pref,
        "core": core,
        "ending": end,
        "core_skel": core_skel,
        "end_skel": end_skel,
        "full_skel": full_skel,
        "gallows": extract_gallows(w),
        "edge_stripped": "1" if edge_stripped else "0",
    }


def fast_edit_le2(a: str, b: str) -> int:
    """Return exact Levenshtein distance if <= 2, else 3 (O(len) early exit)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 3
    # Banded Levenshtein with width 2
    inf = 99
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [inf] * (lb + 1)
        lo = max(1, i - 2)
        hi = min(lb, i + 2)
        if i <= 2:
            curr[0] = i
        ca = a[i - 1]
        row_min = curr[0]
        for j in range(lo, hi + 1):
            cost = 0 if ca == b[j - 1] else 1
            v = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = v
            if v < row_min:
                row_min = v
        if row_min > 2:
            return 3
        prev = curr
    return prev[lb] if prev[lb] <= 2 else 3


def load_control_words(lang: str, max_words: int = 25000) -> list[str]:
    """Load lowercase alphabetic tokens for one of the 12 control languages."""
    fname = CONTROL_FILES[lang]
    fp = DATA_DIR / fname
    txt = fp.read_text(encoding="utf-8", errors="replace")
    if fname.endswith(".html.txt"):
        txt = HTML_TAG_RE.sub(" ", txt)
    words = [w.lower() for w in WORD_RE.findall(txt)]
    return words[:max_words]


def load_historical_words(key: str, max_words: int = 25000) -> list[str]:
    """Load lowercase alphabetic words from one of the 40 historical domain corpora."""
    fp = HISTORICAL_40_CORPORA[key]
    txt = fp.read_text(encoding="utf-8", errors="replace")
    if "<" in txt[:2000]:
        txt = HTML_TAG_RE.sub(" ", txt)
    words = [w.lower() for w in WORD_RE.findall(txt)]
    return words[:max_words]


def abjad_skeleton(word: str, lang: str) -> str:
    """Strip vowels for non-Semitic controls; keep Arabic/Hebrew consonantal stems intact."""
    if lang in ("arabic", "hebrew"):
        return word
    skel = ABJAD_STRIP_RE.sub("", word)
    return skel if skel else word[:1]


def load_tokens_tsv(layer_col: str = "standing_stem") -> list[dict[str, str]]:
    """Load Bystroushaak/RemoteFox normalized corpus tokens.tsv rows for paragraph tokens."""
    rows: list[dict[str, str]] = []
    with TOKENS_TSV_PATH.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            if r["kind"] != "P" or r["noise"] != "-":
                continue
            rows.append(
                {
                    "page": r["page"],
                    "locus": r["locus"],
                    "language": r["language"],
                    "hand": r["hand"],
                    "picture": r["picture"],
                    "written": r["written"],
                    "layer": r[layer_col],
                    "opens": r["opens"],
                    "closes": r["closes"],
                }
            )
    return rows
