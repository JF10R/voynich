"""Read-only raw probes for the solo open-loop run (no writes to the repo)."""
import sys, random, math, json
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1])
from src.voynich_lib import load_ivtff, ZL_PATH, IT_PATH, is_clean_eva, clean_word

random.seed(1214)
NP = 400

def lines_of(c):
    out = []
    for L in c.loci:
        if not L.is_para:
            continue
        ws = [t.word for t in L.tokens if is_clean_eva(t.word)]
        if len(ws) >= 4:
            out.append((L.page, L.line_no, ws, L.is_para_start))
    return out

def kt(ws):
    k = sum(w.count("k") for w in ws); t = sum(w.count("t") for w in ws)
    return k, t

def probe(name, c):
    res = {}
    L = lines_of(c)
    meta = c.pages_meta
    res["n_lines"] = len(L)
    # --- P1: are lines k-typed / t-typed? overdispersion of k-share per line within page
    bypage = defaultdict(list)
    for pg, ln, ws, ps in L:
        bypage[pg].append((ln, ws, ps))
    def overdisp(assign):
        # chi2-like: sum over lines (k - n p_page)^2 / (n p (1-p)), averaged
        num = 0.0; n_l = 0
        for pg, rows in assign.items():
            K = sum(r[0] for r in rows); T = sum(r[1] for r in rows)
            if K + T < 20 or K == 0 or T == 0:
                continue
            p = K / (K + T)
            for k, t in rows:
                n = k + t
                if n >= 3:
                    num += (k - n * p) ** 2 / (n * p * (1 - p)); n_l += 1
        return num / max(1, n_l)
    obs_assign = {pg: [kt(ws) for _, ws, _ in rows] for pg, rows in bypage.items()}
    obs = overdisp(obs_assign)
    # null: shuffle words among lines within page keeping line lengths
    nulls = []
    for _ in range(NP):
        a = {}
        for pg, rows in bypage.items():
            pool = [w for _, ws, _ in rows for w in ws]
            random.shuffle(pool)
            out = []; i = 0
            for _, ws, _ in rows:
                out.append(kt(pool[i:i + len(ws)])); i += len(ws)
            a[pg] = out
        nulls.append(overdisp(a))
    mu = sum(nulls) / NP; sd = (sum((x - mu) ** 2 for x in nulls) / NP) ** 0.5
    res["P1_kt_line_overdispersion"] = {"obs": round(obs, 4), "null_mean": round(mu, 4), "z": round((obs - mu) / sd, 2)}

    # --- P2: does the line's FIRST glyph predict the k-share of the REST of the line?
    def mi_first_vs_rest(rows_by_page, shuffle=False):
        joint = Counter();
        for pg, rows in rows_by_page.items():
            firsts = [ws[0][0] for _, ws, _ in rows]
            if shuffle:
                random.shuffle(firsts)
            for f, (_, ws, _) in zip(firsts, rows):
                k, t = kt(ws[1:])
                if k + t == 0:
                    continue
                joint[(f, "k")] += k; joint[(f, "t")] += t
        N = sum(joint.values()); px = Counter(); py = Counter()
        for (a, b), v in joint.items():
            px[a] += v; py[b] += v
        return sum(v / N * math.log2(v * N / (px[a] * py[b])) for (a, b), v in joint.items() if v)
    o = mi_first_vs_rest(bypage)
    nn = [mi_first_vs_rest(bypage, True) for _ in range(NP)]
    mu = sum(nn) / NP; sd = (sum((x - mu) ** 2 for x in nn) / NP) ** 0.5
    res["P2_first_glyph_predicts_kshare_bits"] = {"obs": round(o, 5), "null_mean": round(mu, 5), "z": round((o - mu) / sd, 2)}

    # --- P3: within-page top->bottom drift of e-rate and word length (Spearman-like via rank corr of line index)
    def drift(stat, shuffle=False):
        num = 0.0; n = 0
        for pg, rows in bypage.items():
            if len(rows) < 8:
                continue
            vals = [stat(ws) for _, ws, _ in rows]
            if shuffle:
                random.shuffle(vals)
            m = len(vals); xs = list(range(m))
            mx = (m - 1) / 2; my = sum(vals) / m
            sxx = sum((x - mx) ** 2 for x in xs); syy = sum((v - my) ** 2 for v in vals)
            if syy == 0:
                continue
            num += sum((x - mx) * (v - my) for x, v in zip(xs, vals)) / math.sqrt(sxx * syy); n += 1
        return num / max(1, n)
    for label, st in [("e_per_word", lambda ws: sum(w.count("e") for w in ws) / len(ws)),
                      ("mean_len", lambda ws: sum(len(w) for w in ws) / len(ws)),
                      ("q_initial_share", lambda ws: sum(w[0] == "q" for w in ws) / len(ws)),
                      ("k_share", lambda ws: (lambda k, t: k / (k + t) if k + t else 0.5)(*kt(ws)))]:
        o = drift(st); nn = [drift(st, True) for _ in range(NP)]
        mu = sum(nn) / NP; sd = (sum((x - mu) ** 2 for x in nn) / NP) ** 0.5
        res["P3_page_drift_r_" + label] = {"obs_mean_r": round(o, 4), "z": round((o - mu) / sd, 2)}

    # --- P4: same-line bag effect: P(two words in a line identical) vs words from different lines of the same page
    def same_rate(rows_by_page, shuffle=False):
        same = 0; tot = 0
        for pg, rows in rows_by_page.items():
            lines = [ws for _, ws, _ in rows]
            if shuffle:
                pool = [w for ws in lines for w in ws]; random.shuffle(pool)
                out = []; i = 0
                for ws in lines:
                    out.append(pool[i:i + len(ws)]); i += len(ws)
                lines = out
            for ws in lines:
                c = Counter(ws)
                same += sum(v * (v - 1) // 2 for v in c.values()); tot += len(ws) * (len(ws) - 1) // 2
        return same / tot
    o = same_rate(bypage); nn = [same_rate(bypage, True) for _ in range(NP)]
    mu = sum(nn) / NP; sd = (sum((x - mu) ** 2 for x in nn) / NP) ** 0.5
    res["P4_within_line_identical_pair_rate"] = {"obs": round(o, 5), "null_mean": round(mu, 5), "ratio": round(o / mu, 3), "z": round((o - mu) / sd, 2)}

    # --- P5: line-length (word count) vs content: does first word's LENGTH predict number of words (copyfit vs record)?
    # and: distribution of words per line - variance vs Poisson (rigid = record-like)
    wc = [len(ws) for _, _, ws, _ in L]
    m = sum(wc) / len(wc); v = sum((x - m) ** 2 for x in wc) / len(wc)
    res["P5_words_per_line"] = {"mean": round(m, 2), "var": round(v, 2), "fano": round(v / m, 3)}
    print(name, json.dumps(res, indent=1))

probe("ZL", load_ivtff(ZL_PATH))
probe("IT", load_ivtff(IT_PATH))
