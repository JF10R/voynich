"""exp21's residual test on G9 with the neighbour-seam step (seam_beta=0.5), same 3 seeds as exp21's g9 stage.
Question: does the modified generator still show no word-to-word information? Prints R; writes nothing."""
import os, sys, random
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
import experiments.exp21_residual_beyond_order2_and_seam as E
from src.voynich_lib import load_tokens_tsv
from src.voynich_novel_algos import simulate_g9_pseudoling, train_g9_pseudoling_even
lay = E.layouts(); ev, od = lay["ZL"]; tsv = defaultdict(list)
for r in load_tokens_tsv("standing_stem"): tsv[r["page"]].extend(pc for pc in r["layer"].split() if pc)
for i, s in enumerate(E.PREREG["g9_seeds"]):
    g9 = train_g9_pseudoling_even(ev, tsv, seed=s); rr = random.Random(s + 1)
    a = simulate_g9_pseudoling(ev, g9, rr, reset_each_line=True, seam_beta=0.5)
    b = simulate_g9_pseudoling(od, g9, rr, reset_each_line=True, seam_beta=0.5)
    name = f"G9_Seam05_s{s}"; r = E.run_corpus(name, a, b, E.PREREG["n_perm"], seed=23000 + 97 * i)
    print("RESULT", name, {k: v for k, v in r["R"].items() if not isinstance(v, (list, dict))}, "mech", {m: r["mechanisms"][m]["detected"] for m in E.MECHS}, flush=True)
