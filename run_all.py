"""Run everything and write results/. One entry point for the whole study."""
import json
import sys
from nexus import experiment, sensitivity

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else experiment.N_SEEDS
    print(f"=== experiment, {n} seeds/arm")
    b = experiment.main(n_seeds=n)
    print("\nDETECTOR POWER  (loop arms vs no-loop arms)")
    for k, v in b["power"].items():
        flag = "  <-- PRIOR SIGN IS WRONG" if v["sign_inverted"] else ""
        print(f"  {k:22s} naive AUC {v['auc_naive_sign']:.3f}"
              f"  best {v['auc_best_sign']:.3f}{flag}")
    print("\nARMS  (cap = intercept rate at a fixed 50/50 composition)")
    for a, s in b["arms"].items():
        print(f"  {a:18s} rate {s['rate_first']:.2f}->{s['rate_w24']:.2f}->{s['rate_last']:.2f}"
              f" | cap {s['cap_level_early']:.2f}/{s['cap_level_pre']:.2f}/{s['cap_level_end']:.2f}"
              f" | cap slope {100*s['cap_slope_constrained']:+.2f}->{100*s['cap_slope_funded']:+.2f}"
              f" | brk {s['cap_break_med']:.0f} hit24 {s['cap_break_hit_24']:.2f}")
    print("\nMODEL CLASS  (same error signal, same policy, same budget)")
    for a, v in b["model_class"].items():
        print(f"  {a:18s} cap_end {v['cap_end']:.3f}  rate_last {v['rate_last']:.3f}")
    print("\nH3  is the week-24 turn the loop, or the money?")
    for k in ("cap_A_slope_funded", "cap_D_slope_funded", "cap_auc_A_vs_D_funded",
              "cap_A_break_hit_24", "cap_D_break_hit_24"):
        print(f"  {k:24s} {b['H3'][k]:+.4f}")
    print(f"\n=== sensitivity")
    s = sensitivity.main()
    st = s["signal_test"]
    print(f"  final intercept  loop {st['A_rate_last']:.3f}  "
          f"scrambled {st['F_rate_last']:.3f}  none {st['C_rate_last']:.3f}")
    print(f"  share of the loop's gain needing NO error signal: "
          f"{st['frac_gain_without_signal']*100:.0f}%")
    print("\n  noise_sd  open revs  closed revs   AUC")
    for r in s["reversal_noise"]:
        print(f"   {r['noise_sd']:.4f}     {r['open_loop_reversals']:5.1f}"
              f"      {r['closed_loop_reversals']:5.1f}       {r['auc']:.3f}")
