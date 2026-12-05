# Physics Commons Problem 25 (`tammes-spherical-codes`)

10-instance spherical code packing (`N in {72, 85, 100, 110, 130, 150, 161, 218, 250, 400}`) verified by `tests/check.py` (`valid: true`, `level: A`, `milestone: L0`, `score: 12.0143`, `10/10` instances checked, `N=72` matching the best-known record at `30.0000`).

- **Witness:** `submission/tammes.json`
- **SHA-256:** `e2f7cae9e36249d65b28bf05d2dedefe08fa206c130897c39f5bb258c7baec2f`

## Method

1. **Deterministic Warm Starts (`optimize_p25.py`):** 16 deterministic starts per $N$ (`np.random.default_rng(25000 + 100*N + seed)` plus a Fibonacci-lattice seed `seed=0`).
2. **Smooth Riesz-to-LogSumExp Continuation:** Multi-stage L-BFGS-B in unconstrained $\mathbb{R}^{3N}$ with $L_2$ normalization onto $S^2$, annealing Riesz $s$-energy ($s = 2 \to 6 \to 16$) into smooth LogSumExp minimax surrogate ($\beta = 50 \to 200 \to 800 \to 3000$).
3. **Sequential Linear Programming (SLP) Minimax Polish & Rattle:** Tangential trust-region SLP (`scipy.optimize.linprog(..., method="highs")`, $\delta_i \cdot u_i = 0$, $\|\delta_i\|_\infty \le r$, $r$ shrinking from $10^{-3}$ down to $10^{-13}$) plus 16 tangential rattle + high-$\beta$ LogSumExp ($\beta = 500 \to 2000 \to 8000$) + SLP trials on suboptimal basins.

## Per-Instance `check.py` Summary

| $N$ | `max_cos_hi` | `min_angle_deg_lb` | Reference Record | `gain_vs_record` | Status | Instance Score |
|---:|---:|---:|---:|---:|:---|---:|
| 72 | `0.906849285444579` | `24.9264860811` | `0.906849285445` | `+4.214419e-13` | `match` | `30.0000` |
| 85 | `0.922101700869412` | `22.7647036383` | `0.922004026342` | `-9.767453e-05` | `below` | `7.9953` |
| 100 | `0.933385730936224` | `21.0311058833` | `0.933385128903` | `-6.020332e-07` | `below` | `15.9985` |
| 110 | `0.939117520739662` | `20.0961202360` | `0.939026290863` | `-9.122988e-05` | `below` | `7.8166` |
| 130 | `0.948482881318011` | `18.4712269084` | `0.948266309315` | `-2.165720e-04` | `below` | `6.2100` |
| 150 | `0.955020894156740` | `17.2498165045` | `0.955020893900` | `-2.567400e-10` | `below` | `28.4506` |
| 161 | `0.958286829134129` | `16.6071673447` | `0.958127174616` | `-1.596545e-04` | `below` | `6.4383` |
| 218 | `0.969071653030460` | `14.2870222264` | `0.968881995145` | `-1.896579e-04` | `below` | `5.7604` |
| 250 | `0.973013065433651` | `13.3412329230` | `0.972802667761` | `-2.103977e-04` | `below` | `5.4020` |
| 400 | `0.983003406956667` | `10.5787808716` | `0.982905526758` | `-9.788020e-05` | `below` | `6.0710` |

## Attribution & Provenance

- Generated from scratch via `optimize_p25.py` with full per-$N$ audit trails in `logs/` (`generation_N*.log` and `provenance_N*.json`).
- Benchmark task & verifier (`tests/check.py`, `tests/check_common.py`): OpenPhysics-Bench (`tammes-spherical-codes`).
- Tooling: Antigravity (`agy`) with Gemini 4 Hydrogen, Python 3.12, NumPy, and SciPy (`L-BFGS-B` + `HiGHS` linear programming).
