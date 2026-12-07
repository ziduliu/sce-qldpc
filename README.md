# sce-qldpc

Code, programs and records of "Large-Language-Model Discovery of Quantum LDPC Codes through
Structured Concept Evolution" (Zidu Liu and Florian Marquardt, arXiv:2606.24808).

The codes of this paper and the codes found with the method since are listed with their certificates or search witnesses in the repository
[qldpc-verified-board](https://github.com/ziduliu/qldpc-verified-board) and on its site
<https://ziduliu.github.io/qldpc-verified-board/docs/> .

## Example codes found by SCE (some beyond the settings of the paper)

The runs of the paper build lifted-product codes with 100 ≤ n < 600 and check weight at most 12 or 9. The table lists
codes of the paper and codes from further runs of the same evolution loop with gpt-6.1-sol, in these settings or with
other construction rules or limits. They are a selection from qldpc-verified-board; each code links to its entry there (parity-check matrices, logical operators,
distance evidence).

| code | check weight | k d²/n | distance | construction | setting |
|---|---|---|---|---|---|
| [[[680,144,≤34]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/pp-680-144-48ce3d43.json) | 10 | 244.8 | search upper bound (logical operators of weight 34) | pair-partition, cyclic group C_68 | pair-partition construction rules, n = 680 |
| [[[636,218,22]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/pp-636-218-e247724a.json) | 12 | 165.9 | exact | pair-partition, cyclic group C_53 | pair-partition construction rules, n = 636 |
| [[[992,252,24]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/pp-992-252-0e23013f.json) | 8 | 146.3 | exact | pair-partition, D_4 × C_31 acting by affine maps | pair-partition construction rules, check weight 8, n = 992 |
| [[[510,40,≤42]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/lp-510-40-fd925ff2.json) | 10 | 138.4 | search upper bound (logical operators of weight 42) | generalized bicycle, C_255, protograph shapes (1,1) × (1,1) | the paper (Table 1) |
| [[[1440,363,≤23]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/lp-1440-363-568dc4af.json) | 12 | 133.3 | search upper bound (logical operators of weight 23) | lifted product, SL(2,5), protograph shapes (1,2) × (2,5) | 1000 ≤ n < 1500 (run `cc_v7_gpt61sol_n1k_w12_10c_out` of `programs/`) |
| [[[585,121,25]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/lp-585-121-46d6e243.json) | 12 | 129.3 | exact | lifted product, C_13 ⋊ C_9, protograph shapes (1,2) × (1,2) | settings of the paper, a 20-step run on the rate-0.2 cell |
| [[[975,203,24]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/lp-975-203-c9c9547d.json) | 9 | 119.9 | exact | lifted product, C_13 ⋊ C_15, protograph shapes (1,2) × (1,2) | check weight 9, rate 0.2, n ≤ 1000; the model runs code through tools within each step |
| [[[585,121,24]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/lp-585-121-dc333332.json) | 12 | 119.1 | exact | lifted product, C_13 ⋊ C_9, protograph shapes (1,2) × (1,2) | the paper (Table 1) |
| [[[578,32,≤46]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/lp-578-32-6612ba96.json) | 10 | 117.2 | search upper bound (logical operators of weight 46) | bivariate bicycle, C_17 × C_17, protograph shapes (1,1) × (1,1) | the paper (Table 1) |
| [[[585,117,20]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/lp-585-117-c841b78f.json) | 9 | 80.0 | exact | lifted product, C_13 ⋊ C_9, protograph shapes (1,2) × (1,2) | the paper (weight-9 program after further optimization) |
| [[[500,100,18]]](https://github.com/ziduliu/qldpc-verified-board/blob/main/codes/lp-500-100-6b0120af.json) | 9 | 64.8 | exact | lifted product, C_5 ⋊ C_20, protograph shapes (1,2) × (1,2) | check weight 9, rate 0.2, n ≤ 500; the model runs code through tools within each step |

Pair-partition construction: Okada and Kasai, arXiv:2607.14091; Lee et al., arXiv:2609.30069.

## Layout

Code (each folder has a README that maps every file to the server path it ran from and gives the
commands of the runs):

- `evolve/` the modified OpenEvolve engine (`openevolve/`), run state and prompt building
  (`runstate.py`, `runstate_pl.py`), the FOM and CLER evaluators (`eval_circmean_v3.py` with
  `oe_evaluator_circmean_v3.py`; `eval_circmean_pl.py` with `oe_evaluator_circmean_pl.py`; the
  lifted-product construction in `random_search_all_levels.py`, isomorphism dedup in `iso_dedup.py`),
  the job scripts and launchers, the engine configuration of every run (`run_configs/`), the eight seed
  programs of the weight-12 runs and of the weight-9 run (`seed_dirs/`), the random-mutation
  control (`random_mutation/`: mutator, mutation server, launcher, protocol check, GAP small-group
  library with the scripts that exported it) and the hill-climbing control (`random_mutation/local_v5/`)
- `distance_estimates/` the GPU distance estimator (2 s screen, 30 s measurement, 600 s
  re-measurement) and the re-measurement drivers (`remeasure/`)
- `exact_distance/` the exact-distance certifier (`src/`, regression tests, cluster scripts)
- `circuit_schedule/` CP-SAT syndrome-extraction schedule search, perfect-matching block decomposition,
  Stim circuit builder; `bb144_published_schedule.json`, the published syndrome cycle of the
  [[144,12,12]] reference code of Fig. 2
- `decoder/` circuit-level sampling and decoding (relay-BP stages on the GPU, BP+LSD; runtime modules in
  `cpu_accel_20260911/` and `plstage2_20260912/`), the CLER score, and the p-sweep drivers (`psweep/`)
- `prompts/` one complete request of the gpt-6.1-sol run (`example_prompt.json`) and its user message.

Data:

- `ledgers/<run>/eval_ledger.jsonl` the evaluation ledger of every run of `programs/` (35 ledgers): one JSON line per
  program, written by the evaluator adapter when the result returns (`evolve/oe_evaluator_circmean_v3.py`,
  `_ledger_write`), in the order of evaluation. Fields: `ts` (completion time, Unix seconds), `code_sha1` (first 16 hex digits of the SHA-1 of
  the program text, the `<hash>.py` names of `programs/`), `family`, `gtype`, `q`, `gkey`, `glabel` (the group, its
  fingerprint and its label), `a_shape`, `b_shape`, `n`, `fitness` (the program score), `rate`, `rate_bin` (rate
  cell), `n_distinct` (distinct codes built from the 60 slots), `n_archive_dup` (codes already in the run's code
  archive), `n_measured` (codes measured, at most 5), `measured` (one row per measured code: slot, `n`, `k`, check
  weight, 2 s distance reading, 30 s distance reading (the smaller of the two readings) in the FOM runs and null in
  the CLER runs) and `best_cells`
  (the protograph entries of the best measured code). The CLER ledgers add `pl` (per measured code: slot, score,
  worse basis, score ceiling, schedule depth, CNOT count and, per basis, shots, logical failures, the stop condition, the
  counts resolved by each decoder stage and the failed shots, the numerator of the score), `pl_error`
  and `n_pl_failed`.  the CLER random-mutation repeat 4 of the paper is the run `pl10_rnd500v5_rep6_out`
- `programs/<run>/` the stored child programs of the runs of the paper and of one further run
  (`cc_v7_gpt61sol_n1k_w12_10c_out`, below 1500 qubits): the text as written by the model, by the random
  mutator or by the hill-climbing move, plus the
  fixed scaffold. 
- `codes/` the parity-check matrices of every code of Table 1, every gpt-6.1-sol code
  of the Supplementary elite tables, the eleven codes of the weight-9 table and the best code of the best
  program of its cell 2, with `index.json`
  (run, cell, `[[n,k,d]]`, check weight, group, protograph shapes, archive hash), and `codes/reference/`,
  the [[144,12,12]] reference code of Fig. 2; see `codes/README.md`. `codes/verify.py` checks a file pair
  (`H_X H_Z^T = 0`, `n`, `k`, check weights) and, given a witness file, every logical operator listed in it
- `records/exact_bb_20261006_61/`, `records/w9cert_20261013/`, `records/recert_v5_20261014/`,
  `records/exact_v5_20261017_w9cell0/`, `records/exact_v5_20261022_refinement/` the exact-distance
  certificates behind Table 1, the weight-9 table, the five codes of the best program of its cell 2 and
  the code marked R (per-weight slices, aggregates and controller logs; `exact_bb_20261006_61/c2_W24_operators.json`
  holds the verified weight-24 logical operators of the [[585,121,24]] code). 
  `records/witness_cell0_20261103/` holds the lightest logical operators found for the two cell-0
  codes of Table 1 whose distances are upper bounds, of weights 42 and 46
- `records/pl_sweep_20261006_61/`, `records/pl_sweep_20261007_topup/`, `records/pl_sweep_20261009_c0dgx/`,
  `records/pl_sweep_20261009_bbibm/` the circuit-level sweeps (one JSON per code and physical error rate, with
  the schedule and the decoder log), and `records/pl_sweep_20261030_onecircuit/` the measurements of the Fig. 2
  codes on one fixed schedule per code (`sched/<code>.json`, the same circuit in both bases): `legs.tsv` lists
  each measurement (code, p, basis, shot cap, failure cap, shards) with its result in `out/`, `codes.json` the codes



Figures and tables:

- Fig. 1: panel (b) plots `kd^2/n` against `k/n` for the FOM codes of the ten rate
  cells (the gpt-6.1-sol rows of the Supplementary elite table) and the codes of the weight-9 table
  (`codes/index.json`)
- Fig. 2: `pl_sweep_onecircuit_build.py` builds `figures/data/pl_sweep_20261030_onecircuit_fig.json` from the
  records above. 
- Fig. 3: `line_score_arms.py` from `figures/data/line_score_arms_iter.json` (the run score of every
  run after each step).
- Table 1: `n`, `k`, `d` and `w` from `codes/index.json`; CNOTs is the number of nonzero entries of `H_X` and
  `H_Z`; Depth is the schedule depth of the `p = 0.002` rows of `figures/data/pl_sweep_20261030_onecircuit_fig.json`

## License

Apache License 2.0 (`LICENSE`); `evolve/openevolve/` is a modified copy of OpenEvolve 0.2.11 (`NOTICE`).
