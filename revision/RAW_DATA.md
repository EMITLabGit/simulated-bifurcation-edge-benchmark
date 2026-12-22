# Raw Jetson archives

The summaries and CSVs in this folder are what the paper's numbers were computed from. The per-solve
raw output of each Jetson campaign is kept as one archive per run in `raw/`, listed here with the
sha256 of the archive as written on the board and of the released copy. `raw/SHA256SUMS` checks the
released copies (`cd raw && sha256sum -c SHA256SUMS`).

Cleaning: in 17 text files (run logs, one summary, two run-5 script headers, one kernel comment) the board's
host name was replaced by `jetson`, its home path by `~`, and references to an earlier review by neutral
wording. No CSV, NPZ or binary file was changed. Archives were repacked with owner 0 and sorted names, which
is why their checksums differ from the originals.

| Run | Archive in `raw/` | Bytes on the board | sha256 on the board | sha256 of the released, cleaned archive |
|---|---|---|---|---|
| INT8 12-bit dt timing | `int8dt_results.tgz` | 10,843 | 486d7be0acb89907533be329b460771fd076c2b334b0cd09306bdef4d96bf62e | 8ba44baec98b607dbee5f12d0de695e8cf8788dfc25d27ccde0cf21087a9ab39 |
| Journal main run (CUDA graph, batching, CPU parallel) | `journal_results.tgz` | 264,465 | 35a458f0b7037c23852311b2a9af090ba851e6d6bff36f9b00551b52c5a8f903 | 34186e0fb9fd9c5ab73d73fe5654c358eede32e4f317f5e7779b129c97f76870 |
| Journal bSB vs constant-coefficient ladder | `journal_bsb_results.tgz` | 40,401 | 2c769ebd5c278765fa10eb8ea3cfc8de0539039cd4de66b3fa50dc05e241586b | 976696d81b932105226181b4caadeb90a5f24b8b70cc2ba1bb9fb542cea230aa |
| Journal follow-up (single-session re-time, bSB tuning) | `journal_followup_results.tgz` | 27,352 | a6251de4b99cffb5d5cf62f4f263330ab167a80406eff463ea15175aa07d89d0 | 2f7bc3e43337cd7bd1d6982560f26cecc76c6cae6da2d3fa59d03014826362fa |
| Edge solver runs 1-2 (C and GPU tabu) | `edge_results.tgz` | 44,575 | 3566c6597aa9934896a8d49f92dde93943fcdfdd006cbb30d662f1aaa3e3a96a | c572970e7ee90fdcb1fb60ba6d13179cf23a6b44b419c69cac16a778c9637b46 |
| Run 3 (equal-quality latency and energy, MIMO GPU tabu) | `run3_results.tgz` | 4,348,314 | f7bdbbff56798422b59831be4b20281a0cacd2f63acb87734f8584bd42dff0ec | f43526058e08f17bbad2ec784e98d16a098f596dd49f7261ff23fa7edb157551 |
| Run 4 (high-quality bSB vs tabu) | `run4_results.tgz` | 1,210,565 | ee638e8bd3f71ec639916708ddecd2e997a0004bb5e2bdb0a0249fcb683ba37f | 0c961e4c46546df8f45dab3dc5c5b930670b70672320f2616615c29420856d52 |
| Run 5a (time to 99% success, SA, 60-node task) | `run5a_results.tgz` | 183,054 | 9fe019fe1e031db52acc0ddded02a186c2dab99f8ba55433de722da43d4f40ba | 7930115379bb60b81de9300c1f1c56bc1112d20a7f1092f16a56afe2e00c5e00 |
| Run 5c (fused SB kernel) | `run5c_results.tgz` | 7,882 | 254ce22ea81d7d69865f4a085150c00c77060ce094e535af966c66a0d624dcaa | 5fd009b0d6ee23be97aafebd7974537437a0b013cba2408af5c822cfeac1269d |
| Tabu tenure n/20 | `run5_tenure_n20_v2_results.tgz` | 85,041 | 4218a21e3d46bbd289f15b821f0ded8c0fae726e14246b37fd912627cdb7e0f6 | dae7a6f3be7e314f895ad32c6914c5a5a5c5432655245db029671b6d14e8bc0e |
| MIMO GPU tabu detector | `mimo_tabu_results.tgz` | 1,809,789 | 3fc7f48d79a31960b8bb67ae26fcc345f58c471bfdb65ae5fc05d1a12be3beac | 33536acc540c345b5cf8d9bcc1a0194cb736464326e3e1af24c0055a2864fdd6 |
| MIMO SB kit | `mimo_results.tgz` | 6,173,474 | 154116158f38662653759c57ae769609aa34e65c937ae940027eb00a277aa858 | 952dd50cfec6531f9b302b0bd464cf545226c630e94367ddf34aa58b98d1367e |
| Run 6 SA | `run6_sa_results.tgz` | 170,370 | 1b9ce39b31c84d41ab01c8dce51bb4982e8918bf02349d13ba9c55fa6a9787a3 | 7b33da1d8933a2378042fade3d6472ea00eb99deabd620af5f8fbffa9c0715e9 |
| Run 6 quiet-board control | `run6_quiet_results.tgz` | 10,311 | 558a3a251c989f2804424761cbb8df72f8afee0153f94b2c228518b4681c2964 | 6aeafd617b71e1ae67a842586cf725afe15a248498bb46ff23f10862b7d4136e |
| K-best (quiet board, 2026-12-20 13:17) | `kbest_results.tgz` | 1,006,827 | ec637777cba608f393d1622a229bb956eedd1c0825a2e4e17aa8bae07149c51e | c9ac229c3fea48a7628fe364df3ec7433acf961dccaba0861be2cbe22c924bd0 |
| Run 7 (60-node SA and tabu) | `run7_n60_results.tgz` | 13,108 | 637b60b70dddaefe6cbe70083f9f21ff6ddce01e5a097efbd73673239ca2e15f | cc4e4b415822abbe123d61e9e57d801d7c51644ecc08c528c24aa0b5194b58df |
| Run 8 (K2000) | `run8_k2000_results.tgz` | 46,961 | 857e646b53ab69eda6049e18c9e38abb4804e8ec799e1dacb344ead0ffb3a011 | a38adc90d01843728162d6ce0e17be171b191efc276b8345fbfea16a39438664 |
| Run 9 (mean-removed SB; latency, throughput, energy) | `run9_sbmean_results.tgz` | 180,071 | 932dcc9dbbaed23d0bb50ebf68cde0d95945d2c1eba26810dcd41e4377f8076b | 5e4c7dc0218539e5a9d1041629ee9df037393e9807cc49384dfed9c4d180fd68 |
| Run 9b (clean repeat of run 9's high-quality section; the paper's SB time-to-99% rows) | `run9b_tts_results.tgz` | 114,560 | 48aa6628852893ffe2c39bef529ace0f41a943e89362c031b223adbf7ab9a429 (packed from the run folder; try1/tts.csv f700cf89...) | eeb8ae9ca370831892e013374b112b1f8ea9bcf6f2a1a33b4d0f0c2a167a8de9 |

Run 9 also contains a tts.csv; the paper's high-quality SB numbers use run 9b only, because run 9's
session had two over-current events (all cuts are identical between the two). Run 9b's archive holds
results and logs; its scripts are in `edge-solver/run9_sbmean/`.

The PyTorch SB runs of 2026-12-13/14 (time to eta, tail latency, Arm SA/tabu) are already here as CSVs
in `jetson_pytorch/results/jetson_2026-12-14/`.

Not released: smoke-test archives, kit archives, the superseded tenure v1 archive, and a second K-best
run taken with the desktop running and clocks unlocked (the paper uses the quiet 13:17 run).
