**Table: Maximum free batch B\* on Jetson Orin (current run; +20% per-step criterion; B\*>=1).**

| N | B* fp16 | B* fp32 | fp16/fp32 |
|---:|---:|---:|---:|
| 100 | 7224 | 4066 | 1.8 |
| 500 | 1329 | 533 | 2.5 |
| 1000 | 444 | 177 | 2.5 |
| 1500 | 308 | 70 | 4.4 |
| 2000 | 122 | 58 | 2.1 |
| 2500 | 84 | 27 | 3.1 |
| 3000 | 27 | 1 | 27.0 |
| 3500 | 12 | 1 | 12.0 |
| 4000 | 2 | 1 | 2.0 |
| 4500 | 2 | 1 | 2.0 |

B* = max independent SB replicas within +20% of single-run per-step time (B*>=1).
Source: max_batch_per_size.csv (current Orin run). Headline B*(100)=7224 fp16 / 4066 fp32.
