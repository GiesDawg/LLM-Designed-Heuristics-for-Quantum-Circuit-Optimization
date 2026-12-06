# Paired heuristic evaluation

Stage: promotion; budget: 300 s; seeds: [0, 1].
Workers: 4; scheduler: paired_blocks_v1; complete: True.

Results apply to the declared circuit set and protocol; they do not establish held-out improvement.

Positive gain favors the candidate. Seeds are averaged within circuits before aggregation.
Intervals resample whole families; failures receive -1 and block promotion.

| Policy | Gate mean gain | CX mean gain | Depth mean gain | Failed pairs |
|---|---:|---:|---:|---:|
| proposal_8fd95b5d6dee2505cc4475f552ef6a7636473b7983f1c3268fc5d2aeb902c0d4 | 0.021962 | 0.034585 | -0.014321 | 0 |

Full per-circuit/seed metrics, confidence intervals, verification verdicts and resource records: [evaluation.json](./evaluation.json).
