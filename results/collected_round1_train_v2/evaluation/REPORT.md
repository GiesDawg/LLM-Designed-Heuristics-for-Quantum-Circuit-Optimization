# Paired heuristic evaluation

Stage: batch; budget: 60 s; seeds: [0, 1].
Workers: 4; scheduler: paired_blocks_v1; complete: True.

Results apply to the declared circuit set and protocol; they do not establish held-out improvement.

Positive gain favors the candidate. Seeds are averaged within circuits before aggregation.
Intervals resample whole families; failures receive -1 and block promotion.

| Policy | Gate mean gain | CX mean gain | Depth mean gain | Failed pairs |
|---|---:|---:|---:|---:|
| proposal_317c9cea82bde0237c56d4894400e07c87891198600d8ac42c7e82ef2530d018 | 0.002965 | -0.000652 | -0.004720 | 2 |
| proposal_7869f9d67921be77604eae20d3271d70343e9caea4e944114ba6f6991e23a13e | -0.016549 | -0.026184 | -0.020242 | 2 |
| proposal_582d015a8d76211efa0df61b3ad43b706bb92cd1a4b531d2eccbd68e23f81acb | -0.002254 | -0.003342 | -0.015403 | 2 |
| proposal_cb811f1047fd70ffcd80550a73d05b036989fe857483d9c50bc4601e25f68702 | -0.018117 | -0.027220 | -0.022921 | 3 |
| proposal_47f2863ed99092a69be7f0c88937debc17f757aac779b8ef9e5ef24d4e96e734 | 0.000105 | 0.002953 | -0.019927 | 2 |
| proposal_bf78b771676913db91e94a50dfded35c34cc7916d0bc7be88368f3b35c419f1d | -0.018823 | -0.028163 | -0.016244 | 2 |
| proposal_3c5c172648f54938568c71fde2e7ee36c02920782750dc48f88bf7a73a3690c5 | -0.015097 | -0.022336 | -0.020817 | 3 |
| proposal_d0b5108433e725656a3a069a1e8dbff253d4f95c08822ee7a0edc060a9bd0d54 | -0.012586 | -0.018190 | -0.011594 | 2 |
| proposal_9432d89ef7f8c0cc52600c9fe801b27ab8cb5f045e6e28483789094c5e40a18d | -0.016111 | -0.024962 | -0.019957 | 2 |
| proposal_8fd95b5d6dee2505cc4475f552ef6a7636473b7983f1c3268fc5d2aeb902c0d4 | 0.004209 | 0.010511 | -0.011408 | 2 |
| proposal_b4f4cf6d8e4c501d03c37ffe41cb82c570ffbd0d987ee48ff170ccbb18f2a204 | -0.014509 | -0.020247 | -0.012314 | 2 |
| proposal_e5b73da092a149dbc251a320023918e695904f86b393f9784d2bc6db5f138750 | -0.011262 | -0.013884 | -0.010724 | 2 |
| proposal_191a133d20f269076a34c973ea54741664a90e3e072b5592b631f60670ab60eb | -0.009710 | -0.013875 | -0.009390 | 2 |
| proposal_98ec74dad6daac74569af30f15aa4122d31dea50fc8fd56b0ec36b01f7369550 | -0.020423 | -0.030658 | -0.021142 | 2 |
| proposal_f871afa90bdfc5bcd606980d924c7b923f787faff998a3dc9d6d61df42741b49 | -0.002913 | 0.006587 | -0.012860 | 2 |

Full per-circuit/seed metrics, confidence intervals, verification verdicts and resource records: [evaluation.json](./evaluation.json).
