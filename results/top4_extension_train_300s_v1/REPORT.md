# Extended 300-second training comparison

Complete: True. Existing QALM/Sol results reused; 1200 new jobs.

Same 150 training circuits, seeds 0/1, four workers; no held-out claim.
QALM/Sol ran in the earlier batch, so comparisons can include effects of machine load across batches.
Failed circuit/seed blocks are excluded from every method, without penalties.
Seed-average within circuits, then weight circuits equally.

| Method | Gate gain vs QALM | CX gain | Depth gain |
|---|---:|---:|---:|
| Neon_qalm_static_twoway | 2.547% | 0.059% | 1.290% |
| Sol_annealing_cool_local_basins | 2.196% | 3.458% | -1.432% |
| Neon_annealing_multiscale_hop | 1.530% | 1.008% | -1.629% |
| Neon_bandit_ducb_adaptive | 1.090% | 0.964% | -0.666% |
| Opus_annealing_fixedk_lowtemp | 0.863% | 1.340% | -2.773% |
