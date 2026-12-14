# GBCT source provenance

The supplied GBCT source was adapted for seeded comparisons. The duplicate unmodified source copies are not included in this compact distribution. The original hashes below are retained for provenance, not as hashes of the packaged adapters.
The benchmark integration uses a seeded copy where only fixed KMeans random_state values are externalized.
For trial seed `s`, original random states `(0, 1, 5)` become `(s+0, s+1, s+5)`; therefore seed=0 reproduces the supplied source RNG configuration.

## SHA256
- `ball_divide_cluster_final.py`: `4cf6e60f6039965d5b3332da62bd82fd009f180d3a8404b2dcc2a75ed14de28f`
- `evaluation.py`: `f5e249cd3704e816db1ff919de0e6aae944eb309f0d39d385cbba11bd62e6ab8`
- `main.py`: `eb0ef642aa6ae317b976b8286c7fa6938eebe8b4097f2e5409f57ccc4e8bb494`
- `GranularBallGeneration.py`: `fe1473d77d2fd7316241cc68e854aaf44b020f97280dce1304f3d9689e1da77c`
- `HyperBallClustering_acceleration_note.py`: `04d165dda629c2841590938fc97868ccd895980b0e39ef1c056eb8548205139a`
