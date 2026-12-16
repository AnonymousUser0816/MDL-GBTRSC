# MDL-GBTRSC

Minimum Description Length based Granular-Ball Tree Regularization for Spectral Clustering.

## Framework

<p align="center">
  <img src="./Framework.png" width="100%" alt="Framework of MDL-GBTRSC">
</p>

<p align="center">
  <em>Overview of the MDL-GBTRSC framework.</em>
</p>

## Contents

- `MDL-GBTRSC.py`: standalone algorithm.
- `Benchmark/`: benchmark, baseline, supplementary experiment and statistical analysis scripts.
- `Results/`: numerical experimental outputs, including run-level benchmark records and the dataset inventory.

The benchmark and supplementary implementations are retained separately to preserve their original experimental protocols.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Reproduce reported statistics

```bash
python Benchmark/statistical_analysis.py
python Benchmark/supplementary_analysis.py
```

These scripts use the supplied numerical records. Benchmark statistics use unrounded observations and average ranks for ties. Generated files are written to `outputs/`.

## Run experiments

The 38 benchmark datasets listed in `Results/datasets.csv` are included in `datasets/Real/` and `datasets/Synthetic1/`. Run the following commands from the repository root.

```bash
python MDL-GBTRSC.py
python Benchmark/run_benchmark.py
python Benchmark/run_benchmark.py --suite ablation split structural k numerical runtime scaling
python Benchmark/run_supplementary.py
```

The benchmark uses 18 real and 20 synthetic datasets. All observations participate in clustering; explicitly labeled noise is excluded when determining the reference cluster count and evaluating the main ARI and NMI results. Supplementary comparisons use their paired full-model results. Runtime and numerical results may vary across environments.

The recorded supplementary environment uses Python 3.12.9, NumPy 1.26.1, SciPy 1.15.3 and scikit-learn 1.7.2. Exact versions for every dependency are unavailable.

---



