# RunPod checklist

1. Clone repository.
2. Put the two UNSW-NB15 CSV files in `data/raw/`.
3. Run `nvidia-smi` and record the GPU screenshot.
4. Run `pip install -r requirements.txt`.
5. Run `python run_experiment.py --shap-sample 1000 --bootstrap 500`.
6. Inspect `results/tables/model_metrics.csv`, `model_metrics_ci.csv`, `top_features.csv`, `risk_summary.csv` and all PNG figures.
7. Use only the actual generated values in the research paper.
