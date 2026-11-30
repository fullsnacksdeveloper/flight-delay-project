# Predicting U.S. Domestic Flight Delays Using Historical Flight Data

**Florida International University | CAP 5768 – Introduction to Data Science | Fall 2026**

Alejandro Enriquez · Malcolm Sims · Jon-Paul Boland

## Project overview

This project investigates whether U.S. domestic flight arrival delays can be predicted using information available before departure. A flight is classified as delayed when it arrives at least 15 minutes after its scheduled arrival (`ArrDel15 = 1`). The goal is to assess predictive performance and determine whether historical delay rates improve predictions beyond scheduled flight characteristics.

### Research objectives

1. Evaluate how much predictive power scheduled flight characteristics provide.
2. Determine whether historical airline, airport and route delay rates improve model performance.
3. Compare logistic regression, random forest, XGBoost and a supplementary multilayer perceptron against a majority-class benchmark.

## Dataset

Source: [Bureau of Transportation Statistics – TranStats](https://www.transtats.bts.gov/), Reporting Carrier On-Time Performance (1987–present).

Four yearly samples of 500,000 flights from 2022–2025 were combined. The exact original sampling procedure was not documented. Canceled and diverted flights were excluded because the arrival-delay outcome is unavailable for these flights.

| Statistic | Value |
|---|---:|
| Original observations | 2,000,000 |
| Canceled flights removed | 33,977 |
| Diverted flights removed | 5,006 |
| Cleaned observations | 1,961,017 |
| Airlines | 17 |
| Origin airports | 378 |
| Routes | 7,483 |
| Delayed flights | 21.2% |

Place the original project samples in `data/raw/` as `flights_2022_sample.csv`, `flights_2023_sample.csv`, `flights_2024_sample.csv`, and `flights_2025_sample.csv`. Downloading fresh BTS records does not guarantee reproduction of the exact original samples.

## Methodology

### Chronological split

| Split | Years | Flights |
|---|---|---:|
| Training | 2022–2023 | 977,661 |
| Validation | 2024 | 492,109 |
| Test | 2025 | 491,247 |

The preprocessing transformations were fitted on training data. Model settings and classification thresholds were selected using validation data. Test data were excluded from model fitting and threshold selection, but were examined during initial exploratory analysis. Neural networks were added after the original test comparison, so their results are supplementary.

### Feature sets

- **Set A:** Reporting airline, origin, destination, month, day of week, scheduled departure hour, scheduled arrival hour, distance and scheduled elapsed time.
- **Set B:** Set A plus historical delay rates for airline, origin airport, destination airport and route.

Historical rates use outcomes from strictly earlier dates, assuming those outcomes are available at prediction time. Categorical features are one-hot encoded and numerical features scaled. Sparse matrices contain 825 features for Set A and 829 for Set B. Actual arrival delays and other post-departure outcomes are not used as predictors.

### Models and selection

| Model | Configuration |
|---|---|
| Dummy classifier | Majority-class prediction |
| Logistic regression | C in {0.1, 1}; unweighted or balanced classes |
| Random forest | 100 trees; depth 15 or 25; minimum leaf size 20 or 10; class weighting explored |
| XGBoost | Depth 6, learning rate 0.1, up to 150 rounds, early stopping, positive-class weighting explored |
| Neural network | Two hidden layers (64 and 32 neurons), ReLU, dropout 0.2, weighted binary cross-entropy, Adam, learning rate 0.001 |

Traditional configurations were ranked by validation ROC-AUC, with average precision and F1 as tie-breakers. The neural networks used batches of 4,096, up to 15 epochs and early stopping with patience 3 based on validation ROC-AUC. The best checkpoints occurred at epochs 6 (A) and 2 (B). Classification thresholds for trained models maximize validation F1 and are then fixed for test evaluation.

## Results

### Model comparison

| Model | Set | Validation AUC | Test accuracy | Test precision | Test recall | Test F1 | Test AUC | Test AP |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy | — | 0.5000 | 0.7765 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2235 |
| Logistic regression | A | 0.6561 | 0.6069 | 0.3083 | 0.6104 | 0.4097 | 0.6458 | 0.3303 |
| Logistic regression | B | 0.6572 | 0.6134 | 0.3117 | 0.6040 | 0.4112 | 0.6489 | 0.3340 |
| Random forest | A | 0.6562 | 0.5976 | 0.3045 | 0.6238 | 0.4093 | 0.6480 | 0.3314 |
| Random forest | B | 0.6537 | 0.5764 | 0.2977 | 0.6590 | 0.4101 | 0.6467 | 0.3292 |
| XGBoost | A | 0.6580 | 0.5987 | 0.3048 | 0.6209 | 0.4089 | 0.6474 | 0.3332 |
| XGBoost | B | 0.6559 | 0.5754 | 0.2967 | 0.6564 | 0.4086 | 0.6436 | 0.3294 |
| Neural network | A | 0.6628 | 0.5953 | 0.3049 | 0.6334 | 0.4116 | 0.6530 | 0.3412 |
| **Neural network** | **B** | **0.6636** | 0.5892 | 0.3051 | 0.6562 | **0.4165** | **0.6559** | **0.3438** |

AP = average precision. ROC-AUC measures ranking discrimination. Precision, recall and F1 describe performance at the validation-selected cutoff.

### Key findings

- Neural Network B achieved the highest observed validation and test ROC-AUC, test F1 and test average precision. Its test AUC improved by about 0.007 over Logistic Regression B.
- The dummy classifier achieved high accuracy but detected no delayed flights, illustrating the importance of metrics suited to class imbalance.
- Historical features improved test ROC-AUC for logistic regression and neural networks, but reduced it for random forest and XGBoost. The separately tuned configurations are not a controlled ablation.
- Departure hour, arrival hour and month were the strongest features in Neural Network B's grouped permutation importance analysis (20,000 test observations, three repetitions per feature).
- Neural Network B detected about 65.6% of delayed flights, but only 30.5% of its delay warnings were correct. It struggled with unusual early-morning delays.
- Neural Network B took approximately 95 seconds to train in the recorded CPU run; logistic regression remained faster. Runtime comparisons are descriptive, not controlled benchmarks.

The results support delay-risk screening rather than a standalone operational alert. Statistical significance of differences between models was not established.

## Repository structure

The intended organization is shown below. Generated directories are populated by running the notebooks.

```text
flight-delay-project/
├── data/
│   ├── raw/                     # Original yearly CSV samples
│   └── processed/               # Cleaned data, engineered features
│       └── model_ready/         # Sparse matrices, labels, IDs and metadata
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_data_preprocessing.ipynb
│   ├── 05_baseline_model.ipynb
│   ├── 06_random_forest.ipynb
│   ├── 07_xgboost.ipynb
│   ├── 08_model_evaluation.ipynb
│   ├── 09_historical_feature_analysis.ipynb
│   ├── 10_feature_importance_error_analysis.ipynb
│   ├── 11_final_visualizations.ipynb
│   ├── 12_neural_network.ipynb
│   ├── 13_integrated_model_analysis.ipynb
│   └── 14_updated_final_visualizations.ipynb
├── models/                      # Trained models and configurations
├── results/                     # Evaluation tables and predictions
├── figures/
│   ├── final/                   # Original figures
│   └── final_updated/           # Figures including neural networks
├── requirements.txt
└── README.md
```

## Reproducing the project

Python 3.13 was used in the local development environment. A CPU is sufficient; CUDA is optional. Install Git LFS if the repository stores large files through LFS.

```bash
git clone https://github.com/fullsnacksdeveloper/flight-delay-project.git
cd flight-delay-project
git lfs pull
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux use `source .venv/bin/activate`. Then:

```bash
python -m pip install -r requirements.txt
cd notebooks
python -m jupyter lab
```

Select the virtual environment kernel and run notebooks 01–14 in numerical order. Start Jupyter from `notebooks/` so relative paths resolve correctly. The first five notebooks prepare data and baseline models; 06–11 train and evaluate traditional models; 12–14 train neural networks and consolidate and visualize the complete results. Use the corrected, executed version of notebook 13. No retraining is needed to inspect existing saved outputs. Training times and minor numerical differences can vary by hardware and library version.

### Main outputs

- `data/processed/flights_cleaned.csv` and `flights_features.parquet`
- `results/final_test_results.csv` — original traditional model comparison
- `results/neural_network_test_results.csv` — supplementary neural network results
- `results/integrated_test_results.csv` and `integrated_validation_results.csv` — complete comparisons
- `results/integrated_historical_impact_pp.csv` — historical feature effects
- `results/integrated_nn_b_permutation_importance.csv` — grouped feature importance
- `results/integrated_nn_b_subgroups.csv` — subgroup evaluation
- `figures/final_updated/figure_manifest.csv` — index of final PNG and SVG figures

## Limitations and future work

- Weather, aircraft rotation, inbound delays and air traffic information were unavailable.
- The analysis is conditional on completed flights and uses sampled historical records.
- Historical rates may be unstable for rare groups and depend on timely availability of previous outcomes.
- The test year was explored descriptively before modeling; the neural network was added after the original test comparison.
- Hyperparameter searches were limited and performance differences were not tested for statistical significance.
- Class-weighted outputs are risk scores, not necessarily calibrated probabilities.

Future work could incorporate operational and weather data, improve calibration, evaluate cost-sensitive thresholds, and validate on a new unseen year.

## Contributors

- **Alejandro Enriquez** — data collection, cleaning and exploratory analysis.
- **Malcolm Sims** — feature engineering and model development.
- **Jon-Paul Boland** — data cleaning, model evaluation, visualization and report preparation.

## References

- Bureau of Transportation Statistics. Reporting Carrier On-Time Performance. [TranStats](https://www.transtats.bts.gov/).
- Rebollo, J. J., & Balakrishnan, H. (2014). Characterization and prediction of air traffic delays. *Transportation Research Part C*, 44, 231–241.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*, 785–794.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html).
