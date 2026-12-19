# Part B - Stage 3: Neural Network Challenger

## Method

- Model: sklearn MLPRegressor
- Hidden layers: (64, 32)
- Activation: ReLU
- Optimizer: Adam
- Early stopping: enabled
- Random state: 42
- Validation split: 20%, random state 42
- Preprocessing: median imputation, standard scaling and one-hot encoding

## Validation results

| Model              |     RMSE |      MAE |           R2 |
|:-------------------|---------:|---------:|-------------:|
| Mean Baseline      | 14.172   | 11.2473  | -0.000525403 |
| ElasticNet         |  6.38958 |  4.90403 |  0.79662     |
| MLP Neural Network |  6.72841 |  5.1529  |  0.774478    |

## Best validation model

- Model: ElasticNet
- RMSE: 6.3896
- MAE: 4.9040
- R2: 0.7966

## Interpretation

The neural network is evaluated as a challenger. It does not automatically replace ElasticNet. The final model choice should be based on validation performance and reproducibility.
