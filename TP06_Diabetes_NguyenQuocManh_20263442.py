# ============================================================
# DIABETES DATASET - MACHINE LEARNING REGRESSION
# Q1: Dataset description and descriptive statistics
# Q2: Feature scaling inspection
# Q3: Train / Validation / Test split and 5-fold CV
# Q4: Constant Baseline and Ordinary Least Squares
# Q5: Ridge Regression
# Q6: Lasso Regression and variable selection
# Q7: Random Forest and hyperparameter tuning
# Q8: Small MLP, learning and validation curves
# Q9: Test evaluation and bootstrap confidence intervals
# Q10: Predicted versus true values
# Q11: Residual analysis and influential observations
# Q12: Linear coefficients and permutation importance
# Q13: Final model card
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes

from sklearn.model_selection import (
    train_test_split,
    KFold,
    GridSearchCV,
    learning_curve,
    validation_curve
)

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Use the same seed for data splits, shuffled CV, stochastic models
# and resampling so that the experimental protocol is reproducible.
RANDOM_STATE = 42

# Q1 - DATASET DESCRIPTION AND DESCRIPTIVE STATISTICS

print("\n========== Q1: DATASET DESCRIPTION ==========")

# Load raw data to prevent full-dataset scaling leakage
diabetes = load_diabetes(scaled=False)

# X contains one row per patient and one column per baseline predictor.
# y is the quantitative disease-progression score measured one year later.
X = diabetes.data
y = diabetes.target

feature_names = diabetes.feature_names

df = pd.DataFrame(
    X,
    columns=feature_names
)

df["target"] = y

# Display dataset information
print("Number of observations:", X.shape[0])
print("Number of predictors:", X.shape[1])
print("Feature names:", feature_names)
print("Dataset shape:", df.shape)

print("\nMissing values:", df.isnull().sum().sum())

# Describe the predictors and target
feature_description = {
    "age": "Age",
    "sex": "Sex",
    "bmi": "Body mass index",
    "bp": "Average blood pressure",
    "s1": "Total serum cholesterol",
    "s2": "Low-density lipoproteins",
    "s3": "High-density lipoproteins",
    "s4": "Total cholesterol / HDL",
    "s5": "Log of serum triglycerides",
    "s6": "Blood sugar level",
    "target": "Disease progression after one year"
}

print("\nVariable descriptions:")

for name, description in feature_description.items():
    print(f"{name}: {description}")

# Compute descriptive statistics
# These statistics are descriptive and are not used for fitting
# Transpose the descriptive table so that each variable occupies one row.
# The median and quartiles describe the distribution as well as mean and SD.
stats = df.describe().T

stats = stats[
    ["count", "mean", "std", "min",
     "25%", "50%", "75%", "max"]
]

print("\nDescriptive statistics:")
print(stats.round(4))

print(
    "\nThis is a regression problem because "
    "the target is a continuous numerical variable."
)

# Q2 - INSPECT FEATURE SCALING

print("\n========== Q2: FEATURE SCALING ==========")

# Define preprocessing requirements before model fitting
# Standardization is z = (x - mean) / std, not min-max normalization.
# Regularized and distance-based models depend on variable scales;
# tree splits depend on ordering, so scaling is not needed.
# The table also discusses model families not fitted in this experiment.
scaling_requirements = pd.DataFrame({
    "Model": [
        "Constant Baseline",
        "OLS",
        "Ridge",
        "Lasso",
        "Elastic Net",
        "KNN",
        "SVR",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "MLP"
    ],

    "Standardization": [
        "Not required",
        "Optional",
        "Required for comparable penalties",
        "Required for comparable penalties",
        "Required for comparable penalties",
        "Recommended",
        "Recommended",
        "Not required",
        "Not required",
        "Not required",
        "Recommended"
    ]
})

# Target scaling used by the implemented models
# For OLS, Ridge, Lasso and MLP, we also standardize y during fitting
# and convert predictions back to the original score before evaluation.
scaling_requirements["Target standardization"] = [
    "No", "Yes", "Yes", "Yes", "Optional", "Optional",
    "Optional", "No", "No", "No", "Yes"
]

print("\nScaling requirements:")
print(scaling_requirements.to_string(index=False))

# No scaler is fitted before splitting the data.

# Q3 - TRAIN / VALIDATION / TEST SPLIT

print("\n========== Q3: DATA SPLITTING ==========")

# Preserve original observation indices
observation_ids = np.arange(len(y))

# Reserve 20% of the original data for final evaluation (89 observations).
# The remaining 353 observations form the development set.
# Separate the final test set
(
    X_train_val,
    X_test,
    y_train_val,
    y_test,
    ids_train_val,
    ids_test
) = train_test_split(
    X,
    y,
    observation_ids,
    test_size=0.20,
    random_state=RANDOM_STATE
)

# Reserve 25% of the development set for validation, equivalent to
# approximately 20% of the original data. The split is 264 / 89 / 89.
# Split the development data into training and validation
(
    X_train,
    X_val,
    y_train,
    y_val,
    ids_train,
    ids_val
) = train_test_split(
    X_train_val,
    y_train_val,
    ids_train_val,
    test_size=0.25,
    random_state=RANDOM_STATE
)

print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Test set:", X_test.shape)

# Verify that the three subsets do not overlap
assert len(np.intersect1d(ids_train, ids_val)) == 0
assert len(np.intersect1d(ids_train, ids_test)) == 0
assert len(np.intersect1d(ids_val, ids_test)) == 0

print("Data subsets are disjoint.")



# Q2 - INSPECT SCALING USING TRAINING DATA ONLY

# Fit a diagnostic scaler using training data only
# This scaler is only used to verify the training means and standard
# deviations; each model will fit its own scaler independently.
diagnostic_scaler = StandardScaler()

X_train_scaled = diagnostic_scaler.fit_transform(X_train)

scaling_summary = pd.DataFrame({
    "Raw mean": X_train.mean(axis=0),
    "Raw std": X_train.std(axis=0),
    "Scaled mean": X_train_scaled.mean(axis=0),
    "Scaled std": X_train_scaled.std(axis=0)
}, index=feature_names)

# Diagnose target scaling on training data only.
# StandardScaler expects a 2D array, hence reshape(-1, 1).
# ravel() restores the target to a one-dimensional array.
diagnostic_y_scaler = StandardScaler()
y_train_scaled = diagnostic_y_scaler.fit_transform(
    y_train.reshape(-1, 1)
).ravel()

scaling_summary.loc["target"] = [
    y_train.mean(),
    y_train.std(),
    y_train_scaled.mean(),
    y_train_scaled.std()
]

print("\nQ2 - Training input and target scaling summary:")
print(scaling_summary.round(5))

# Q3 - DEFINE 5-FOLD CROSS-VALIDATION

print("\n========== 5-FOLD CROSS-VALIDATION ==========")

# Each of the five folds acts once as a CV validation fold while the
# other four fit the model. The fixed validation and test sets remain
# outside this inner CV procedure.
kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

for fold, (train_idx, val_idx) in enumerate(
    kfold.split(X_train),
    start=1
):

    print(f"\nFold {fold}")
    print("Training samples:", len(train_idx))
    print("Validation samples:", len(val_idx))


# DEFINE A FUNCTION TO EVALUATE REGRESSION MODELS
# All metrics use disease-progression score units after inverse scaling.
# MAE is the average absolute error; RMSE penalizes larger errors.
# R2 compares squared error with a mean-prediction reference on the
# evaluated subset. Higher is better, and R2 can be negative.
def evaluate_model(model, X_data, y_data):

    y_pred = model.predict(X_data)

    mae = mean_absolute_error(y_data, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_data, y_pred)
    )

    r2 = r2_score(y_data, y_pred)

    return mae, rmse, r2

# Q4 - CONSTANT BASELINE

print("\n========== Q4: CONSTANT BASELINE ==========")

# Predict the mean target value from the training set
# This reference ignores the predictors. A useful model should improve
# on the constant prediction without relying on test-set information.
baseline = DummyRegressor(strategy="mean")

baseline.fit(X_train, y_train)

print("Training target mean:", y_train.mean())

baseline_train = evaluate_model(
    baseline, X_train, y_train
)

baseline_val = evaluate_model(
    baseline, X_val, y_val
)


# Q4 - ORDINARY LEAST SQUARES
print("\n========== ORDINARY LEAST SQUARES ==========")

# Input and target scaling are fitted only on the training data
# OLS minimizes the sum of squared residuals. Scaling is optional for
# its predictions, but we use the same preprocessing as Ridge and Lasso.
# Pipeline fits X scaling during fit; TransformedTargetRegressor fits
# the y scaler and reverses the transformation automatically in predict.
ols = TransformedTargetRegressor(
    regressor=Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    transformer=StandardScaler()
)

ols.fit(X_train, y_train)

ols_train = evaluate_model(
    ols, X_train, y_train
)

ols_val = evaluate_model(
    ols, X_val, y_val
)

# Q4 - COMPARE BASELINE AND OLS

# Compare training and validation errors separately to assess generalization.
q4_results = pd.DataFrame(
    [
        ["Constant Baseline", "Training", *baseline_train],
        ["Constant Baseline", "Validation", *baseline_val],
        ["OLS", "Training", *ols_train],
        ["OLS", "Validation", *ols_val]
    ],
    columns=["Model", "Dataset", "MAE", "RMSE", "R2"]
)

print("\nQ4 - Model comparison:")
print(q4_results.round(4).to_string(index=False))

print(
    "\nThe constant baseline provides a minimum "
    "performance reference."
)

print(
    "OLS provides a simple and interpretable "
    "linear regression reference."
)

# Q5 - RIDGE REGRESSION

print("\n========== Q5: RIDGE REGRESSION ==========")

# Define logarithmically spaced regularization parameters
# Ridge adds an L2 penalty, lambda * sum(beta_j**2), to squared error.
# A logarithmic grid covers weak to strong regularization across
# several orders of magnitude without assuming an optimal scale.
lambdas = np.logspace(-4, 4, 100)

train_errors = []
val_errors = []
ridge_models = []

# Fit Ridge for each regularization parameter
for lam in lambdas:

    ridge = TransformedTargetRegressor(
        regressor=Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=lam))
        ]),
        transformer=StandardScaler()
    )

    # Fit every candidate on the same training subset; predict on the
    # separate validation subset without refitting its preprocessing.
    ridge.fit(X_train, y_train)

    y_train_pred = ridge.predict(X_train)
    y_val_pred = ridge.predict(X_val)

    train_rmse = np.sqrt(
        mean_squared_error(y_train, y_train_pred)
    )

    val_rmse = np.sqrt(
        mean_squared_error(y_val, y_val_pred)
    )

    # Save both errors to examine the effect of regularization.
    # A very high lambda can shrink coefficients too much and underfit.
    train_errors.append(train_rmse)
    val_errors.append(val_rmse)

    ridge_models.append(ridge)

train_errors = np.array(train_errors)
val_errors = np.array(val_errors)

# Q5 - SELECT THE BEST LAMBDA
# Select lambda using validation data only
# Choose the smallest validation RMSE, rather than the smallest
# training RMSE, to favor generalization to unseen observations.
best_index = np.argmin(val_errors)

best_lambda = lambdas[best_index]
best_val_rmse = val_errors[best_index]

best_ridge = ridge_models[best_index]

print("Best lambda:", best_lambda)
print("Minimum validation RMSE:", best_val_rmse)
print("Training RMSE at best lambda:", train_errors[best_index])

# Q5 - TRAINING AND VALIDATION ERROR PLOT

plt.figure(figsize=(9, 6))

plt.plot(
    lambdas,
    train_errors,
    label="Training RMSE",
    linewidth=2
)

plt.plot(
    lambdas,
    val_errors,
    label="Validation RMSE",
    linewidth=2
)

plt.axvline(
    best_lambda,
    linestyle="--",
    label=f"Best lambda = {best_lambda:.4g}"
)

plt.xscale("log")

plt.xlabel("Regularization parameter (lambda)")
plt.ylabel("RMSE")

plt.title("Q5 - Ridge Regression: Training and Validation Error")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Q6 - LASSO REGRESSION
print("\n========== Q6: LASSO REGRESSION ==========")

# Keep the original logarithmic grid; alpha is now expressed on the standardized target scale.
# Lasso uses an L1 penalty, lambda * sum(abs(beta_j)), which may set
# some coefficients to exactly zero. Alpha is tuned on standardized y.
lasso_lambdas = np.logspace(-4, 2, 100)

lasso_coefficients = []

# Compute coefficient paths using training data only
for lam in lasso_lambdas:

    lasso = TransformedTargetRegressor(
        regressor=Pipeline([
            ("scaler", StandardScaler()),

            ("model", Lasso(
                alpha=lam,
                max_iter=50000,
                tol=1e-6
            ))
        ]),
        transformer=StandardScaler()
    )

    lasso.fit(X_train, y_train)

    lasso_coefficients.append(
        # Store a separate copy of the standardized coefficient vector for
        # each lambda; the column index corresponds to the original feature.
        lasso.regressor_.named_steps["model"].coef_.copy()
    )

lasso_coefficients = np.array(lasso_coefficients)


# Q6 - SELECT LAMBDA USING 5-FOLD CROSS-VALIDATION
lasso_pipeline = TransformedTargetRegressor(
    regressor=Pipeline([
        ("scaler", StandardScaler()),

        ("model", Lasso(
            max_iter=50000,
            tol=1e-6
        ))
    ]),
    transformer=StandardScaler()
)

# Both input and target scalers are fitted separately inside each CV fold
# Grid search clones the whole estimator in each fold, so neither the
# X scaler nor the y scaler can learn from the CV validation fold.
# The nested parameter name follows the wrapper and pipeline steps.
lasso_search = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid={
        "regressor__model__alpha": lasso_lambdas
    },
    cv=kfold,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)

best_lasso = lasso_search.best_estimator_

best_lasso_lambda = lasso_search.best_params_[
    "regressor__model__alpha"
]

# Scikit-learn maximizes scores, so negative RMSE is used for tuning.
# Negate the winning mean CV score to report RMSE in its usual form.
best_lasso_cv_rmse = -lasso_search.best_score_

print("Best Lasso lambda:", best_lasso_lambda)
print("Best cross-validation RMSE:", best_lasso_cv_rmse)

# Q6 - EVALUATE THE SELECTED LASSO MODEL

lasso_train = evaluate_model(
    best_lasso, X_train, y_train
)

lasso_val = evaluate_model(
    best_lasso, X_val, y_val
)

q6_results = pd.DataFrame(
    [
        ["Lasso", "Training", *lasso_train],
        ["Lasso", "Validation", *lasso_val]
    ],
    columns=["Model", "Dataset", "MAE", "RMSE", "R2"]
)

print("\nQ6 - Lasso performance:")
print(q6_results.round(4).to_string(index=False))

# Q6 - LASSO COEFFICIENT PATHS

plt.figure(figsize=(10, 6))

for j, feature in enumerate(feature_names):

    plt.plot(
        lasso_lambdas,
        lasso_coefficients[:, j],
        label=feature,
        linewidth=1.8
    )

plt.axhline(
    0,
    color="black",
    linestyle="--",
    linewidth=1
)

plt.axvline(
    best_lasso_lambda,
    color="black",
    linestyle=":",
    linewidth=2,
    label=f"Best lambda = {best_lasso_lambda:.4g}"
)

plt.xscale("log")

plt.xlabel("Regularization parameter (lambda)")
plt.ylabel("Standardized regression coefficients")

plt.title("Q6 - Lasso Regression: Coefficient Paths")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Q6 - VARIABLE SELECTION
# Retrieve coefficients from the fitted pipeline
best_lasso_coef = best_lasso.regressor_.named_steps["model"].coef_

# Nonzero Lasso coefficients define the active variables. Zero only
# means the variable is omitted by this fitted model, not that it has
# no medical relevance or no correlation with the outcome.
selected_mask = best_lasso_coef != 0

lasso_coef_table = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": best_lasso_coef,
    "Selected": np.where(
        selected_mask,
        "Yes",
        "No"
    )
})

print("\nLasso coefficient table:")
print(lasso_coef_table.round(4).to_string(index=False))

selected_features = lasso_coef_table.loc[
    selected_mask, "Feature"
].tolist()

excluded_features = lasso_coef_table.loc[
    ~selected_mask, "Feature"
].tolist()

print("\nSelected variables:", selected_features)
print("Excluded variables:", excluded_features)

print("Number of selected variables:", len(selected_features))
print("Number of excluded variables:", len(excluded_features))

print("Total number of predictors:", X.shape[1])

# Q7 - RANDOM FOREST REGRESSION

print("\n========== Q7: RANDOM FOREST ==========")

# Tree-based models do not require feature standardization
# Random Forest averages 200 trees fitted to bootstrap samples.
# Bootstrap sampling and averaging reduce variance. The default
# max_features=1.0 lets each split consider all predictors.
# Use one worker per forest because the outer grid search is parallel.
rf = RandomForestRegressor(
    n_estimators=200,
    random_state=RANDOM_STATE,
    n_jobs=1
)

# Tune two model complexity parameters
# max_depth limits the number of splits along a path.
# min_samples_leaf prevents leaves with too few observations.
# Four values for each parameter give 16 combinations for five-fold CV.
rf_param_grid = {
    "max_depth": [3, 5, 8, None],
    "min_samples_leaf": [2, 5, 10, 20]
}

rf_search = GridSearchCV(
    estimator=rf,
    param_grid=rf_param_grid,
    cv=kfold,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

rf_search.fit(X_train, y_train)

best_rf = rf_search.best_estimator_

print("Best parameters:", rf_search.best_params_)
print("Best CV RMSE:", -rf_search.best_score_)

# Q7 - EVALUATE RANDOM FOREST

rf_train = evaluate_model(
    best_rf, X_train, y_train
)

rf_val = evaluate_model(
    best_rf, X_val, y_val
)

q7_results = pd.DataFrame(
    [
        ["Random Forest", "Training", *rf_train],
        ["Random Forest", "Validation", *rf_val]
    ],
    columns=["Model", "Dataset", "MAE", "RMSE", "R2"]
)

print("\nQ7 - Random Forest performance:")
print(q7_results.round(4).to_string(index=False))

# Q7 - HYPERPARAMETER TUNING RESULTS

rf_tuning_results = pd.DataFrame(
    rf_search.cv_results_
)

# Convert the negative CV scores to positive errors and sort the
# combinations from lowest to highest mean CV RMSE.
rf_tuning_results["CV RMSE"] = (
    -rf_tuning_results["mean_test_score"]
)

rf_tuning_results = rf_tuning_results[
    [
        "param_max_depth",
        "param_min_samples_leaf",
        "CV RMSE"
    ]
].sort_values("CV RMSE")

print("\nRandom Forest hyperparameter comparison:")
print(rf_tuning_results.round(4).to_string(index=False))


# Q8 - SMALL MULTILAYER PERCEPTRON

print("\n========== Q8: SMALL MLP ==========")

# Define a small neural network with one hidden layer
# The network has 10 inputs, one hidden layer of 8 ReLU neurons, and
# one linear regression output. A small architecture limits complexity.
# L-BFGS is a quasi-Newton optimizer suitable for this small dataset;
# the iteration and function-evaluation limits allow it time to converge.
mlp = MLPRegressor(
    hidden_layer_sizes=(8,),
    activation="relu",
    solver="lbfgs",
    max_iter=5000,
    max_fun=50000,
    random_state=RANDOM_STATE
)

# Feature scaling is fitted inside each training fold
mlp_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", mlp)
])

# Target scaling is also fitted inside each training fold
# Predictions are returned to the original target scale
mlp_model = TransformedTargetRegressor(
    regressor=mlp_pipeline,
    transformer=StandardScaler()
)

# Alpha is the MLP's L2 regularization strength. Test six values from
# 0.001 to 100 to compare weak and strong weight penalties.
mlp_alphas = np.logspace(-3, 2, 6)

mlp_param_grid = {
    "regressor__mlp__alpha": mlp_alphas
}

mlp_search = GridSearchCV(
    estimator=mlp_model,
    param_grid=mlp_param_grid,
    cv=kfold,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

mlp_search.fit(X_train, y_train)

best_mlp = mlp_search.best_estimator_

best_mlp_alpha = mlp_search.best_params_[
    "regressor__mlp__alpha"
]

print("Best MLP alpha:", best_mlp_alpha)
print("Best CV RMSE:", -mlp_search.best_score_)

# Q8 - EVALUATE THE SELECTED MLP

mlp_train = evaluate_model(
    best_mlp, X_train, y_train
)

mlp_val = evaluate_model(
    best_mlp, X_val, y_val
)

q8_results = pd.DataFrame(
    [
        ["MLP", "Training", *mlp_train],
        ["MLP", "Validation", *mlp_val]
    ],
    columns=["Model", "Dataset", "MAE", "RMSE", "R2"]
)

print("\nQ8 - MLP performance:")
print(q8_results.round(4).to_string(index=False))

# Q8 - NUMBER OF TRAINABLE PARAMETERS

# Count parameters directly from the fitted weight and bias arrays:
# 10*8 + 8*1 weights and 8 + 1 biases, for 97 trainable parameters.
fitted_mlp = best_mlp.regressor_.named_steps["mlp"]

number_weights = sum(
    w.size for w in fitted_mlp.coefs_
)

number_biases = sum(
    b.size for b in fitted_mlp.intercepts_
)

number_parameters = number_weights + number_biases

print("\nMLP architecture:")
print("Input neurons:", X_train.shape[1])
print("Hidden neurons:", 8)
print("Output neurons:", 1)

print("Number of weights:", number_weights)
print("Number of biases:", number_biases)
print("Total trainable parameters:", number_parameters)

print("Total dataset size:", X.shape[0])
print("Training samples:", X_train.shape[0])

# Compare the parameter count with 264 training observations.
# The ratio is expressed as a percentage, not an accuracy measure.
parameter_ratio = (
    number_parameters / X_train.shape[0]
) * 100

print(f"Parameter-to-sample ratio: {parameter_ratio:.2f}%")

# Q8 - LEARNING CURVE

# Refit the chosen architecture on progressively larger portions of
# each CV training fold. This curve measures sensitivity to sample
# size, not loss as a function of training epochs.
train_sizes, lc_train_scores, lc_val_scores = learning_curve(
    estimator=best_mlp,
    X=X_train,
    y=y_train,
    train_sizes=np.linspace(0.2, 1.0, 5),
    cv=kfold,
    scoring="neg_root_mean_squared_error",
    shuffle=True,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

lc_train_rmse = -lc_train_scores
lc_val_rmse = -lc_val_scores

# Average errors across folds for every training size. The shaded
# regions below show plus/minus one standard deviation across folds,
# not confidence intervals.
lc_train_mean = lc_train_rmse.mean(axis=1)
lc_train_std = lc_train_rmse.std(axis=1)

lc_val_mean = lc_val_rmse.mean(axis=1)
lc_val_std = lc_val_rmse.std(axis=1)

learning_results = pd.DataFrame({
    "Training samples": train_sizes,
    "Training RMSE": lc_train_mean,
    "CV RMSE": lc_val_mean
})

print("\nMLP learning curve results:")
print(learning_results.round(4).to_string(index=False))

plt.figure(figsize=(9, 6))

plt.plot(
    train_sizes,
    lc_train_mean,
    marker="o",
    label="Training RMSE"
)

plt.plot(
    train_sizes,
    lc_val_mean,
    marker="s",
    label="Cross-validation RMSE"
)

plt.fill_between(
    train_sizes,
    lc_train_mean - lc_train_std,
    lc_train_mean + lc_train_std,
    alpha=0.15
)

plt.fill_between(
    train_sizes,
    lc_val_mean - lc_val_std,
    lc_val_mean + lc_val_std,
    alpha=0.15
)

plt.xlabel("Number of training samples")
plt.ylabel("RMSE")

plt.title("Q8 - MLP Learning Curve")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Q8 - VALIDATION CURVE

# Hold the architecture fixed and vary alpha across the same CV folds.
# A large train/CV gap may indicate overfitting; large errors on both
# curves may indicate underfitting.
vc_train_scores, vc_val_scores = validation_curve(
    estimator=mlp_model,
    X=X_train,
    y=y_train,
    param_name="regressor__mlp__alpha",
    param_range=mlp_alphas,
    cv=kfold,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

vc_train_mean = (-vc_train_scores).mean(axis=1)
vc_val_mean = (-vc_val_scores).mean(axis=1)

vc_train_std = (-vc_train_scores).std(axis=1)
vc_val_std = (-vc_val_scores).std(axis=1)

mlp_validation_results = pd.DataFrame({
    "Alpha": mlp_alphas,
    "Training RMSE": vc_train_mean,
    "CV RMSE": vc_val_mean
})

print("\nMLP validation curve results:")
print(mlp_validation_results.round(4).to_string(index=False))

plt.figure(figsize=(9, 6))

plt.plot(
    mlp_alphas,
    vc_train_mean,
    marker="o",
    label="Training RMSE"
)

plt.plot(
    mlp_alphas,
    vc_val_mean,
    marker="s",
    label="Cross-validation RMSE"
)

plt.fill_between(
    mlp_alphas,
    vc_train_mean - vc_train_std,
    vc_train_mean + vc_train_std,
    alpha=0.15
)

plt.fill_between(
    mlp_alphas,
    vc_val_mean - vc_val_std,
    vc_val_mean + vc_val_std,
    alpha=0.15
)

plt.axvline(
    best_mlp_alpha,
    color="black",
    linestyle="--",
    label=f"Best alpha = {best_mlp_alpha:.4g}"
)

plt.xscale("log")

plt.xlabel("Regularization parameter (alpha)")
plt.ylabel("RMSE")

plt.title("Q8 - MLP Validation Curve")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Q9 - COMPARE MODELS ON THE VALIDATION SET

print("\n========== Q9: MODEL COMPARISON ==========")

# All six candidates already have fixed hyperparameters and have been
# fitted only on the training subset. Compare them on the same
# separate validation subset before opening the test set. Ridge was
# also tuned on this validation subset.
candidate_models = {
    "Constant Baseline": baseline,
    "OLS": ols,
    "Ridge": best_ridge,
    "Lasso": best_lasso,
    "Random Forest": best_rf,
    "MLP": best_mlp
}

validation_results = []

# Compare models before accessing the final test set
for name, model in candidate_models.items():

    mae, rmse, r2 = evaluate_model(
        model, X_val, y_val
    )

    validation_results.append(
        [name, mae, rmse, r2]
    )

validation_table = pd.DataFrame(
    validation_results,
    columns=["Model", "MAE", "RMSE", "R2"]
)

validation_table = validation_table.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\nValidation performance:")
print(validation_table.round(4).to_string(index=False))

# Q9 - SELECT THE FINAL MODEL

# Fix the final model before evaluating the test set
# The validation ranking, not the later test ranking, fixes the final
# model. This protects the test estimate from selection bias.
final_model_name = validation_table.loc[0, "Model"]

print("\nSelected final model:", final_model_name)

print(
    "Best validation RMSE:",
    validation_table.loc[0, "RMSE"]
)

print(
    "The final model will not be changed "
    "after observing test performance."
)


# Q9 - REFIT MODELS ON TRAINING + VALIDATION DATA

# Once model selection is complete, combine training and validation
# samples to refit all candidates using 353 development observations.
X_train_final = np.vstack(
    (X_train, X_val)
)

y_train_final = np.concatenate(
    (y_train, y_val)
)

ids_train_final = np.concatenate(
    (ids_train, ids_val)
)

print("\nFinal training samples:", X_train_final.shape[0])
print("Test samples:", X_test.shape[0])

final_models = {}
test_predictions = {}
test_results = []

for name, model in candidate_models.items():

    # Clone the model with fixed hyperparameters
    # Cloning preserves the selected hyperparameters but discards the
    # fitted weights and scaling statistics from the initial training fit.
    model_final = clone(model)

    # Refit the entire pipeline using development data only
    model_final.fit(
        X_train_final,
        y_train_final
    )

    final_models[name] = model_final

    # Final evaluation on the untouched test set
    # Evaluate each refitted candidate on exactly the same 89 test samples.
    # Keep predictions in memory for the bootstrap and diagnostic plots.
    y_pred = model_final.predict(X_test)

    test_predictions[name] = y_pred

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    test_results.append(
        [name, mae, rmse, r2]
    )

test_table = pd.DataFrame(
    test_results,
    columns=["Model", "MAE", "RMSE", "R2"]
)


# Q9 - BOOTSTRAP CONFIDENCE INTERVALS

# Estimate sampling uncertainty of test RMSE using a percentile bootstrap.
# The model stays fixed: this does not include uncertainty from
# retraining, resplitting the data or choosing the hyperparameters.
def bootstrap_rmse_ci(
    y_true,
    y_pred,
    n_bootstrap=3000,
    confidence=0.95,
    random_state=RANDOM_STATE
):

    rng = np.random.default_rng(random_state)

    n_samples = len(y_true)

    bootstrap_rmse = []

    for _ in range(n_bootstrap):

        # Resample paired observations with replacement
        indices = rng.choice(
            n_samples,
            size=n_samples,
            replace=True
        )

        # Apply identical indices to targets and predictions to preserve pairs.
        y_true_boot = y_true[indices]
        y_pred_boot = y_pred[indices]

        rmse_boot = np.sqrt(
            mean_squared_error(
                y_true_boot,
                y_pred_boot
            )
        )

        bootstrap_rmse.append(rmse_boot)

    # For a 95% interval, retain the 2.5th and 97.5th percentiles
    # of the 3,000 bootstrap RMSE values.
    alpha = 1 - confidence

    lower = np.percentile(
        bootstrap_rmse,
        100 * alpha / 2
    )

    upper = np.percentile(
        bootstrap_rmse,
        100 * (1 - alpha / 2)
    )

    return lower, upper


# Q9 - COMPUTE CONFIDENCE INTERVALS FOR ALL MODELS

ci_lower = []
ci_upper = []

for name in test_table["Model"]:

    lower, upper = bootstrap_rmse_ci(
        y_test,
        test_predictions[name]
    )

    ci_lower.append(lower)
    ci_upper.append(upper)

test_table["RMSE CI Lower"] = ci_lower
test_table["RMSE CI Upper"] = ci_upper

# Sorting the test results is only for presentation. Do not select
# the final model again even if another model has a smaller test RMSE.
test_table = test_table.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\nQ9 - Final test performance:")
print(test_table.round(4).to_string(index=False))

# Retrieve the model previously selected on validation data
final_model = final_models[final_model_name]

print("\nFinal selected model:", final_model_name)

print(
    test_table[
        test_table["Model"] == final_model_name
    ].round(4).to_string(index=False)
)


# Q9 - TEST RMSE WITH CONFIDENCE INTERVALS

# Each point is a test RMSE; the vertical segment spans its bootstrap
# interval. Overlap does not demonstrate equivalence or superiority.
positions = np.arange(len(test_table))

plt.figure(figsize=(10, 6))

plt.scatter(
    positions,
    test_table["RMSE"],
    color="black",
    marker="o",
    label="Test RMSE",
    zorder=3
)

plt.vlines(
    positions,
    test_table["RMSE CI Lower"],
    test_table["RMSE CI Upper"],
    color="black",
    linewidth=1.5,
    label="95% bootstrap CI"
)

plt.scatter(
    positions,
    test_table["RMSE CI Lower"],
    color="black",
    marker="_"
)

plt.scatter(
    positions,
    test_table["RMSE CI Upper"],
    color="black",
    marker="_"
)

plt.xticks(
    positions,
    test_table["Model"],
    rotation=20
)

plt.ylabel("Test RMSE")

plt.title(
    "Q9 - Model Comparison with 95% Bootstrap Confidence Intervals"
)

plt.legend()
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()


# Q10 - PREDICTED VERSUS TRUE VALUES

print("\n========== Q10: PREDICTED VS TRUE ==========")

# Reuse predictions from the previously selected model
y_final_pred = test_predictions[final_model_name]

# Positive residuals mean underprediction; negative residuals mean
# overprediction. These are computed in the original target units.
residuals = y_test - y_final_pred

# Fit a descriptive trend line for interpretation only
# Fit predicted values against true values only to describe calibration.
# A slope below one suggests compressed predictions; this line is
# not used to correct predictions or retrain the regression model.
slope, intercept = np.polyfit(
    y_test,
    y_final_pred,
    1
)

print("Final model:", final_model_name)
print("Trend slope:", slope)
print("Trend intercept:", intercept)

print("Mean residual:", residuals.mean())

print(
    "Residual standard deviation:",
    residuals.std(ddof=1)
)

print(
    "Test RMSE:",
    np.sqrt(mean_squared_error(y_test, y_final_pred))
)

min_value = min(
    y_test.min(),
    y_final_pred.min()
)

max_value = max(
    y_test.max(),
    y_final_pred.max()
)

line_values = np.linspace(
    min_value,
    max_value,
    100
)

# Identify the five largest absolute prediction errors
# Rank by absolute residual so that large errors in either direction
# are identified. The indices refer to test-array positions.
outlier_indices = np.argsort(
    np.abs(residuals)
)[-5:][::-1]


# Q10 - SCATTER PLOT

plt.figure(figsize=(8, 7))

plt.scatter(
    y_test,
    y_final_pred,
    alpha=0.7,
    label="Test observations"
)

# Ideal prediction line
plt.plot(
    line_values,
    line_values,
    color="black",
    linestyle="--",
    label="Ideal prediction: y = x"
)

# Descriptive trend line
plt.plot(
    line_values,
    slope * line_values + intercept,
    color="red",
    linewidth=2,
    label=f"Trend slope = {slope:.3f}"
)

plt.scatter(
    y_test[outlier_indices],
    y_final_pred[outlier_indices],
    facecolors="none",
    edgecolors="red",
    s=120,
    linewidths=1.5,
    label="Five largest errors"
)

plt.xlabel("True disease-progression values")
plt.ylabel("Predicted disease-progression values")

plt.title(
    f"Q10 - Predicted vs True Values: {final_model_name}"
)

plt.xlim(min_value - 10, max_value + 10)
plt.ylim(min_value - 10, max_value + 10)

# Use equal scales on both axes to make the ideal y = x line meaningful.
plt.gca().set_aspect(
    "equal",
    adjustable="box"
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()


# Q10 - DISPLAY DIFFICULT OBSERVATIONS

# Map test-array positions back to original observation IDs, so the
# identified difficult cases can be traced to the original dataset.
outlier_table = pd.DataFrame({
    "Observation ID": ids_test[outlier_indices],
    "True value": y_test[outlier_indices],
    "Predicted value": y_final_pred[outlier_indices],
    "Residual": residuals[outlier_indices],
    "Absolute error": np.abs(
        residuals[outlier_indices]
    )
})

print("\nFive observations with the largest errors:")
print(outlier_table.round(4).to_string(index=False))


# Q11 - RESIDUAL ANALYSIS

print("\n========== Q11: RESIDUAL ANALYSIS ==========")

print("Final model:", final_model_name)
print("Mean residual:", residuals.mean())
print("Residual standard deviation:", residuals.std(ddof=1))
print("Minimum residual:", residuals.min())
print("Maximum residual:", residuals.max())

# Inspect possible systematic prediction errors
# Pearson correlation can reveal a linear residual trend. Skip it
# when predictions are constant because the correlation is undefined.
if np.std(y_final_pred) > 0:

    residual_correlation = np.corrcoef(
        y_final_pred,
        residuals
    )[0, 1]

    print(
        "Correlation between predictions and residuals:",
        residual_correlation
    )

# Inspect residual spread across prediction ranges
residual_data = pd.DataFrame({
    "Predicted": y_final_pred,
    "Residual": residuals
})

# Group predictions into quartiles to compare residual spread in
# different target ranges; repeated edges are dropped if necessary.
if residual_data["Predicted"].nunique() > 1:

    residual_data["Prediction group"] = pd.qcut(
        residual_data["Predicted"],
        q=4,
        duplicates="drop"
    )

    residual_group_summary = residual_data.groupby(
        "Prediction group",
        observed=True
    )["Residual"].agg(
        ["count", "mean", "std"]
    )

    print("\nResidual statistics by prediction range:")
    print(residual_group_summary.round(4))


# Q11 - RESIDUAL PLOT

plt.figure(figsize=(9, 6))

plt.scatter(
    y_final_pred,
    residuals,
    alpha=0.7,
    label="Test observations"
)

plt.axhline(
    0,
    color="black",
    linestyle="--",
    label="Zero residual"
)

plt.scatter(
    y_final_pred[outlier_indices],
    residuals[outlier_indices],
    facecolors="none",
    edgecolors="red",
    s=120,
    label="Five largest errors"
)

plt.xlabel("Predicted values")
plt.ylabel("Residuals (True - Predicted)")

plt.title(
    f"Q11 - Residual Analysis: {final_model_name}"
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()


# Q11 - COOK'S DISTANCE FOR OLS

# Cook's distance is calculated for the fitted OLS model,
# using development observations rather than test observations.

q11_ols = final_models["OLS"]

# Retrieve the scaler fitted on development data only
X_ols_scaled = q11_ols.regressor_.named_steps[
    "scaler"
].transform(X_train_final)

# Construct the OLS design matrix with intercept
q11_design = np.column_stack(
    (np.ones(len(X_train_final)), X_ols_scaled)
)

q11_n = len(y_train_final)
# Use the effective rank of the design matrix (including the intercept)
# to determine the residual degrees of freedom.
q11_p = np.linalg.matrix_rank(q11_design)

q11_ols_residuals = (
    y_train_final
    - q11_ols.predict(X_train_final)
)

# Compute leverage using the pseudoinverse
# Leverage is the diagonal of the projection matrix H = X * pinv(X).
# The row-wise product computes that diagonal without forming all of H.
q11_leverage = np.sum(
    q11_design * np.linalg.pinv(q11_design).T,
    axis=1
)

# Protect against roundoff near leverage 1, which would otherwise
# cause division by zero in Cook's distance.
q11_leverage = np.clip(
    q11_leverage,
    0,
    1 - 1e-12
)

# Estimate residual variance
# Estimate the OLS noise variance as residual sum of squares divided
# by n - p, on the original target scale.
q11_mse = np.sum(
    q11_ols_residuals**2
) / (q11_n - q11_p)

# Compute Cook's distance
# Cook's distance combines residual size and leverage to measure each
# development observation's potential influence on the OLS fit.
q11_cook = (
    q11_ols_residuals**2 / (q11_p * q11_mse)
) * (
    q11_leverage / (1 - q11_leverage)**2
)

# Reference threshold for potentially influential observations
# The 4/n rule is an exploratory flag, not proof that a sample is wrong.
# Keep every sample unless there is independent evidence of bad data.
q11_threshold = 4 / q11_n

q11_flagged = np.flatnonzero(
    q11_cook > q11_threshold
)

print("\nCook's distance threshold:", q11_threshold)

print(
    "Potentially influential OLS observations:",
    len(q11_flagged)
)

# Report original observation IDs, leverage and residuals for flagged
# cases. The plot uses their positions in the development array.
q11_cook_table = pd.DataFrame({
    "Observation ID": ids_train_final[q11_flagged],
    "Cook distance": q11_cook[q11_flagged],
    "Leverage": q11_leverage[q11_flagged],
    "OLS residual": q11_ols_residuals[q11_flagged]
})

q11_cook_table = q11_cook_table.sort_values(
    "Cook distance",
    ascending=False
)

print("\nPotentially influential observations:")
print(q11_cook_table.round(5).to_string(index=False))

print(
    "\nNo observations were removed because "
    "large errors or high influence alone do not "
    "establish data quality problems."
)


# Q11 - COOK'S DISTANCE PLOT

plt.figure(figsize=(10, 5))

plt.vlines(
    np.arange(q11_n),
    0,
    q11_cook,
    linewidth=1
)

plt.axhline(
    q11_threshold,
    color="red",
    linestyle="--",
    label=f"Threshold = {q11_threshold:.4f}"
)

plt.scatter(
    q11_flagged,
    q11_cook[q11_flagged],
    color="red",
    s=20,
    label="Potentially influential observations"
)

plt.xlabel("Development observation position")
plt.ylabel("Cook's distance")

plt.title("Q11 - OLS Influence Analysis")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()


# Q12 - LINEAR COEFFICIENTS AND PERMUTATION IMPORTANCE

print("\n========== Q12: FEATURE IMPORTANCE ==========")

# Retrieve Ridge coefficients in standardized X and y units
# A Ridge coefficient gives the change in standardized y for a one-SD
# increase in its predictor, holding all other predictors fixed.
q12_coef = final_models[
    "Ridge"
].regressor_.named_steps["model"].coef_

# Evaluate permutation importance on held-out test data
# This analysis does not modify or select any model.
# Shuffle one test feature at a time while keeping the fitted forest
# unchanged. The importance is the increase in RMSE from that shuffle.
# Repeat 50 times to estimate the mean and variability of the effect.
q12_perm = permutation_importance(
    estimator=final_models["Random Forest"],
    X=X_test,
    y=y_test,
    scoring="neg_root_mean_squared_error",
    n_repeats=50,
    random_state=RANDOM_STATE,
    n_jobs=1
)

# Q12 - FEATURE IMPORTANCE COMPARISON

q12_table = pd.DataFrame({
    "Feature": feature_names,
    "Ridge coefficient": q12_coef,
    "Absolute coefficient": np.abs(q12_coef),
    "Permutation importance": q12_perm.importances_mean,
    "Permutation std": q12_perm.importances_std
})

# Compare rankings because the importance measures
# have different units and interpretations.
# Use coefficient magnitudes because either positive or negative
# coefficients may be important. Rank 1 means greatest importance.
q12_table["Ridge rank"] = q12_table[
    "Absolute coefficient"
].rank(ascending=False)

q12_table["RF rank"] = q12_table[
    "Permutation importance"
].rank(ascending=False)

q12_table["Rank difference"] = np.abs(
    q12_table["Ridge rank"] - q12_table["RF rank"]
)

print("\nFeature importance comparison:")

print(
    q12_table.sort_values(
        "Ridge rank"
    ).round(4).to_string(index=False)
)

# Spearman correlation between feature rankings
# Pearson correlation of the ranks is Spearman rank correlation.
# A low correlation indicates that the two rankings often disagree.
q12_corr = q12_table["Ridge rank"].corr(
    q12_table["RF rank"]
)

print("\nSpearman rank correlation:", q12_corr)


# Q12 - AGREEMENT AND DISAGREEMENT

# Compare the top three features using set intersection and symmetric
# difference to identify agreement and disagreement.
q12_linear_top = set(
    q12_table.nlargest(
        3, "Absolute coefficient"
    )["Feature"]
)

q12_rf_top = set(
    q12_table.nlargest(
        3, "Permutation importance"
    )["Feature"]
)

print("\nTop three Ridge features:")
print(sorted(q12_linear_top))

print("\nTop three Random Forest features:")
print(sorted(q12_rf_top))

print("\nShared top-three features:")
print(sorted(q12_linear_top & q12_rf_top))

print("\nDifferent top-three features:")
print(sorted(q12_linear_top ^ q12_rf_top))

print("\nLargest ranking disagreements:")

print(
    q12_table.nlargest(
        3, "Rank difference"
    )[
        ["Feature", "Ridge rank",
         "RF rank", "Rank difference"]
    ].to_string(index=False)
)

print(
    "\nRanking differences may result from nonlinear "
    "relationships, feature interactions and correlations."
)

print(
    "Feature importance does not establish causality."
)


# Q12 - FEATURE IMPORTANCE COMPARISON PLOT

# Compare rankings visually, not raw bar lengths across the two panels:
# Ridge uses standardized coefficient magnitudes while the forest uses
# RMSE increases. Forest error bars show the SD of permutation repeats.
fig_q12, axes_q12 = plt.subplots(
    1, 2,
    figsize=(12, 6)
)

q12_sorted = q12_table.sort_values(
    "Absolute coefficient"
)

axes_q12[0].barh(
    q12_sorted["Feature"],
    q12_sorted["Absolute coefficient"]
)

axes_q12[0].set_title(
    "Ridge: absolute coefficients"
)

axes_q12[0].set_xlabel(
    "Absolute coefficient (SD y per SD X)"
)

q12_sorted_rf = q12_table.sort_values(
    "Permutation importance"
)

axes_q12[1].barh(
    q12_sorted_rf["Feature"],
    q12_sorted_rf["Permutation importance"],
    xerr=q12_sorted_rf["Permutation std"]
)

axes_q12[1].axvline(
    0,
    color="black",
    linewidth=1
)

axes_q12[1].set_title(
    "Random Forest: permutation importance"
)

axes_q12[1].set_xlabel(
    "Increase in test RMSE"
)

fig_q12.suptitle(
    "Q12 - Feature Importance Comparison"
)

fig_q12.tight_layout()


# Q13 - FINAL MODEL CARD

print("\n========== Q13: FINAL MODEL CARD ==========")

# Retrieve the metrics of the model selected earlier in Q9, rather
# than simply taking the first row of the test ranking.
q13_test = test_table.loc[
    test_table["Model"] == final_model_name
].iloc[0]

q13_val = validation_table.loc[
    validation_table["Model"] == final_model_name
].iloc[0]

q13_runner = validation_table.iloc[1]

q13_baseline = test_table.loc[
    test_table["Model"] == "Constant Baseline"
].iloc[0]

# Compute improvement relative to the constant baseline
# Relative reduction = (baseline RMSE - model RMSE) / baseline RMSE.
# A positive value means the selected model improves over the baseline.
q13_improvement = (
    (
        q13_baseline["RMSE"]
        - q13_test["RMSE"]
    )
    / q13_baseline["RMSE"]
) * 100

# Validation performance gap
# Measure the difference between the two best validation RMSEs.
# A small gap alone cannot establish statistical superiority.
q13_val_gap = (
    q13_runner["RMSE"]
    - q13_val["RMSE"]
)

# Model-specific advantages and limitations
q13_properties = {

    "Ridge":
        "L2 regularization, low complexity "
        "and interpretable coefficients.",

    "Lasso":
        "L1 regularization and sparse, "
        "interpretable coefficients.",

    "OLS":
        "Simple and interpretable linear relationships "
        "without regularization.",

    "Random Forest":
        "Captures nonlinear relationships and interactions, "
        "but is less interpretable than linear models.",

    "MLP":
        "Captures nonlinear relationships, but is less "
        "interpretable and sensitive to small samples.",

    "Constant Baseline":
        "Very simple, but ignores all predictors."
}


# Q13 - SELECTED HYPERPARAMETERS

# Record the chosen settings for each candidate so the selected model
# can be described without manually copying numerical results.
q13_hyperparameters = {

    "Constant Baseline": {
        "strategy": "mean"
    },

    "OLS": {
        "fit_intercept": True
    },

    "Ridge": {
        "alpha": float(best_lambda)
    },

    "Lasso": {
        "alpha": float(best_lasso_lambda)
    },

    "Random Forest": {
        "n_estimators": 200,
        **rf_search.best_params_
    },

    "MLP": {
        "hidden_layer_sizes": (8,),
        "activation": "relu",
        "solver": "lbfgs",
        "alpha": float(best_mlp_alpha)
    }
}

# Q13 - CREATE THE MODEL CARD

# The card summarizes the intended educational use, split, settings,
# performance, uncertainty and limitations. All metrics come from
# the fitted experiment, not hard-coded expected results.
q13_card = {

    "Final model":
        final_model_name,

    "Intended use":
        "Educational prediction of diabetes progression "
        "one year after baseline.",

    "Dataset":
        f"{len(y)} observations and "
        f"{X.shape[1]} baseline predictors.",

    "Preprocessing":
        "Raw features are loaded without global scaling. "
        "StandardScaler is fitted on both X and y for OLS, Ridge, "
        "Lasso and MLP, only on training data or inside each "
        "cross-validation training fold. Predictions are automatically "
        "inverse-transformed to original y units. "
        "The constant baseline and Random Forest use raw features and target.",

    "Validation design":
        f"{len(y_train)} training samples, "
        f"{len(y_val)} validation samples and "
        f"{len(y_test)} test samples. "
        "Five-fold CV for Lasso, Random Forest and MLP. "
        "Validation tuning for Ridge.",

    "Hyperparameters":
        str(q13_hyperparameters[final_model_name]),

    "Final training":
        f"{len(y_train_final)} development observations.",

    "Validation RMSE":
        f"{q13_val['RMSE']:.4f}",

    "Test MAE":
        f"{q13_test['MAE']:.4f}",

    "Test RMSE":
        f"{q13_test['RMSE']:.4f}",

    "Test R2":
        f"{q13_test['R2']:.4f}",

    "Baseline improvement":
        f"{q13_improvement:.2f}% reduction in test RMSE "
        "relative to the constant baseline.",

    "Uncertainty":
        f"95% bootstrap RMSE confidence interval: "
        f"[{q13_test['RMSE CI Lower']:.4f}, "
        f"{q13_test['RMSE CI Upper']:.4f}]. "
        "Based on 3000 paired bootstrap resamples "
        "and conditional on the fitted model.",

    "Model selection":
        f"Selected using the lowest validation RMSE "
        f"before test evaluation. "
        f"Second-best model: {q13_runner['Model']} "
        f"(validation RMSE = {q13_runner['RMSE']:.4f}). "
        f"Validation RMSE gap = {q13_val_gap:.4f}.",

    "Model advantages":
        q13_properties[final_model_name],

    "Error analysis":
        f"Mean test residual = {residuals.mean():.4f}. "
        "Difficult and potentially influential observations "
        "were investigated without removing any samples.",

    "Limitations":
        "Small sample size, correlated predictors, "
        "sensitivity to data splitting, possible selection "
        "optimism and lack of external validation. "
        "Small differences in validation performance "
        "do not establish statistical superiority. "
        "Bootstrap intervals do not capture all "
        "training and model-selection uncertainty.",

    "Restrictions":
        "Not validated for clinical diagnosis "
        "or treatment decisions.",

    "Reproducibility":
        f"Random state = {RANDOM_STATE}; "
        "fixed data split, five-fold cross-validation, "
        "explicit hyperparameter grids and "
        "3000 bootstrap resamples."
}

# Q13 - DISPLAY FINAL MODEL CARD

for q13_key, q13_value in q13_card.items():

    print(f"\n{q13_key}:")
    print(q13_value)


# DISPLAY ALL FIGURES

# Display every figure from the actual experiment after all calculations.
plt.show()

