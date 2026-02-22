# 🏠 Housing Price Prediction — Azure ML Experiment

A machine learning experiment developed in **Azure Machine Learning** to predict housing prices using a Kaggle dataset. The experiment was tracked with **MLflow** inside the Azure ML workspace.

---

## 📦 Dataset

**Source:** [Housing Price — Kaggle](https://www.kaggle.com/datasets/jenyraja/housing-price)

The dataset contains **545 housing records** with the following variables:

| Variable | Type | Description |
|---|---|---|
| `price` | int | House price (target) |
| `area` | int | Area in square feet |
| `bedrooms` | int | Number of bedrooms |
| `bathrooms` | int | Number of bathrooms |
| `stories` | int | Number of floors |
| `mainroad` | object | Access to main road |
| `guestroom` | object | Guest room availability |
| `basement` | object | Basement availability |
| `hotwaterheating` | object | Hot water heating |
| `airconditioning` | object | Air conditioning |
| `parking` | int | Number of parking spaces |
| `prefarea` | object | Preferred area |
| `furnishingstatus` | object | Furnishing status |

---

## 🔬 What was done?

The notebook runs a complete ML pipeline, from data loading to model registration in Azure ML.

### 1. Connection and data loading
Connected to the Azure ML workspace using `MLClient` with `DefaultAzureCredential`. The dataset was registered as a Data Asset (`uri_file`) in the Azure datastore and read directly from there with pandas.

### 2. Preprocessing
A scikit-learn pipeline was built with:
- **Numerical features:** mean imputation + `StandardScaler`
- **Categorical features:** median imputation + `OneHotEncoder`
- **Target transformation:** `log1p` / `expm1` via `TransformedTargetRegressor` to stabilize price variance

### 3. Model selection
Three models were trained and compared on the test set:

| Model | RMSE | R² |
|---|---|---|
| LinearRegression | 1,240,266 | 0.6657 |
| RandomForestRegressor | 1,320,033 | 0.6213 |
| DecisionTreeRegressor | 1,758,413 | 0.3280 |

✅ **`LinearRegression` was selected** as the best model based on lowest RMSE.

### 4. Cross-validation
**5-fold cross-validation** was applied to the winning model:
- Average RMSE: **1,013,921**
- Standard deviation: **166,550**

### 5. Final evaluation and MLflow tracking
The model was evaluated on both the validation and test sets. All metrics were logged in MLflow under the experiment `housing_data_test-experiment` in Azure ML:

- `rmse val`, `mae val`, `r2 val`
- `rmse test`, `mae test`, `r2 test`
- `cross validation rmse`

The model was saved as an MLflow artifact (`lineal_regression`) and is available in the Azure ML run.

---

## 📊 Results

**Linear Regression** proved to be the best fit for this dataset, explaining approximately **66.6% of price variance** (R² ≈ 0.67). The logarithmic transformation of the target variable improved training stability given the high dispersion in housing prices. Tree-based models underperformed, likely due to the relatively small dataset size (545 records) which limits their generalization capacity.

---

## 🧪 Azure ML Experiment

- **Workspace:** `testmachinelearningresource`
- **Experiment:** `housing_data_test-experiment`
- **Tracking:** MLflow integrated with Azure ML
- **Datastore:** `testsaresource` (Azure Blob Storage)
- **Data Asset:** `housing_data_test` v1
