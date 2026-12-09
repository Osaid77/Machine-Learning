import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder, TargetEncoder
from sklearn.model_selection import train_test_split

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.inspection import permutation_importance


from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

import joblib




patients = pd.read_csv("Hospital_Inpatient_Discharges_(SPARCS_De-Identified)__2024_20261205.csv")

print(patients.shape)
print(patients.columns)
print(patients.dtypes)
print(patients.isna().mean() * 100)

print(patients.nunique())           # Checking high-cardinality features if >50 categories


# print(patients["APR MDC Description"].value_counts())          # Examining each feature & determining where it belongs below.  > 50 categories = high_cardinality feature

# These are all ordinal features. I'm examining their content to put it in the ordinal pipeline
# print(patients["Age Group"].value_counts())
# print(patients["APR Severity of Illness Code"].value_counts())
# print(patients["APR Severity of Illness Description"].value_counts())     # Both this & below are minor - mod - maj - extreme - undetermined
# print(patients["APR Risk of Mortality"].value_counts())



patients["Emergency Department Indicator"] = np.where(patients["Emergency Department Indicator"] == "Y", 1, 0)
# "Emergency Department Indicator" is binary in nature but it has Y/N values for it, so we convert them into into 0/1 instead





patients.loc[patients["Birth Weight"] == "UNKN", "Birth Weight"] = np.nan    # I've to np.nan this value to be able to convert dtype from obj to float

patients["Birth Weight"] = patients["Birth Weight"].astype(float)





patients.loc[patients["Length of Stay"] == "120+", "Length of Stay"] = "120"      # LOS is a string dtype currently

patients["Length of Stay"] = patients["Length of Stay"].astype(int)      # it was a string so I converted it





############# Experiment 1: Retrospective LOS using all the features in the dataset: 

numerical_features = ["Birth Weight", "Total Charges", "Total Costs"]   # 3     # "Discharge Year" was excluded because all the 2,196,737 records belong to the year 2024

categorical_features = ["Health Service Area", "Gender", "Race", "Ethnicity", "Zip Code", "Type of Admission", "Patient Disposition", 
    "APR MDC Description", "APR Medical Surgical Description", "Payment Typology 1", "Payment Typology 2", "Payment Typology 3"] # 12

high_cardinality_features = ["Hospital County", "Operating Certificate Number", "Permanent Facility Id", "Facility Name", 
    "CCSR Diagnosis Description", "CCSR Procedure Description", "APR DRG Description"]   # 7

ordinal_features = ["Age Group", "APR Severity of Illness Description", "APR Risk of Mortality"]     # 3

binary_features = ["Emergency Department Indicator"]   # 1


# print(patients["CCSR Diagnosis Code"].value_counts())           # They're equivalent so we keep Description only 
# print(patients["CCSR Diagnosis Description"].value_counts())  

# print(patients["CCSR Procedure Code"].value_counts())           # They're equivalent so we keep Description only 
# print(patients["CCSR Procedure Description"].value_counts())    

# print(patients["APR Severity of Illness Code"].value_counts())           # They're equivalent so we keep Description only 
# print(patients["APR Severity of Illness Description"].value_counts())    




############# Experiment 2: Predicting LOS by the admission time only, so we use the features available at admission only: 

# You can comment out above retrospective features and use these instead if you want to apply experiment 2


# numerical_features = ["Birth Weight"]   # 1     # "Discharge Year" was excluded because all the 2,196,737 records belong to the year 2024


# categorical_features = ["Health Service Area", "Gender", "Race", "Ethnicity", "Zip Code", "Type of Admission"] # 6

# high_cardinality_features = ["Hospital County", "Operating Certificate Number", "Permanent Facility Id", "Facility Name"]   # 4

# ordinal_features = ["Age Group"]     # 1

# binary_features = ["Emergency Department Indicator"]   # 1






X = patients[numerical_features + categorical_features + high_cardinality_features + ordinal_features + binary_features]
y = patients["Length of Stay"]


X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.15/0.85, random_state=42)


target_summary = pd.Series({
    "mean": y_train.mean(),
    "median": y_train.median(),
    "std": y_train.std(),
    "min": y_train.min(),
    "max": y_train.max(),
    "skewness": y_train.skew(),
    "25th_percentile": y_train.quantile(0.25),
    "75th_perc": y_train.quantile(0.75),
    "95th_perc": y_train.quantile(0.95),
    "99th_perc": y_train.quantile(0.99)
})
print(target_summary.round(3))


numerical_summary = pd.DataFrame({
    "mean": X_train[numerical_features].mean(),
    "median": X_train[numerical_features].median(),
    "skewness": X_train[numerical_features].skew(),
    "missing_%": X_train[numerical_features].isna().mean() * 100
}).sort_values("skewness", ascending=False)

print(numerical_summary)


categorical_summary = pd.DataFrame({
    "nunique": X_train[categorical_features].nunique(),
    "mode": X_train[categorical_features].mode().loc[0],   # return the most frequent category in the feature
    "missing_%": X_train[categorical_features].isna().mean() * 100,
})
print(categorical_summary)


high_cardinality_summary = pd.DataFrame({
    "nunique": X_train[high_cardinality_features].nunique(),
    "mode": X_train[high_cardinality_features].mode().loc[0],   # return the most frequent category in the feature
    "missing_%": X_train[high_cardinality_features].isna().mean() * 100,
})
print(high_cardinality_summary)


binary_summary = pd.DataFrame({
    "nunique": X_train[binary_features].nunique(),
    "count_0": (X_train[binary_features] == 0).sum(),
    "count_1": (X_train[binary_features] == 1).sum(),
    "percentage_0": (X_train[binary_features] == 0).mean() * 100,
    "percentage_1": (X_train[binary_features] == 1).mean() * 100,
    "missing_%": X_train[binary_features].isna().mean() * 100
})
print(binary_summary.round(3))







numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

high_cardinality_pipeline = Pipeline([
    ("target", TargetEncoder(target_type="continuous", smooth="auto", cv=3, shuffle=True, random_state=42))
])

binary_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True))
])

ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),       
    ("encoder", OrdinalEncoder(categories=[                   # The order of these lists must match ordinal_features list exactly. As below
        ["0-17", "18-29", "30-49", "50-69", "70 or Older"],       # value counts in order from small/unsure to bigger
        ["Undetermined", "Minor", "Moderate", "Major", "Extreme"],        # remove for experiment 2
        ["Undetermined", "Minor", "Moderate", "Major", "Extreme"],        # remove for experiment 2
        ], handle_unknown="use_encoded_value", unknown_value=-1))
])


# ordinal_features = ["Age Group", "APR Severity of Illness Description", "APR Risk of Mortality"]
# print(patients[ordinal_features].value_counts())       Check each one to write it in the categories
# In experiment 2, must remove categories of these features: "APR Severity of Illness Description", "APR Risk of Mortality"




preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features),
    ("binary", binary_pipeline, binary_features),
    ("high_cardinality", high_cardinality_pipeline, high_cardinality_features),
    ("ordinal", ordinal_pipeline, ordinal_features)
])






models = {
    "dummy_med": DummyRegressor(strategy="median"),
    "dummy_mean": DummyRegressor(strategy="mean"),
    "linr": LinearRegression(),
    "ridge": Ridge(random_state=42),
    "dt": DecisionTreeRegressor(random_state=42),
    "rf": RandomForestRegressor(n_jobs=1, random_state=42, max_features=0.5, max_samples=0.25, bootstrap=True, min_samples_leaf=10),    # bootstrap=True, max_features, max_samples, could be tuned but in this project w this laptop NO    They're implemented here but could be tuned
    "hgb": HistGradientBoostingRegressor(random_state=42, max_features=0.5, early_stopping=True)
}





param_grids = {
    "ridge": {
        "model__alpha": [0.1, 0.3, 0.5, 1.0]
    },

    "dt": {
        "model__max_depth": [5, 10, 15],
        "model__min_samples_leaf": [10, 15, 20]
    },

    "rf": {
        "model__n_estimators": [30, 50],      # These parameters 2b Tuned    not above w rf
        "model__max_depth": [10, 15],
    },
    "hgb": {
        "model__learning_rate": [0.05, 0.1],
        "model__max_iter": [50, 100],
        "model__max_leaf_nodes": [15, 20]
    }
}

cv = KFold(n_splits=3, shuffle=True, random_state=42)


scoring = {
    "mae": "neg_mean_absolute_error",        # must include neg for MAE & RMSE. Will be used in GridSearch & RandomizedSearchCV
    "r2": "r2",
    "rmse": "neg_root_mean_squared_error"
}


results = []

fitted_pipes = {}


for name, model in models.items():
    print(f"Training {name}...", flush=True)


    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    if name in ["dummy_med", "dummy_mean", "linr"]:
        pipe.fit(X_train, y_train)
        best_score = None
        best_params = {}

    else:
        if name in ["ridge", "dt"]:      #    
            search = GridSearchCV(estimator=pipe, param_grid=param_grids[name], scoring=scoring, cv=cv, n_jobs=1, refit="mae", verbose=3)

        elif name in ["rf", "hgb"]:    
            search = RandomizedSearchCV(estimator=pipe, param_distributions=param_grids[name], n_iter=4, scoring=scoring, cv=cv, refit="mae", n_jobs=1, random_state=42, verbose=3)

        search.fit(X_train, y_train)
        best_score = -search.best_score_       # Since we're refitting using -ve MAE, this converts the best cross-validation score back into a +ve MAE expressed in days.
        best_params = search.best_params_
        pipe = search.best_estimator_


    
    if name in ["linr", "ridge", "dt", "rf", "hgb"]:
        fitted_pipes[name] = pipe



    # Original - Validation
    pipe_pred = pipe.predict(X_val)          

    mae = mean_absolute_error(y_val, pipe_pred)
    rmse = root_mean_squared_error(y_val, pipe_pred)
    r2 = r2_score(y_val, pipe_pred)

    residuals = y_val - pipe_pred                # y actual - y pred

    mean_residual = residuals.mean()
    median_residual = residuals.median()
    std_residual = residuals.std()

    underpred_perc = (residuals > 0).mean() * 100
    overpred_perc = (residuals < 0).mean() * 100



    # Original - Train                         # determines if overfitting happened 
    pipe_pred_train = pipe.predict(X_train)

    mae_train = mean_absolute_error(y_train, pipe_pred_train)
    rmse_train = root_mean_squared_error(y_train, pipe_pred_train)
    r2_train = r2_score(y_train, pipe_pred_train)


    results.append({        # each model produces 1 row
        "model": name,

        "MAE": mae,
        "RMSE": rmse,
        "r2": r2,

        "MAE_train": mae_train,
        "RMSE_train": rmse_train,
        "r2_train": r2_train,


        "mean_resid": mean_residual,
        "med_resid": median_residual,
        "std_resid": std_residual,
        "underpred_%": underpred_perc,
        "overpred_%": overpred_perc,

        "best_score": best_score,
        "best_params": best_params

    })


results_df = pd.DataFrame(results)

joblib.dump(fitted_pipes, "fitted_pipes.joblib")

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 1000)    
pd.set_option("display.expand_frame_repr", False)   

print(results_df.round(3))


results_df.to_csv("model_results.csv", index=False)



##############



##### linr - ridge coeff

linr_pipe = fitted_pipes["linr"]
ridge_pipe = fitted_pipes["ridge"]

features = linr_pipe.named_steps["preprocessor"].get_feature_names_out()

linr_coef = linr_pipe.named_steps["model"].coef_         
ridge_coef = ridge_pipe.named_steps["model"].coef_

feature_coeff = pd.DataFrame({
    "features": features,
    "linr_coef": linr_coef,
    "ridge_coef": ridge_coef
})

print(feature_coeff.sort_values("linr_coef", ascending=False).round(3))
print()
print(feature_coeff.sort_values("ridge_coef", ascending=False).round(3))

print()

print(feature_coeff[(feature_coeff["linr_coef"] > 0) & (feature_coeff["ridge_coef"] < 0)].sort_values("linr_coef", ascending=False))
print(feature_coeff[(feature_coeff["linr_coef"] < 0) & (feature_coeff["ridge_coef"] > 0)].sort_values("ridge_coef", ascending=False))

print("Corr score between linr & ridge:", feature_coeff["linr_coef"].corr(feature_coeff["ridge_coef"]))

feature_coeff.to_csv("linear_reg_coeff.csv", index=False)




##############


# Tree importances dt - rf

dt_pipe = fitted_pipes["dt"]
rf_pipe = fitted_pipes["rf"]

features = dt_pipe.named_steps["preprocessor"].get_feature_names_out()

dt_imp = dt_pipe.named_steps["model"].feature_importances_
rf_imp = rf_pipe.named_steps["model"].feature_importances_

tree_importances = pd.DataFrame({
    "features": features,

    "dt_imp": dt_imp,
    "rf_imp": rf_imp 
})

print(tree_importances.sort_values("dt_imp", ascending=False).round(3))
print()
print(tree_importances.sort_values("rf_imp", ascending=False).round(3))

print("Corr score between dt_imp and rf_imp:", tree_importances["dt_imp"].corr(tree_importances["rf_imp"]))

tree_importances.to_csv("tree_importances.csv", index=False)




##############

# Permu imp

scoring={
    "mae": "neg_mean_absolute_error",           # we rmvd r2 cuz we don't need it for perm imp
    "rmse": "neg_root_mean_squared_error"
}

linr_pipe = fitted_pipes["linr"]
ridge_pipe = fitted_pipes["ridge"]
dt_pipe = fitted_pipes["dt"]
rf_pipe = fitted_pipes["rf"]
hgb_pipe = fitted_pipes["hgb"]

features = X_val.columns

linr_imp = permutation_importance(linr_pipe, X_val, y_val, n_repeats=5, n_jobs=1, random_state=42, scoring=scoring, max_samples=0.4)     # don't put the name of the score as in classification
ridge_imp = permutation_importance(ridge_pipe, X_val, y_val, scoring=scoring, n_repeats=5, n_jobs=1, random_state=42, max_samples=0.4)
dt_imp = permutation_importance(dt_pipe, X_val, y_val, scoring=scoring, n_repeats=5, n_jobs=1, random_state=42, max_samples=0.4)
rf_imp = permutation_importance(rf_pipe, X_val, y_val, scoring=scoring, n_repeats=5, n_jobs=1, random_state=42, max_samples=0.4)
hgb_imp = permutation_importance(hgb_pipe, X_val, y_val, scoring=scoring, n_repeats=5, n_jobs=1, random_state=42, max_samples=0.4)
# max_samples: This reduces each permuted evaluation to approximately 0.4 of validation observations. It produces an estimated importance rather than evaluating every validation observation during every permutation.

permu_imp = pd.DataFrame({
    "features": features,

    "linr_imp_mae_m": linr_imp["mae"].importances_mean,
    "linr_imp_mae_s": linr_imp["mae"].importances_std,

    "ridge_imp_mae_m": ridge_imp["mae"].importances_mean,
    "ridge_imp_mae_s": ridge_imp["mae"].importances_std,

    "dt_imp_mae_m": dt_imp["mae"].importances_mean,
    "dt_imp_mae_s": dt_imp["mae"].importances_std,

    "rf_imp_mae_m": rf_imp["mae"].importances_mean,
    "rf_imp_mae_s": rf_imp["mae"].importances_std,

    "hgb_imp_mae_m": hgb_imp["mae"].importances_mean,
    "hgb_imp_mae_s": hgb_imp["mae"].importances_std,



    "linr_imp_rmse_m": linr_imp["rmse"].importances_mean,
    "linr_imp_rmse_s": linr_imp["rmse"].importances_std,

    "ridge_imp_rmse_m": ridge_imp["rmse"].importances_mean,
    "ridge_imp_rmse_s": ridge_imp["rmse"].importances_std,

    "dt_imp_rmse_m": dt_imp["rmse"].importances_mean,
    "dt_imp_rmse_std": dt_imp["rmse"].importances_std,

    "rf_imp_rmse_m": rf_imp["rmse"].importances_mean,
    "rf_imp_rmse_std": rf_imp["rmse"].importances_std,

    "hgb_imp_rmse_m": hgb_imp["rmse"].importances_mean,
    "hgb_imp_rmse_s": hgb_imp["rmse"].importances_std
})


print(permu_imp.sort_values("linr_imp_mae_m", ascending=False).round(3))
print(permu_imp.sort_values("dt_imp_mae_m", ascending=False).round(3))

print()

print("Corr score between linr & ridge MAE:", permu_imp["linr_imp_mae_m"].corr(permu_imp["ridge_imp_mae_m"]))
print("Corr score between linr & dt MAE:", permu_imp["linr_imp_mae_m"].corr(permu_imp["dt_imp_mae_m"]))
print("Corr score between dt & rf MAE:", permu_imp["dt_imp_mae_m"].corr(permu_imp["rf_imp_mae_m"]))
print("Corr score between rf & hgb MAE:", permu_imp["rf_imp_mae_m"].corr(permu_imp["hgb_imp_mae_m"]))


print()

print(permu_imp.sort_values("linr_imp_rmse_m", ascending=False).round(3))
print(permu_imp.sort_values("dt_imp_rmse_m", ascending=False).round(3))

print()

print("Corr score between linr & ridge RMSE:", permu_imp["linr_imp_rmse_m"].corr(permu_imp["ridge_imp_rmse_m"]))
print("Corr score between linr & dt RMSE:", permu_imp["linr_imp_rmse_m"].corr(permu_imp["dt_imp_rmse_m"]))
print("Corr score between dt & rf RMSE:", permu_imp["dt_imp_rmse_m"].corr(permu_imp["rf_imp_rmse_m"]))
print("Corr score between rf & hgb RMSE:", permu_imp["rf_imp_rmse_m"].corr(permu_imp["hgb_imp_rmse_m"]))


permu_imp.to_csv("permutation_importance.csv", index=False)

print()






#####      # testing set


rf_pipe = fitted_pipes["rf"]

test_pred = rf_pipe.predict(X_test)

test_mae = mean_absolute_error(y_test, test_pred)
test_rmse = root_mean_squared_error(y_test, test_pred)
test_r2 = r2_score(y_test, test_pred)

test_residuals = y_test - test_pred                # y actual - y pred

mean_residual = test_residuals.mean()
median_residual = test_residuals.median()
std_residual = test_residuals.std()

underpred_perc = (test_residuals > 0).mean() * 100
overpred_perc = (test_residuals < 0).mean() * 100

test_results = []

test_results.append({
    "model": "rf",
    "MAE": test_mae,
    "RMSE": test_rmse,
    "r2": test_r2,

    "mean_resid": mean_residual,
    "med_resid": median_residual,
    "std_resid": std_residual,
    "underpred_%": underpred_perc,
    "overpred_%": overpred_perc,
})


test_results_df = pd.DataFrame(test_results)

print(test_results_df.round(3))

test_results_df.to_csv("test_results.csv", index=False)
