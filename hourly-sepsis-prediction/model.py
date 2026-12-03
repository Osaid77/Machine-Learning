import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from sklearn.calibration import calibration_curve, CalibratedClassifierCV

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, classification_report, brier_score_loss

from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from sklearn.inspection import permutation_importance

import joblib


# longitudinal clinical machine learning.
# groupby() -> sort_values() -> ffill()

# patients = patients.sort_values(["Patient_ID", "Hour"], ascending=True).reset_index(drop=True)

# numerical_features = ["Lactate", "BUN", "Calcium", "Creatinine"]    # gather all numerical features not just these but maybe +30 numerical features. 

# patients[numerical_features] = patients.groupby("Patient_ID")[numerical_features].ffill()       # forward fill all of them!







patients = pd.read_csv("Scikit-Learn/Dataset.csv")

print(patients)
print(patients.shape)
print(patients.columns)
patients.info()
print(patients.describe())
print(patients.size)
print(patients["Patient_ID"].size)     # rows/records per patient      

print(patients["SepsisLabel"].value_counts())
print(patients["SepsisLabel"].value_counts(normalize=True) * 100)     # What percentage of +ve label? normalize=True makes it % and then * 100

print(patients[patients["Patient_ID"] == 1])   # Has 53 hrs/records.     Notice it shows u the number of row in the beginning

# 27,916 hourly observations have positive sepsis labels
# One pt can have many hrs wo sepsis label 1 and then label one came later, like 10 total rows and only 3 rows of label 1
# + class label = 1.79% only and that's extremely imbalanced

print()

print(patients.nunique())
print(patients["Hour"].nunique())     # 336
print(patients["Patient_ID"].nunique())


print()

print(patients.loc[patients["SepsisLabel"] == 1, "SepsisLabel"])


print(patients.loc[patients["SepsisLabel"] == 1, "Patient_ID"])
# This code tells us how many patients really had sepsis 

print()


print((patients.isna().mean() * 100).sort_values(ascending=False))        # Hourly missingness 

print()

print(patients["Hour"].value_counts())        # This tells you how many records exist for each observation hour.
print(patients["Hour"].value_counts(normalize=True) * 100)     # What percentage of hourly observations are positive?
print(patients["Patient_ID"].value_counts())        # How many observations does each patient have?


print()


print(patients.groupby("Patient_ID")["HR"].mean())
print(patients.groupby("Patient_ID")[["HR", "Temp", "O2Sat"]].mean())

print(patients.groupby("Patient_ID"))      # Conceptually, Pandas separates your 1.55 million observations into 40,336 patient groups. Each patient in his own hrs records

print(patients.groupby("Patient_ID").size())     # counts all rows per patient         Counts missing & repeated values 

print(patients.groupby("Patient_ID").size().describe())
# This gives you the mean, standard deviation, minimum, maximum, median and quartiles of the number of observations per patient.
# Based on your dataset dimensions, the average patient has approximately 38.48 hourly observations.


print(patients.groupby("Patient_ID")["Lactate"].count())      # counts non-missing measurements per each pt         Doesn't count missing just repeated


print(patients.groupby("Patient_ID")["Lactate"].nunique())    # counts distinct non-missing values per each patient    Doesn't count missing, Doesn't count repeated




print(patients.groupby("Patient_ID")["SepsisLabel"].count())      # Every row has received a sepsis label whether 0 or 1, that's why we use max instead as we did above. Right way:

print(patients.groupby("Patient_ID")["SepsisLabel"].max().value_counts())       # 37404, 2932     so only 2932 pts had sepsis


print(patients.groupby("Patient_ID")["Lactate"].count())     # how many patients actually received a lactate investigation at least once.

lactate_counts = patients.groupby("Patient_ID")["Lactate"].count()

print((lactate_counts == 0).mean() * 100)    # The percentage of patients who never had a recorded lactate measurement.
print((lactate_counts == 1).mean() * 100)


features = ["Lactate", "BUN", "Calcium", "Creatinine"]

features_count = patients.groupby("Patient_ID")[features].count()

patient_missingness = ((features_count == 0).mean() * 100) 

print(patient_missingness)


######

print(patients.sort_values(["Patient_ID", "Hour"]))

print(patients.sort_values(["Patient_ID", "Hour"], ascending=True).reset_index(drop=True))         # grouping columns become regular columns w reset_index()

patients = patients.sort_values(["Patient_ID", "Hour"], ascending=True).reset_index(drop=True)


print(patients.duplicated(subset=["Patient_ID", "Hour"]).sum())      # 0 = No duplicates       

# print(patients[patients.duplicated(subset=["Patient_ID", "Hour"])])     # see the duplicates if they exist

# patients = patients.drop_duplicates(subset=["Patient_ID", "Hour"], keep="first")         # if they exist remove them with this 


patients["Lactate"] = patients.groupby("Patient_ID")["Lactate"].ffill()      # groupby so each pt has its own Lactate, so it doesn't go to the next pt, ffill(limit=2) so only next 2 rows/hrs filled

# The groupby("Patient_ID") ensures that we never carry a measurement from one patient to another.






print()
print()
print("___________________________________")


##################

# Examining the data & checking all its details

print(patients.shape)
print(patients["Patient_ID"].is_unique)       # False of course cuz each Patient_ID has multiple rows 

print(patients["Patient_ID"].size)        # 1552210 records
print(patients["Patient_ID"].count())     # 1552210
print(patients["Patient_ID"].nunique())   # 40336 unique patient_ids 

print(patients.groupby("Patient_ID"))      # Not work

print(patients.groupby("Patient_ID").size())      # records per patient

print(patients.groupby("Patient_ID").size().describe())      # Number of observations per pt

print(patients.groupby("Patient_ID").count())         # Goes row by row in each feature, how many rows exist for it?

print(patients.groupby("Patient_ID").nunique())       # Goes row by row in each feature, how many unique rows/values exist for it?

print(patients.groupby("Patient_ID")["SepsisLabel"].count())       # count SepsisLabel rows in the dataset

print(patients.groupby("Patient_ID")["SepsisLabel"].max().value_counts())       # Number of pts w + SepsisLabel      2932

print((patients.groupby("Patient_ID")["Lactate"].count() == 0).mean() * 100)     # Patient-level missingness 

 

print(patients["SepsisLabel"].value_counts())
print(patients["SepsisLabel"].value_counts(normalize=True))
print(patients["SepsisLabel"].value_counts(normalize=True) * 100)


print(patients.isna().sum())
print(patients.dtypes)

# Gathering the data

numerical_features = ["Hour", "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", 
                      "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", 
                      "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets", "Age", "HospAdmTime", "ICULOS"]

categorical_features = []       # No features suitable here
binary_features = ["Gender", "Unit1", "Unit2"]
high_cardinality_features = []     # No features suitable here
ordinal_features = []    # No features suitable here


# Chronological preparation
patients = patients.sort_values(["Patient_ID", "Hour"], ascending=True).reset_index(drop=True)

print(patients)

# Check duplicates 
print(patients.duplicated(subset=["Patient_ID", "Hour"]).sum())      # No duplicates


print(patients[numerical_features].isna().mean() * 100)      # missingness before ffilling


# Cleaning invalid values:

patients.loc[(patients["FiO2"] < 0.21) | (patients["FiO2"] > 1.00), "FiO2"] = np.nan     # Cleaning invalid values, realized this below during numerical_summary

# Filling empty rows/hours
patients[numerical_features] = patients.groupby("Patient_ID")[numerical_features].ffill()    # make sure to check missingness before forward filling



# Patient-level splitting 
patient_labels = patients.groupby("Patient_ID")["SepsisLabel"].max()

dev_ids, test_ids = train_test_split(patient_labels.index, test_size=0.15, random_state=42, stratify=patient_labels)

train_ids, val_ids = train_test_split(dev_ids, test_size=0.15/0.85, random_state=42, stratify=patient_labels.loc[dev_ids])


patients_train = patients[patients["Patient_ID"].isin(train_ids)]

patients_val = patients[patients["Patient_ID"].isin(val_ids)]

patients_test = patients[patients["Patient_ID"].isin(test_ids)]


X_train = patients_train[numerical_features + binary_features]
y_train = patients_train["SepsisLabel"]

X_val = patients_val[numerical_features + binary_features]
y_val = patients_val["SepsisLabel"]

X_test = patients_test[numerical_features + binary_features]
y_test = patients_test["SepsisLabel"]


print(y_train.mean())    # positive class percentage 
print(y_val.mean())
print(y_test.mean())



numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler())
])

binary_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("binary", binary_pipeline, binary_features)
])



numerical_summary = pd.DataFrame({
    "mean": X_train[numerical_features].mean(),
    "median": X_train[numerical_features].median(),
    "skewness": X_train[numerical_features].skew(),
    "missing_%": X_train[numerical_features].isna().mean() * 100
}).sort_values("skewness", ascending=False)
print(numerical_summary.round(3))         # So these results are evn after ffill() but before imputation is done 

# FiO2 shows 397.219 skewness!! let's investigate:

print(patients["FiO2"].describe())
patients["FiO2"].info()
pd.set_option("display.max_rows", None)
# print(patients["FiO2"].value_counts())

# Let's clean it and it must be ffill():      I removed all abnormal values for it

# patients.loc[(patients["FiO2"] < 0.21) | (patients["FiO2"] > 1.00), "FiO2"] = np.nan     # Cleaning invalid values


models = {
    "dummy": DummyClassifier(strategy="most_frequent", random_state=42),

    "logr": LogisticRegression(max_iter=1000, random_state=42),
    "logr_b": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),

    "dt": DecisionTreeClassifier(random_state=42),
    "dt_b": DecisionTreeClassifier(random_state=42, class_weight="balanced"),

    "rf": RandomForestClassifier(n_jobs=-1, random_state=42),
    "rf_b": RandomForestClassifier(n_jobs=-1, random_state=42, class_weight="balanced"),

    "hgb": HistGradientBoostingClassifier(random_state=42),
    "hgb_b": HistGradientBoostingClassifier(random_state=42, class_weight="balanced"),
}


param_grids = {
    "logr": {
        "model__C": [0.1, 0.5, 1.0]
    },

    "logr_b": {
        "model__C": [0.1, 0.5, 1.0]
    },
    "dt": {
        "model__max_depth": [5, 10, 15, 20],
        "model__min_samples_leaf": [10, 15, 20]
    },
    "dt_b": {
        "model__max_depth": [5, 10, 15, 20],
        "model__min_samples_leaf": [10, 15, 20]
    },
    "rf": {
        "model__n_estimators": [100, 150, 200],
        "model__max_depth": [5, 10, 15, 20],
        "model__min_samples_leaf": [10, 15, 20, 30]    
    },
    "rf_b": {
        "model__n_estimators": [100, 150, 200],
        "model__max_depth": [5, 10, 15, 20],
        "model__min_samples_leaf": [10, 15, 20, 30]    
    },
    "hgb": {
        "model__learning_rate": [0.03, 0.05, 0.1, 0.5],
        "model__max_iter": [100, 150, 200],
        "model__max_leaf_nodes": [10, 15, 20, 30]
    },
    "hgb_b": {
        "model__learning_rate": [0.03, 0.05, 0.1, 0.5],
        "model__max_iter": [100, 150, 200],
        "model__max_leaf_nodes": [10, 15, 20, 30]
    },
}



scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "ap": "average_precision",
    "roc_auc": "roc_auc"
}



cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
cv_splits = list(cv.split(X_train, y_train, groups=patients_train["Patient_ID"]))    # use it for all cv=

results = []
fitted_pipes = {}
calibrated_pipes = {}

for name, model in models.items():
    print(f"Training {name}...", flush=True)


    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    if name == "dummy":
        pipe.fit(X_train, y_train)
        best_score = None
        best_params = {}

    else:
        if name in ["logr", "logr_b", "dt", "dt_b"]:
            search = GridSearchCV(pipe, param_grid=param_grids[name], scoring=scoring, cv=cv_splits, n_jobs=-1, refit="ap", verbose=2)

        elif name in ["rf", "rf_b", "hgb", "hgb_b"]:
            search = RandomizedSearchCV(pipe, param_distributions=param_grids[name], scoring=scoring, cv=cv_splits, n_iter=8, n_jobs=-1, refit="ap", random_state=42, verbose=2)

        search.fit(X_train, y_train)

        best_score = search.best_score_
        best_params = search.best_params_
        pipe = search.best_estimator_

    pipe_proba = pipe.predict_proba(X_val)[:, 1]

    fitted_pipes[name] = pipe

    pipe_c = CalibratedClassifierCV(estimator=pipe, method="sigmoid", cv=cv_splits)

    pipe_c.fit(X_train, y_train)
    pipe_c_proba = pipe_c.predict_proba(X_val)[:, 1]

    calibrated_pipes[name] = pipe_c



    thresholds = [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]

    for threshold in thresholds:

        # Original
        pipe_pred = np.where(pipe_proba >= threshold, 1, 0)

        cm = confusion_matrix(y_val, pipe_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        accuracy = accuracy_score(y_val, pipe_pred)
        precision = precision_score(y_val, pipe_pred, zero_division=0)
        recall = recall_score(y_val, pipe_pred, zero_division=0)
        f1 = f1_score(y_val, pipe_pred, zero_division=0)
        specificity = tn / (tn + fp)

        roc_auc = roc_auc_score(y_val, pipe_proba)
        ap = average_precision_score(y_val, pipe_proba)

        y_true, y_pred = calibration_curve(y_val, pipe_proba, n_bins=5, strategy="quantile")
        brier = brier_score_loss(y_val, pipe_proba)


        # Calibrated
        pipe_c_predict = np.where(pipe_c_proba >= threshold, 1, 0)
    
        cm_c = confusion_matrix(y_val, pipe_c_predict, labels=[0, 1])
        tn_c, fp_c, fn_c, tp_c = cm_c.ravel()
    
        accuracy_c = accuracy_score(y_val, pipe_c_predict)

        precision_c = precision_score(y_val, pipe_c_predict, zero_division=0)
        recall_c = recall_score(y_val, pipe_c_predict, zero_division=0)
        f1_c = f1_score(y_val, pipe_c_predict, zero_division=0)

        specificity_c = tn_c / (tn_c + fp_c)

        roc_auc_c = roc_auc_score(y_val, pipe_c_proba)
        ap_c = average_precision_score(y_val, pipe_c_proba)

        y_true_c, y_pred_c = calibration_curve(y_val, pipe_c_proba, n_bins=5, strategy="quantile")
        brier_c = brier_score_loss(y_val, pipe_c_proba)


        results.append({
            "model": name,
            "thre": threshold,

            "acc": accuracy,
            "prc": precision,
            "rec": recall,
            "f1": f1,
            "spc": specificity,
            "roc": roc_auc,
            "ap": ap,
            "y_true": y_true.round(2),
            "y_pred": y_pred.round(2),
            "brier": brier,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,


            "acc_c": accuracy_c,
            "prc_c": precision_c,
            "rec_c": recall_c,
            "f1_c": f1_c,
            "spc_c": specificity_c,
            "roc_c": roc_auc_c,
            "ap_c": ap_c,
            "y_true_c": y_true_c.round(2),
            "y_pred_c": y_pred_c.round(2),
            "brier_c": brier_c,
            "TP_c": tp_c,
            "FP_c": fp_c,
            "TN_c": tn_c,
            "FN_c": fn_c,

            "best_score": best_score,
            "best_params": best_params
        })
    
results_df = pd.DataFrame(results)
    
joblib.dump(fitted_pipes, "fitted_pipes.joblib")
joblib.dump(calibrated_pipes, "calibrated_pipes.joblib")
    
results_df.to_csv("model_results.csv", index=False)
    
pd.set_option("display.max_columns", None)        
pd.set_option("display.max_colwidth", None)     # Prevents truncating cell contents
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 1000)    # Sets the display width
pd.set_option("display.expand_frame_repr", False)       # Prevents splitting wide DataFrames into multiple blocks

    
    
print(results_df.round(3))


#############

# logr coef

logr_pipe = fitted_pipes["logr"]
logr_b_pipe = fitted_pipes["logr_b"]

features = logr_pipe.named_steps["preprocessor"].get_feature_names_out()

logr_coef = logr_pipe.named_steps["model"].coef_[0]
logr_b_coef = logr_b_pipe.named_steps["model"].coef_[0]

logr_coeff = pd.DataFrame({
    "features": features,
    "logr_coef": logr_coef,
    "logr_b_coef": logr_b_coef
})

print(logr_coeff.sort_values("logr_coef", ascending=False).round(3))
print(logr_coeff.sort_values("logr_b_coef", ascending=False).round(3))

print("coorelation score between logr and log_b:", logr_coeff["logr_coef"].corr(logr_coeff["logr_b_coef"]))

print(logr_coeff[(logr_coeff["logr_coef"] > 0) & (logr_coeff["logr_b_coef"] < 0)].sort_values("logr_coef", ascending=False))   # putting + & - side by side
print(logr_coeff[(logr_coeff["logr_coef"] < 0) & (logr_coeff["logr_b_coef"] > 0)].sort_values("logr_coef", ascending=False))


logr_coeff.to_csv("logr_coeff.csv", index=False)



#############

# tree importances

dt_pipe = fitted_pipes["dt"]
dt_b_pipe = fitted_pipes["dt_b"]
rf_pipe = fitted_pipes["rf"]
rf_b_pipe = fitted_pipes["rf_b"]

features = dt_pipe.named_steps["preprocessor"].get_feature_names_out()

dt_importances = dt_pipe.named_steps["model"].feature_importances_
dt_b_importances = dt_b_pipe.named_steps["model"].feature_importances_
rf_importances = rf_pipe.named_steps["model"].feature_importances_
rf_b_importances = rf_b_pipe.named_steps["model"].feature_importances_

tree_importances = pd.DataFrame({
    "features": features,
    "dt_importances": dt_importances,
    "dt_b_importances": dt_b_importances,
    "rf_importances": rf_importances,
    "rf_b_importances": rf_b_importances
})

print(tree_importances.sort_values("dt_importances", ascending=False).round(3))
print(tree_importances.sort_values("rf_importances", ascending=False).round(3))

print("corr between dt & dt_b", tree_importances["dt_importances"].corr(tree_importances["dt_b_importances"]))
print("corr between rf & rf_b", tree_importances["rf_importances"].corr(tree_importances["rf_b_importances"]))

print("corr between dt & rf", tree_importances["dt_importances"].corr(tree_importances["rf_importances"]))
print("corr between dt_b & rf_b", tree_importances["dt_b_importances"].corr(tree_importances["rf_b_importances"]))

tree_importances.to_csv("tree_importances.csv", index=False)


#######

# permutation impportance

logr_pipe = fitted_pipes["logr"]
logr_b_pipe = fitted_pipes["logr_b"]

dt_pipe = fitted_pipes["dt"]
dt_b_pipe = fitted_pipes["dt_b"]

rf_pipe = fitted_pipes["rf"]
rf_b_pipe = fitted_pipes["rf_b"]

hgb_pipe = fitted_pipes["hgb"]
hgb_b_pipe = fitted_pipes["hgb_b"]


features = X_val.columns

logr_imp = permutation_importance(logr_pipe, X_val, y_val, scoring=["roc_auc", "average_precision"], n_repeats=5, n_jobs=1, random_state=42)
logr_b_imp = permutation_importance(logr_b_pipe, X_val, y_val, scoring=["roc_auc", "average_precision"], n_repeats=5, n_jobs=1, random_state=42)

dt_imp = permutation_importance(dt_pipe, X_val, y_val, scoring=["roc_auc", "average_precision"], n_repeats=5, n_jobs=1, random_state=42)
dt_b_imp = permutation_importance(dt_b_pipe, X_val, y_val, scoring=["roc_auc", "average_precision"], n_repeats=5, n_jobs=1, random_state=42)

rf_imp = permutation_importance(rf_pipe, X_val, y_val, scoring=["roc_auc", "average_precision"], n_repeats=5, n_jobs=1, random_state=42)
rf_b_imp = permutation_importance(rf_b_pipe, X_val, y_val, scoring=["roc_auc", "average_precision"], n_repeats=5, n_jobs=1, random_state=42)

hgb_imp = permutation_importance(hgb_pipe, X_val, y_val, scoring=["roc_auc", "average_precision"], n_repeats=5, n_jobs=1, random_state=42)
hgb_b_imp = permutation_importance(hgb_b_pipe, X_val, y_val, scoring=["roc_auc", "average_precision"], n_repeats=5, n_jobs=1, random_state=42)

perm_imp = pd.DataFrame({

    "features": features,

    # ROC-AUC
    "logr_imp_m_roc": logr_imp["roc_auc"].importances_mean,
    "logr_imp_s_roc": logr_imp["roc_auc"].importances_std,

    "logr_b_imp_m_roc": logr_b_imp["roc_auc"].importances_mean,
    "logr_b_imp_s_roc": logr_b_imp["roc_auc"].importances_std,

    "dt_imp_m_roc": dt_imp["roc_auc"].importances_mean,
    "dt_imp_s_roc": dt_imp["roc_auc"].importances_std,

    "dt_b_imp_m_roc": dt_b_imp["roc_auc"].importances_mean,
    "dt_b_imp_s_roc": dt_b_imp["roc_auc"].importances_std,

    "rf_imp_m_roc": rf_imp["roc_auc"].importances_mean,
    "rf_imp_s_roc": rf_imp["roc_auc"].importances_std,

    "rf_b_imp_m_roc": rf_b_imp["roc_auc"].importances_mean,
    "rf_b_imp_s_roc": rf_b_imp["roc_auc"].importances_std,

    "hgb_imp_m_roc": hgb_imp["roc_auc"].importances_mean,
    "hgb_imp_s_roc": hgb_imp["roc_auc"].importances_std,

    "hgb_b_imp_m_roc": hgb_b_imp["roc_auc"].importances_mean,
    "hgb_b_imp_s_roc": hgb_b_imp["roc_auc"].importances_std,



    # Avg Prc
    "logr_imp_m_ap": logr_imp["average_precision"].importances_mean,
    "logr_imp_s_ap": logr_imp["average_precision"].importances_std,

    "logr_b_imp_m_ap": logr_b_imp["average_precision"].importances_mean,
    "logr_b_imp_s_ap": logr_b_imp["average_precision"].importances_std,

    "dt_imp_m_ap": dt_imp["average_precision"].importances_mean,
    "dt_imp_s_ap": dt_imp["average_precision"].importances_std,

    "dt_b_imp_m_ap": dt_b_imp["average_precision"].importances_mean,
    "dt_b_imp_s_ap": dt_b_imp["average_precision"].importances_std,

    "rf_imp_m_ap": rf_imp["average_precision"].importances_mean,
    "rf_imp_s_ap": rf_imp["average_precision"].importances_std,

    "rf_b_imp_m_ap": rf_b_imp["average_precision"].importances_mean,
    "rf_b_imp_s_ap": rf_b_imp["average_precision"].importances_std,

    "hgb_imp_m_ap": hgb_imp["average_precision"].importances_mean,
    "hgb_imp_s_ap": hgb_imp["average_precision"].importances_std,

    "hgb_b_imp_m_ap": hgb_b_imp["average_precision"].importances_mean,
    "hgb_b_imp_s_ap": hgb_b_imp["average_precision"].importances_std,

})

print(perm_imp.sort_values("logr_imp_m_roc", ascending=False).round(3))
print(perm_imp.sort_values("dt_imp_m_roc", ascending=False).round(3))

print(perm_imp.sort_values("logr_imp_m_ap", ascending=False).round(3))
print(perm_imp.sort_values("dt_imp_m_ap", ascending=False).round(3))

print()

print("corr logr & logr_b ROC-AUC", perm_imp["logr_imp_m_roc"].corr(perm_imp["logr_b_imp_m_roc"]))
print("corr dt & dt_b ROC-AUC", perm_imp["dt_imp_m_roc"].corr(perm_imp["dt_b_imp_m_roc"]))
print("corr rf & rf_b ROC-AUC", perm_imp["rf_imp_m_roc"].corr(perm_imp["rf_b_imp_m_roc"]))
print("corr hgb & hgb_b ROC-AUC", perm_imp["hgb_imp_m_roc"].corr(perm_imp["hgb_b_imp_m_roc"]))

print("corr logr & dt ROC-AUC", perm_imp["logr_imp_m_roc"].corr(perm_imp["dt_imp_m_roc"]))

print("corr dt & rf ROC-AUC", perm_imp["dt_imp_m_roc"].corr(perm_imp["rf_imp_m_roc"]))

print("corr rf & hgb ROC-AUC", perm_imp["rf_imp_m_roc"].corr(perm_imp["hgb_imp_m_roc"]))

print()

print("corr logr & logr_b AP", perm_imp["logr_imp_m_ap"].corr(perm_imp["logr_b_imp_m_ap"]))
print("corr dt & dt_b AP", perm_imp["dt_imp_m_ap"].corr(perm_imp["dt_b_imp_m_ap"]))
print("corr rf & rf_b AP", perm_imp["rf_imp_m_ap"].corr(perm_imp["rf_b_imp_m_ap"]))
print("corr hgb & hgb_b AP", perm_imp["hgb_imp_m_ap"].corr(perm_imp["hgb_b_imp_m_ap"]))

print("corr logr & dt AP", perm_imp["logr_imp_m_ap"].corr(perm_imp["dt_imp_m_ap"]))

print("corr dt & rf AP", perm_imp["dt_imp_m_ap"].corr(perm_imp["rf_imp_m_ap"]))

print("corr rf & hgb AP", perm_imp["rf_imp_m_ap"].corr(perm_imp["hgb_imp_m_ap"]))


print()

print("corr logr ROC-AUC vs AP", perm_imp["logr_imp_m_roc"].corr(perm_imp["logr_imp_m_ap"]))
print("corr dt ROC-AUC vs AP", perm_imp["dt_imp_m_roc"].corr(perm_imp["dt_imp_m_ap"]))
print("corr rf ROC-AUC vs AP", perm_imp["rf_imp_m_roc"].corr(perm_imp["rf_imp_m_ap"]))
print("corr hgb ROC-AUC vs AP", perm_imp["hgb_imp_m_roc"].corr(perm_imp["hgb_imp_m_ap"]))




perm_imp.to_csv("permutation_importance.csv", index=False)
