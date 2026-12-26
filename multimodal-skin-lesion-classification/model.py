import numpy as np
import pandas as pd 

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score, average_precision_score, roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold, StratifiedGroupKFold
from sklearn.inspection import permutation_importance

import sklearn

# For experiment 2:
# from PIL import Image
# import matplotlib.pyplot as plt

# from pathlib import Path
# from image_features import get_image_features




# For experiment 2
# image_folder = Path("multimodal")

# output = Path("experiment_2_results")
# output.mkdir(exist_ok=True)

patients = pd.read_csv("multimodal/metadata.csv")

print(patients)
print(patients.shape)
print(patients.columns)
print(patients.isna().mean() * 100)
print(patients.nunique())
print(patients["biopsed"].value_counts())           # identifiers: patient_id, lesion_id, img_id
print(patients["biopsed"].dtype)                    # Excluded: "biopsed" feature because it could cause temporal data leakage




# Identifiers
# print(patients["patient_id"].is_unique)         # False          Like how sepsis project longitudinal w multiple rows belonging to same pt so we create group after X and y and StratifiedKFold
# print(patients["lesion_id"].is_unique)         # False
# print(patients["img_id"].is_unique)         # True 
# print(patients["patient_id"].nunique())       # 1373 unique pts







numerical_features = ["age", "diameter_1", "diameter_2"]
categorical_features = ["background_father", "background_mother", "gender", "region"]
binary_features = ["smoke", "drink", "pesticide", "skin_cancer_history", "cancer_history", "has_piped_water", "has_sewage_system"] # rmvd "biopsed" d2 leakage
tertiary_features = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]
ordinal_features = ["fitspatrick"]
# 21 features

patients[binary_features] = patients[binary_features].replace({
    True: 1,
    False: 0
})

patients[binary_features] = patients[binary_features].astype(float)      # better 


patients[tertiary_features] = patients[tertiary_features].replace({
    "True": "1",
    "False": "0",
    "UNK": np.nan
}).astype(float)


# print(patients["smoke"].value_counts())    # making sure binary features became binary
# print(patients["itch"].value_counts())    # making sure tertiary features became binary




# Image feature extraction for experiment 2:

# image_features = get_image_features(
#     patients["img_id"], image_folder, output
# )

# image_numerical_features = (
#     image_features.drop(columns="img_id").columns.tolist()
# )

# patients = patients.merge(
#     image_features,
#     on="img_id",
#     how="left",
#     validate="one_to_one"
# )

# numerical_features = numerical_features + image_numerical_features



X = patients[numerical_features + categorical_features + binary_features + tertiary_features + ordinal_features]
y = patients["diagnostic"]
# Predictions will look like: array(["BCC", "ACK", "NEV", "SEK", "SCC", "MEL"])

groups = patients["patient_id"]      # Because multiple rows belong to the same patient 

# print(y)
# print(y.shape)
# print(y.unique())



# Patient-level stratified splitting method: whenever you see a patient has multiple rows, implement it instead of train_test_split()

splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)    # 20 folds: Initial 70/15/15 dataset partitioning.   5 folds: CV during hyperparameter tuning.

folds = [idx for _, idx in splitter.split(X, y, groups)]

train_idx = np.concatenate(folds[:14])
val_idx = np.concatenate(folds[14:17])
test_idx = np.concatenate(folds[17:])


X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

groups_train = groups.iloc[train_idx]






numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
])

binary_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True))     # indicator distinguishes unknown from negative
])

tertiary_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True))
])

ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
])




preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features),
    ("binary", binary_pipeline, binary_features),
    ("tertiary", tertiary_pipeline, tertiary_features),
    ("ordinal", ordinal_pipeline, ordinal_features)
])




models = {
    "dummy": DummyClassifier(strategy="prior", random_state=42),              # prior for multiclass 

    "logr": LogisticRegression(random_state=42, max_iter=1000),     
    "logr_b": LogisticRegression(random_state=42, max_iter=1000, class_weight="balanced"),     

    "dt": DecisionTreeClassifier(random_state=42),
    "dt_b": DecisionTreeClassifier(random_state=42, class_weight="balanced"),

    "rf": RandomForestClassifier(n_jobs=-1, random_state=42),
    "rf_b": RandomForestClassifier(n_jobs=-1, random_state=42, class_weight="balanced"),

    "hgb": HistGradientBoostingClassifier(random_state=42),
    "hgb_b": HistGradientBoostingClassifier(random_state=42, class_weight="balanced"),
}



param_grids = {
    "logr": {
        "model__C": [0.1, 0.3, 0.5, 1.0],
    },

    "logr_b": {
        "model__C": [0.1, 0.3, 0.5, 1.0],
    },

    "dt": {
        "model__max_depth": [10, 15, 20],
        "model__min_samples_leaf": [10, 15, 20, 30]
    },

    "dt_b": {
        "model__max_depth": [10, 15, 20],
        "model__min_samples_leaf": [10, 15, 20, 30]
    },

    "rf": {
        "model__max_depth": [10, 15, 20],
        "model__min_samples_leaf": [10, 15, 20, 30],
        "model__n_estimators": [100, 150, 200]
    },
    "rf_b": {
        "model__max_depth": [10, 15, 20],
        "model__min_samples_leaf": [10, 15, 20, 30],
        "model__n_estimators": [100, 150, 200]
    },

    "hgb": {
        "model__max_iter": [100, 150, 200],
        "model__max_leaf_nodes": [10, 15, 20, 30],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.5]
    },

    "hgb_b": {
        "model__max_iter": [100, 150, 200],
        "model__max_leaf_nodes": [10, 15, 20, 30],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.5]
    },
}



scoring = {
    "accuracy": "accuracy",
    "precision": "precision_macro",     # the keyword macro is important here in the values. Macro tells the scorer to combine performance across the six diagnostic classes.
    "recall": "recall_macro",
    "f1": "f1_macro",
    "roc_auc": "roc_auc_ovr",          # ovr here and macro is default actually
    "ap": "average_precision"
}



cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)     # StratifiedGroupKFold attempts to preserve class proportions while ensuring that patients do not overlap between folds.

results = []
fitted_pipes = {}
# calibrated_pipes = {}           # I won't use calibration in this project
confusion_matrices = {}
classification_reports = {}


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
            search = GridSearchCV(pipe, param_grid=param_grids[name], scoring=scoring, refit="f1", verbose=2, n_jobs=-1, cv=cv)   # f1 for multiclass. Macro F1 gives every class equal weighting while balancing precision and recall.

        elif name in ["rf", "rf_b", "hgb", "hgb_b"]:
            search = RandomizedSearchCV(pipe, param_distributions=param_grids[name], n_iter=10, scoring=scoring, cv=cv, n_jobs=-1, verbose=2, refit="f1", random_state=42)

        search.fit(X_train, y_train, groups=groups_train)     # cuz added StratifiedGroupKFold

        best_score = search.best_score_
        best_params = search.best_params_
        pipe = search.best_estimator_


# X_train	Training predictors
# y_train	Actual training diagnoses
# groups_train	Patient IDs of training observations


    pipe_proba = pipe.predict_proba(X_val)
    pipe_pred = pipe.predict(X_val)              # no np.where(proba, 1, 0)     cuz no binary classification
    classes = pipe.classes_




    if name in ["logr", "logr_b", "dt", "dt_b", "rf", "rf_b", "hgb", "hgb_b"]:
        fitted_pipes[name] = pipe



    # pipe_c = CalibratedClassifierCV(pipe, method="temperature", cv=3)          # Temperature scaling works with the multiclass probability distribution more directly. Naturally suited to multiclass probability calibration. Temperature scaling can reduce excessive confidence or increase insufficient confidence.

    # pipe_c.fit(X_train, y_train)

    # pipe_c_pred = pipe_c.predict(X_val)
    # pipe_c_proba = pipe_c.predict_proba(X_val)
    
    # calibrated_pipes[name] = pipe_c

    





    cm = confusion_matrix(y_val, pipe_pred, labels=classes)         # our multiclass is 6 for "diagnostic" for our multiclass target which nunique = 6.   Binary has 2 X 2. This multiclass is 6 X 6
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)    # to export to csv

    report = classification_report(y_val, pipe_pred, zero_division=0, output_dict=True)
    report_df = pd.DataFrame(report).T     # The .T gives you diagnoses as rows and metrics as columns.

    confusion_matrices[name] = cm_df
    classification_reports[name] = report_df


    accuracy = accuracy_score(y_val, pipe_pred)

    precision = precision_score(y_val, pipe_pred, average="macro", zero_division=0)            # macro is already default and you can delete it
    recall = recall_score(y_val, pipe_pred, average="macro", zero_division=0)
    f1 = f1_score(y_val, pipe_pred, average="macro", zero_division=0)

    roc_auc = roc_auc_score(y_val, pipe_proba, multi_class="ovr", average="macro")           # ovr = one vs rest e.g. BCC vs all other skin C
    ap = average_precision_score(y_val, pipe_proba, average="macro")        # AP is particularly valuable for rare classes such as melanoma.

    # y_true, y_pred = calibration_curve(y_val, pipe_proba, n_bins=5, strategy="quantile")       # No calibration 
    brier = brier_score_loss(y_val, pipe_proba, scale_by_half=True)    # Binary: 0-1    Multiclass: 0-2       # that's why we scale by half



    results.append({
        "model": name,

        "acc": accuracy,
        "prc": precision,
        "rec": recall,
        "f1": f1,
        "roc": roc_auc,
        "ap": ap,
        "brier": brier,

        "best_score": best_score,
        "best_params": best_params
    })


results_df = pd.DataFrame(results)



pd.set_option("display.max_columns", None)        
pd.set_option("display.max_colwidth", None)     # Prevents truncating cell contents
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 1000)    # Sets the display width
pd.set_option("display.expand_frame_repr", False)       # Prevents splitting wide DataFrames into multiple blocks

print(results_df.round(3))

results_df.to_csv("model_results.csv", index=False)



print(confusion_matrices["hgb_b"])
print(classification_reports["hgb_b"].round(3))


confusion_matrices["hgb_b"].to_csv("confusion_matrix.csv")                   # export the selected model's results only like here selected hgb_b

classification_reports["hgb_b"].to_csv("classification_report.csv")







#######################

# logr feature coefficients

logr_pipe = fitted_pipes["logr"]
logr_b_pipe = fitted_pipes["logr_b"]

features = logr_pipe.named_steps["preprocessor"].get_feature_names_out()

logr_coeff = logr_pipe.named_steps["model"].coef_
logr_b_coeff = logr_b_pipe.named_steps["model"].coef_




logr_df = pd.DataFrame(logr_coeff.T, index=features, columns=logr_pipe.classes_)

logr_b_df = pd.DataFrame(logr_b_coeff.T, index=features, columns=logr_b_pipe.classes_)


print(logr_df.sort_values("MEL", ascending=False).round(3))
print(logr_b_df.sort_values("MEL", ascending=False).round(3))
print("coorelation score between logr and log_b:", logr_df.corrwith(logr_b_df))

print(logr_df[(logr_df > 0) & (logr_b_df < 0)]) # putting + & - side by side
print(logr_df[(logr_df < 0) & (logr_b_df > 0)])



feature_coef = pd.concat([logr_df.add_prefix("logr_"), logr_b_df.add_prefix("logr_b_")], axis=1)

feature_coef.to_csv("logr_coeff.csv", index_label="features")




###########

# trees feature importance

dt_pipe = fitted_pipes["dt"]
dt_b_pipe = fitted_pipes["dt_b"]
rf_pipe = fitted_pipes["rf"]
rf_b_pipe = fitted_pipes["rf_b"]

features = dt_pipe.named_steps["preprocessor"].get_feature_names_out()

dt_imp = dt_pipe.named_steps["model"].feature_importances_
dt_b_imp = dt_b_pipe.named_steps["model"].feature_importances_

rf_imp = rf_pipe.named_steps["model"].feature_importances_
rf_b_imp = rf_b_pipe.named_steps["model"].feature_importances_

tree_imp_df = pd.DataFrame({
    "features": features,

    "dt_imp": dt_imp,
    "dt_b_imp": dt_b_imp,
    "rf_imp": rf_imp,
    "rf_b_imp": rf_b_imp
})

print(tree_imp_df.sort_values("dt_imp", ascending=False).round(3))
print(tree_imp_df.sort_values("rf_imp", ascending=False).round(3))

print("coorelation score between dt and dt_b:", tree_imp_df["dt_imp"].corr(tree_imp_df["dt_b_imp"]))
print("coorelation score between rf and rf_b:", tree_imp_df["rf_imp"].corr(tree_imp_df["rf_b_imp"]))

print("coorelation score between dt and rf:", tree_imp_df["dt_imp"].corr(tree_imp_df["rf_imp"]))
print("coorelation score between dt_b and rf_b:", tree_imp_df["dt_b_imp"].corr(tree_imp_df["rf_b_imp"]))


tree_imp_df.to_csv("tree_importances.csv", index=False)


###########

# permutation importance

logr_pipe = fitted_pipes["logr"]
logr_b_pipe = fitted_pipes["logr_b"]
dt_pipe = fitted_pipes["dt"]
dt_b_pipe = fitted_pipes["dt_b"]
rf_pipe = fitted_pipes["rf"]
rf_b_pipe = fitted_pipes["rf_b"]
hgb_pipe = fitted_pipes["hgb"]
hgb_b_pipe = fitted_pipes["hgb_b"]

features = X_val.columns

logr_imp = permutation_importance(logr_pipe, X_val, y_val, scoring="f1_macro", n_repeats=5, n_jobs=-1, random_state=42)    # used f1 in HT and here too
logr_b_imp = permutation_importance(logr_b_pipe, X_val, y_val, scoring="f1_macro", n_repeats=5, n_jobs=-1, random_state=42)

dt_imp = permutation_importance(dt_pipe, X_val, y_val, scoring="f1_macro", n_repeats=5, n_jobs=-1, random_state=42)
dt_b_imp = permutation_importance(dt_b_pipe, X_val, y_val, scoring="f1_macro", n_repeats=5, n_jobs=-1, random_state=42)

rf_imp = permutation_importance(rf_pipe, X_val, y_val, scoring="f1_macro", n_repeats=5, n_jobs=-1, random_state=42)
rf_b_imp = permutation_importance(rf_b_pipe, X_val, y_val, scoring="f1_macro", n_repeats=5, n_jobs=-1, random_state=42)

hgb_imp = permutation_importance(hgb_pipe, X_val, y_val, scoring="f1_macro", n_repeats=5, n_jobs=-1, random_state=42)
hgb_b_imp = permutation_importance(hgb_b_pipe, X_val, y_val, scoring="f1_macro", n_repeats=5, n_jobs=-1, random_state=42)



perm_imp_df = pd.DataFrame({
    "features": features,

    "logr_imp_m": logr_imp.importances_mean,
    "logr_imp_std": logr_imp.importances_std,

    "logr_b_imp_m": logr_b_imp.importances_mean,
    "logr_b_imp_std": logr_b_imp.importances_std,

    "dt_imp_m": dt_imp.importances_mean,
    "dt_imp_std": dt_imp.importances_std,

    "dt_b_imp_m": dt_b_imp.importances_mean,
    "dt_b_imp_std": dt_b_imp.importances_std,

    "rf_imp_m": rf_imp.importances_mean,
    "rf_imp_std": rf_imp.importances_std,

    "rf_b_imp_m": rf_b_imp.importances_mean,
    "rf_b_imp_std": rf_b_imp.importances_std,

    "hgb_imp_m": hgb_imp.importances_mean,
    "hgb_imp_std": hgb_imp.importances_std,

    "hgb_b_imp_m": hgb_b_imp.importances_mean,
    "hgb_b_imp_std": hgb_b_imp.importances_std 

}).sort_values("logr_imp_m", ascending=False)

print(perm_imp_df.round(3))

print("coorelation score between logr and logr_b:", perm_imp_df["logr_imp_m"].corr(perm_imp_df["logr_b_imp_m"]))
print("coorelation score between dt and dt_b:", perm_imp_df["dt_imp_m"].corr(perm_imp_df["dt_b_imp_m"]))
print("coorelation score between rf and rf_b:", perm_imp_df["rf_imp_m"].corr(perm_imp_df["rf_b_imp_m"]))
print("coorelation score between hgb and hgb_b:", perm_imp_df["hgb_imp_m"].corr(perm_imp_df["hgb_b_imp_m"]))

print("coorelation score between logr and dt:", perm_imp_df["logr_imp_m"].corr(perm_imp_df["dt_imp_m"]))
print("coorelation score between dt and rf:", perm_imp_df["dt_imp_m"].corr(perm_imp_df["rf_imp_m"]))
print("coorelation score between rf and hgb:", perm_imp_df["rf_imp_m"].corr(perm_imp_df["hgb_imp_m"]))


perm_imp_df.to_csv("permu_imp.csv", index=False)




#####   Testing our selected model: hgb_b



hgb_pipe = fitted_pipes["hgb_b"]

pipe_proba = hgb_pipe.predict_proba(X_test)
pipe_pred = hgb_pipe.predict(X_test)             
classes = hgb_pipe.classes_



cm = confusion_matrix(y_test, pipe_pred, labels=classes)         # our multiclass is 6 for "diagnostic" for our multiclass target which nunique = 6.   Binary has 2 X 2. This multiclass is 6 X 6
cm_df = pd.DataFrame(cm, index=classes, columns=classes)    # to export to csv

report = classification_report(y_test, pipe_pred, zero_division=0, output_dict=True)
report_df = pd.DataFrame(report).T     # The .T gives you diagnoses as rows and metrics as columns.


accuracy = accuracy_score(y_test, pipe_pred)

precision = precision_score(y_test, pipe_pred, average="macro", zero_division=0)            # macro is already default and you can delete it
recall = recall_score(y_test, pipe_pred, average="macro", zero_division=0)
f1 = f1_score(y_test, pipe_pred, average="macro", zero_division=0)

roc_auc = roc_auc_score(y_test, pipe_proba, multi_class="ovr", average="macro")           # ovr = one vs rest e.g. BCC vs all other skin C
ap = average_precision_score(y_test, pipe_proba, average="macro")        # AP is particularly valuable for rare classes such as melanoma.

# y_true, y_pred = calibration_curve(y_test, pipe_proba, n_bins=5, strategy="quantile")       # No calibration 
brier = brier_score_loss(y_test, pipe_proba, scale_by_half=True)    # Binary: 0-1    Multiclass: 0-2       # that's why we scale by half


results = []

results.append({
        "model": "hgb_b",

        "acc": accuracy,
        "prc": precision,
        "rec": recall,
        "f1": f1,
        "roc": roc_auc,
        "ap": ap,
        "brier": brier,

    })


pd.set_option("display.max_columns", None)        
pd.set_option("display.max_colwidth", None)     # Prevents truncating cell contents
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 1000)    # Sets the display width
pd.set_option("display.expand_frame_repr", False)       # Prevents splitting wide DataFrames into multiple blocks





results_df = pd.DataFrame(results)

print(results_df.round(3))

results_df.to_csv("test_results.csv", index=False)

cm_df.to_csv("test_confusion_matrix.csv")
report_df.to_csv("test_classification_report.csv")
