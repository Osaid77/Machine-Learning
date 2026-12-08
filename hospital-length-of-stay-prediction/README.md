# Project overview

A machine learning model to Predict hospital Length of Stay (LOS) using clinical information collected about the patient. It includes two experiments, first is retrospective experiment that includes all the clinical information about the patient by the time of their discharge, I use all features in the dataset in this experiment. Second is an admission experiment to predict LOS by the time of admission only using information available by the time of admission only, no other features were used to prevent temporal leakage. I use multiple regressors to predict our target including the dummy regressor.
Data is split into 70% training, 15% validation, and 15% for testing and data is already unique i.e. each record represents a different patient.



| | Experiment 1 | Experiment 2 |
| :--- | :---: | ---: |
| Name | Retrospective LOS | Admission-time LOS |
| Features | All features in the dataset incl discharge info | Only features available at admission | 
| Objective | Investigate factors associated with LOS | Predict LOS at admission | 
| Application | Retrospective analysis | Prospective clinical decision support | 
| Relevance | Operational analytics | Predictions | 

### To ensure fair comparison, I preserved the same partitions split, metrics, models, parameter grids, and cross validation. 


# Clinical problem & objective

Hospital LOS should be predicted because it assists in hospital planning, logistics, dynamics, resource allocation, and management. I built a model to predict LOS using a variety of features including categorical, numerical, binary, ordinal, and high-cardinality features.





# Dataset description

- Dataset: Hospital Inpatient Discharges (SPARCS De-Identified): 2024. Data Provided By: New York State Department of Health
- Instances: 2,196,737
- No duplicates exist
- Total Features in the dataset: 33 including the target and the identifiers
- Examined each of the 33 features based on which ones are appropriate from clinical sense perspective, value counts, nunique, missingness percentage, skewness, equality, correlation, and mode i.e. most frequent category for each feature. Only kept the most relevant features for predictions.

- Features used in this project are 31 in total including categorical, numerical, binary, high-cardinality, and ordinal features. They span demographic, statistics, scores, severity of illness, and diagnoses.

| Feature group | Count | Examples |
| :--- | :---: | ---: |
| Categorical | 12 | gender, race, type of admission, patient disposition |
| Numerical | 3 | total charges, total costs | 
| Binary | 1 | Emergency Department Indicator | 
| Ordinal | 3 | Age group, APR Severity of Illness Description, APR Risk of Mortality | 
| High-cardinality | 7 | Hospital County, CCSR Diagnosis Description, CCSR Procedure Description | 
| Total | 26 |  | 


- The complete list of selected features can be found in model.py.
- Target: length of stay
- Our target feature is "length of stay" and it is a str dtype in the original dataset. Its values that are above 120 days were aggregated on "120+" str value, that's top-coding. I had to replace this str into "120" and convert str dtype into int using Pandas data engineering techniques. 

- There was redundancy within the features in the dataset e.g. features like "CCSR Diagnosis Code" and "CCSR Diagnosis Description" carry the same meaning but in a different categorical representation, one feature represent the category as a code and the other feature describes the meaning of the code. Here is the full table of such features:

| Feature | Equivalent | Unique values |
| :--- | :---: | ---: |
| CCSR Diagnosis Code | CCSR Diagnosis Description | 478 |
| CCSR Procedure Code | CCSR Procedure Description | 320 | 
| APR DRG Code | APR DRG Description | 336 | 
| APR MDC Code | APR MDC Description | 26 | 
| APR Severity of Illness Code | APR Severity of Illness Description | 5 | 
| Total | | 1165 | 

- I decided to keep only the Equivalent section as it is more descriptive and we really need to minimize redundancy in such a huge dataset of +2 million records. I confirmed a one to one correspondence between each code and its description. Reduced memory consumption and computation optimisation is crucially needed for such a project especially in a 16GB RAM device like mine. So, redundant features are better removed.  

- I used TargetEncoder for such a case of 1165 unique categories for high-cardinality features to avoid 1165 one-hot-encoded columns and I give more details below in Computational optimisation section.

- Citation:
New York State Department of Health. (2025). Hospital inpatient discharges (SPARCS De-Identified): 2024 [Dataset]. Health Data NY. https://health.data.ny.gov/Health/Hospital-Inpatient-Discharges-SPARCS-De-Identified/sf4k-39ay




# Computational optimisation

### Dataset details 

| Partition | Percentage | Observations |
| :--- | :---: | ---: |
| Training | 70% | 1,537,715 |
| Validation | 15% | 329,510 | 
| Testing | 15% | 329,510 | 
| Total | 100% | 2,196,737 | 



### To manage computation in such a huge dataset of 2,196,737 hospital encounters in a 16GB RAM MacBook device, several optimisations were implemented for efficiency:

| Optimisation | Rationale |
| :--- | ---: |
| Redundant features removed | Removed equivalent features that are only codes and and do not carry meaning and kept their descriptive features only as discussed earlier |
| Target encoding for high-cardinality features | We have 7 high-cardinality features with +1000 categories in all of them when combined. TargetEncoder preprocessing is used in such a case to minimize computational cost instead of one-hot-encoding thousands of columns |
| random forest and gradient boosting: max_features=0.5 | Using only half of the total features available randomly. So, total features: 26, here only 13 random features will be used at each split. This also enhances generalization by reducing correlation between trees |
| gradient boosting early_stopping=True | reduces unnecessary training iterations. It terminates boosting when validation performance no longer improves, reducing unnecessary computational costs and helping mitigate overfitting. |
| random forest: max_samples=0.25 | Each tree in the random forest takes random observations from training partition that equal 25% of the training partitions i.e. Training set = 1,537,715 instances. Take 0.25 x 1,537,715 = 384,428 instances will be taken randomly from the full partition and used for training each random forest. Default is taking the whole training partition which is computationally expensive for our case instead of the random 384,428 which is more reasonable | 
| random forest: bootstrap=True | Ensured the default bootstrapping technique of randomly sampling observations for each tree in the random forest | 
| cross validation folds = 3 | reduced to 3 folds for cross validation fits using KFold | 
| permutation importance: max_samples=0.4 | The reduction is in validation partition which is 15% of the dataset. Applying max_samples=0.4 will only use 0.4 of the validation partition for permuted evaluation. So, 0.4 x 329,510 = 131,804 observations used in permuted evaluations | 
| n_jobs= 1 across hyperparameter tuning, random forest training, and permutation importance | limiting the use to one CPU and implementing single process execution to avoid excessive memory consumption  | 
| Controlled hyperparameter randomized search | Lowered the number of iterations for the ensemble models rf and hgb in RandomizedSearchCV | 

### However, a potential disadvantage of these optimizations that could happen is reduction of predictive performance and quality especially for rare patient groups. 




# Data engineering, preparation & leakage prevention

- No duplicates exist in the data
- The binary feature "Emergency Department Indicator" values are normally Y/N. I switched them into 1/0 using Pandas data engineering techniques.
- Feature "Birth Weight" included a value called "UNKN". I replaced it with NaN and filled it with the median during preprocessing as with other numerical features.
- fitting transformation on training data only
- Separated the preprocessing of each of the feature categories: numerical, categorical, binary, high-cardinality, and ordinal features. Each in its own preprocessing pipeline as shown:

| Feature group | Preprocessing |
| :--- | ---: |
| Categorical | One-hot encoding |
| Numerical | Median imputation, missing indicators & scaling | 
| Binary | Most-frequent imputation & missing indicators | 
| Ordinal | Most-frequent imputation & ordinal-encoding with original ordering preserved | 
| High-cardinality | Target encoding to replace categories with smoothed target statistics. Used 3 folds cross validation to help prevent target leakage & overfitting | 




# Target feature (LOS) analysis reveals the following 


| Statistic | Value |
| :--- | ---: |
| mean | 5.804 |
| median | 3.000 | 
| std | 8.821 | 
| min | 1.000 | 
| max | 120.000 | 
| skewness | 6.152 | 
| 25th_percentile | 2.000 | 
| 75th_percentile | 6.000 | 
| 95th_percentile | 19.000 | 
| 99th_percentile | 42.000 | 

### these information tell us:
- Average hospital stay in the dataset is 5 days
- Median tell us at least 50% of encounters last 3 days. We can notice how long stays affect the mean/average above by making it higher than the median.
- Std tells us there's a high variation in LOS 
- Minimum stay is 1 day
- Maximum stay is 120 days
- Skewness tells us there is an extremely right skewed distribution
- 25th percentile: at least 25% of stays last 2 days or less
- 75th percentile: at least 75% of stays last 6 days or less
- 95th percentile: at least 95% of stays last 19 days or less
- 99th percentile: at least 99% of stays last 42 days or less
- This suggests that most hospital LOS are short while a small proportion involves long hospitalization. long stays should be retained as we did because they carry meaningful clinical observations.
- The target statistics motivate us to use multiple regression metrics like MAE and RMSE, to assess prediction error and sensitivity to large errors in prolonged hospitalisations.
- All statistics were calculated using the training partition.



# Numerical features summary

                      mean          median     skewness      missing_%
                      
    Total Costs    26388.542127    14098.95    21.496730     0.000000


    Total Charges  90613.453145    47225.00    17.316512     0.000000


    Birth Weight   3176.034822     3200.00     -0.736554     90.527959


- Imputation is unnecessary for total costs and charges since they're missing 0% each. However, they're both extremely right skewed and would benefit from median imputation if they had missing values.
- Birth weight is moderately left skewed, that's why I implemented median imputation which is better for such a case. We can see that 90% of birth weights are missing in the dataset this reflects that neonates only represent 10% of the dataset


# Categorical features summary

                                         nunique                                              mode        missing_%
    Health Service Area                     8                                           New York City     0.240682
    Gender                                  3                                                   F         0.000000
    Race                                    4                                                 White       0.000000
    Ethnicity                               4                                        Not Span/Hispanic    0.000000
    Zip Code                               50                                                 112         1.900677
    Type of Admission                       6                                              Emergency      0.000000
    Patient Disposition                    19                                         Home or Self Care   0.000000
    APR MDC Description                    26          DISEASES AND DISORDERS OF THE CIRCULATORY SYSTEM   0.000000
    APR Medical Surgical Description        3                                                Medical      0.000000
    Payment Typology 1                      9                                                Medicare     0.010665
    Payment Typology 2                      9                                                Medicaid     54.782973
    Payment Typology 3                      9                                                Self-Pay     89.051287

- Number of unique values for each is <= 50, that's why they are not high-cardinality features. Mode tells us the most frequent value for each feature.


# High-cardinality features summary

                                     nunique                                          mode                   missing_%
    Hospital County                    57                                           New York                  0.240682
    Operating Certificate Number      158                                          7002054.0                  0.240682
    Permanent Facility Id             205                                             1456.0                  0.240682
    Facility Name                     203                               MOUNT SINAI HOSPITAL                  0.000000
    CCSR Diagnosis Description        475                                           LIVEBORN                  0.000000
    CCSR Procedure Description        320                       SPONTANEOUS VAGINAL DELIVERY                  29.322989
    APR DRG Description               336  NEONATE BIRTH WEIGHT > 2499 GRAMS, NORMAL NEWB...                  0.000000

- They all have + 50 unique values, that's why I categorized them as high-cardinality categorical features. Mode tells us the most frequent value for each feature.

# Binary feature summary

                                       nunique    count_0    count_1    percentage_0    percentage_1    missing_%
    Emergency Department Indicator        2       574169      963546       37.339          62.661          0.0

- There is only 1 binary feature I'm using. Summary shows us sum of 0 and 1 values, as well as each one's percentage prevalence. 







# Technologies

- Python
- Numpy
- Pandas
- Scikit-Learn




# Installation & usage
| Step | Instruction |
| :--- | ---: |
| 1 | Download the dataset | 
| 2 | Place Hospital_Inpatient_Discharges_(SPARCS_De-Identified)__2024_20261205.csv inside the project folder | 
| 3 | Install dependencies using pip install numpy pandas scikit-learn joblib | 
| 4 | Execute the script using Python model.py



# Reproducibility
rnadom_state=42 was implemented across training, validation, and testing splitting. It's also implemented in all models training, hyperparameter tuning and stratification, and permutation importance.



# Machine Learning methodology

- Preprocessing techniques including imputing, scaling, one-hot encoding, target encoding, and ordinal encoding
- Models: DummyRegressor, Linear regression, Ridge Decision tree, Random forest, and Gradient boosting
- Pipelines and Columntransformers
- Metrics including Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R squared
- Dealing with a huge dataset of +2 million records
- Cross validation
- Hyperparamter tuning
- Computational optimization
- Permutation importance
- Linear regression coefficients
- Decision tree and Random forests feature importances for impurity reduction



# Results Interpretation

- I prioritzed recall due to the sensitivity of missing TP alerts as this is a mortality prediction so we should prioritize not missing TP cases and minimize FN even in the expense of having excessive alerts.
- The best models that combine highest recall, precision, specificity, f1, ROC-AUC, AP, and Brier are:


| Model | Thresh | Prc | Rec | F1 | Spec | ROC-AUC | AvgPrc | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| logr | 0.10 | 0.31 | 0.74 | 0.44 | 0.84 | 0.88 | 0.52 | 0.056 |
| logr_b | 0.30 | 0.20 | 0.89 | 0.33 | 0.67 | 0.88 | 0.50 | 0.12 |
| dt_b | 0.30 | 0.188 | 0.86 | 0.31 | 0.65 | 0.85 | 0.41 | 0.14 |
| rf | 0.10 | 0.286 | 0.78 | 0.419 | 0.81 | 0.88 | 0.527 | 0.056 |
| rf_c | 0.10 | 0.389 | 0.65 | 0.488 | 0.90 | 0.88 | 0.527 | 0.057 |
| rf_b | 0.30 | 0.218 | 0.89 | 0.35 | 0.699 | 0.886 | 0.51 | 0.10 |
| hgb | 0.10 | 0.32 | 0.777 | 0.457 | 0.847 | 0.894 | 0.56 | 0.054 |
| hgb_b | 0.20 | 0.185 | 0.93 | 0.309 | 0.61 | 0.89 | 0.55 | 0.11 |
| hgb_b_c | 0.20 | 0.424 | 0.636 | 0.509 | 0.918 | 0.89 | 0.548 | 0.054 |
| hgb_b | 0.50 | 0.305 | 0.78 | 0.439 | 0.83 | 0.89 | 0.55 | 0.11 |

### The choice here is difficult because there are many good models with tempting high recall values but generally the original hgb at threshold 0.10 with its calibrated version is the most promising, at 0.77 recall, 0.32 precision, 0.45 F1, 0.84 specificity, 0.89 ROC-AUC, 0.56 Average precision, and 0.054 Brier score. 
### It displays the highest F1, ROC-AUC, Average prec, and specificity, and lowest Brier score among all competitor models shown. It's the model of choice as it balances all metrics perfectly. Its calibrated version just below it competes strongly with it as it provides slightly higher ROC-AUC and AP and slightly lower Brier score.

### Other competitor models include the highest recall models, outperforming the recall of hgb are: 
- hgb_b at thre 0.20 showing recall 0.93. Its calibrated version is so tempting to choose showing the highest precision in the list at 0.42
- rf_b at thre 0.30 showing recall 0.89
- logr_b at thre 0.30 showing recall 0.89
- dt_b at thre 0.30 showing recall 0.86
### Unfortunately, all of them show a weak precision at range of 0.18-0.20 which hgb outperforms. Also, hgb outperforms them in F1, specificity, ROC-AUC, Average precision, and Brier score. 

### Other competitor models but are outperformed by hgb in most metrics are: 
- logr thre 0.10 
- rf thre 0.10
- hgb_b thre 0.50

### All models however display good discrimination at ROC-AUC 0.88-0.89 for most models. 

### Dummy classifier was outperformed by all our models. Even though it displayed accuracy of 0.914 which is one of the highest accuracies among all models, it showed 0 recall and precision with 0.50 ROC-AUC which is also the lowest. That's why accuracy alone is misleading when interpreted alone. 


## Threshold Interpretation
- Thresholds 0.10, and 0.30 show the best performance among all thresholds across all models especially our selected shortlisted models.
- 0.10 threshold in particular shows the highest recall among other thresholds within same model e.g. hgb threshold 0.10 has higher recall than hgb thresholds 0.20, 0.30, and 0.50.
- However, as the threshold increases, the precision increases, specificity increases, but recall decreases. This applies to all models. 
- Generally, all balanced models achieved best results with thresholds 0.30 and 0.50. Meanwhile, original models achieved best results at thresholds 0.10 and 0.20. 



## Class balancing Interpretation
- Even though class balance gives more attention & weight contribution to minority positive class which only represents 8.63% in our dataset, balanced models tend to perform pretty similar to original models in our project. Balanced models however tend to produce higher recall but in the expense of lower precision.  




## Calibration interpretation
- Calibration generally produces lower Brier scores for calibrated models meaning it improves probability quality which is a good sign of making better calibration but on the expense of worsening some other metrics especially for our selected models.
- Calibration produces lower recall and higher precision and specificity for most models. Our selected models of choice above produce better balance of metrics without calibration. Recall is the most important metric in our case and calibration lowers it for most models.
- It doesn't generally add benefit to our model of choice: hgb at thre 0.10.




# Clinical deployment
Choosing the best model depends on clinical engineering judgement and requirements like:
- highest accepted Positive alerts number that combines TP and FP, we need to understand what makes an alert fatigue from excessive FP alerts.
- Consequences of missing TP cases i.e. higher FN cases. So, we need to know total number of missed positive cases that can be accommodated especially in such a sensitive case like mortality.
- External validation using patients from other hospitals.
- Clinical deployment also relies on data quality and representativeness, security & trustworthy ML, hospital requirements and more validation procedures.



# Hyperparamter Tuning
- refit="ap" average precision is selected for refitting.  
- The parameters of our top models that provided best scores are:
- hgb threshold 0.10: 'model__max_leaf_nodes': 30, 'model__max_iter': 150, 'model__learning_rate': 0.05. indicating that the middle balance is the best balance in gradient boosting for our 10 iterations in RandomizedSearchCV.
- All other hgb original & calibrated achieved best results at: 'model__max_leaf_nodes': 20, 'model__max_iter': 100, 'model__learning_rate': 0.1. indicating the best balance is also the middle balance.
- rf models all achieved best results at: 'model__n_estimators': 200, 'model__min_samples_leaf': 10, 'model__max_depth': 15. All these represent the highest values except min_samples_leaf which is the lowest value tested. This indicates the increase of trees and the more depth in rf with low minimum samples per leaf, the more accurate results will be produced.
- Most dt models all achieved best results at: 'model__max_depth': 5, 'model__min_samples_leaf': 20. This is the lowest depth and highest samples per leaf in all decision tree models for both metrics indicating that as we go with with high depth, overfitting could happen. Also, preferring mixing low depth with highest samples per leaf to learn more about the data.
- All logr models  achieved best results at: 'model__C': 0.1. This is the smallest C value implemented and it indicates the highest regularization implemented showing that all logistic regression models produce best results when regularized more.



# logistic regression coef interpretation

## Top and bottom features sorted by logr:

| Feature | logr_coeff | logr_b_coeff |
| :--- | :---: | ---: |
| high_cardinality__apache_3j_diagnosis_401.01 | 0.725 | 0.756 |
| high_cardinality__apache_3j_diagnosis_202.01 | 0.679 | 0.798 | 
| high_cardinality__apache_3j_diagnosis_102.01 | 0.664 | 0.858 | 
| binary__ventilated_apache | 0.594 | 0.583 | 
| binary__solid_tumor_with_metastasis | 0.549 | 0.595 | 
| high_cardinality__apache_3j_diagnosis_306.01 | -0.511 | -0.688 | 
| binary__elective_surgery | -0.529 | -0.546 | 
| high_cardinality__apache_3j_diagnosis_410.01 | -0.564 | -0.595 |
| high_cardinality__apache_3j_diagnosis_1206.03 | -0.599 | -0.719 |
| high_cardinality__apache_3j_diagnosis_407.01 | -0.728 | -0.689 |

## Top and bottom features sorted by logr_b:

| Feature | logr_coeff | logr_b_coeff |
| :--- | :---: | ---: |
| high_cardinality__apache_3j_diagnosis_102.01 | 0.664 | 0.858 |
| high_cardinality__apache_3j_diagnosis_202.01 | 0.679 | 0.798 | 
| high_cardinality__apache_3j_diagnosis_401.01 | 0.725 | 0.756 | 
| high_cardinality__apache_3j_diagnosis_nan | 0.326 | 0.641 | 
| high_cardinality__apache_3j_diagnosis_1204.02 | 0.370 | 0.614 | 
| high_cardinality__apache_3j_diagnosis_306.01 | -0.511 | -0.688 | 
| high_cardinality__apache_3j_diagnosis_407.01 | -0.728 | -0.689 | 
| high_cardinality__apache_3j_diagnosis_1206.03 | -0.599 | -0.719 |
| high_cardinality__apache_3j_diagnosis_1207.01 | -0.508 | -0.733 |
| high_cardinality__apache_3j_diagnosis_209.01 | -0.414 | -0.805 |

- high_cardinality__apache_3j_diagnosis_401.01: intracranial haemorrhage or haematoma
- high_cardinality__apache_3j_diagnosis_202.01: Respiratory arrest
- high_cardinality__apache_3j_diagnosis_102.01: Cardiac arrest
- high_cardinality__apache_3j_diagnosis_306.01: Bleeding, lower GI
- high_cardinality__apache_3j_diagnosis_410.01: Coma/change in level of consciousness
- high_cardinality__apache_3j_diagnosis_1206.03: Coronary Artery Bypass Graft (CABG) with single valve repair or replacement
- high_cardinality__apache_3j_diagnosis_407.01: Seizures (primary - no structural brain disease)
- high_cardinality__apache_3j_diagnosis_nan: Missing/unrecorded diagnosis
- high_cardinality__apache_3j_diagnosis_1204.02: Aneurysm, thoracic
- high_cardinality__apache_3j_diagnosis_1207.01: Coronary artery bypass graft (CABG) with valve repair or replacement
- high_cardinality__apache_3j_diagnosis_209.01: Asthma

### Among all 109 features including labs, vitals, probabilities, demographics and others, the high-cardinality feature "apache_3j_diagnosis" share the highest percentage in logistic regression ranking. Generally, there is a high correlation between the original and the balanced logr and the correlation score is 0.922 which is very strong correlation.

### logr top positive diagnoses in order are:

- intracranial haemorrhage
- respiratory arrest
- cardiac arrest
- ventilated apache/receiving ventilation
- tumor with metastasis
- It means they're associated with our target class of in-hospital mortality the most holding other features constant. As these features exist, so is the chance of mortality. The higher the number is, the more association with mortality. The lower the number is, the lower association.

  
### logr top negative diagnoses in order are:

- seizure without structural brain disease
- Coronary Artery Bypass Graft (CABG) with single valve repair or replacement
- Coma/change in level of consciousness
- elective/non-urgent surgery
- bleeding/lower GI
- Meaning they're the least associated with our target class of in-hospital mortality holding other features contant. The more negative the number is, the less the association with mortality. The less negative the number is, the less is the association. 

#### logr_b top positive diagnoses are cardiac arrest, respiratory arrest, intracranial hemorrhage, Missing/unrecorded diagnosis, and Aneurysm, thoracic.
#### logr_b top negative diagnoses are Asthma, Coronary artery bypass graft (CABG) with valve repair or replacement, CABG with single valve repair or replacement, Seizures without structural brain disease, Bleeding lower GI.

  
## Although both models share an extreme correlation in positive and negative features. However, they disagree on some features such as:

| Feature | logr_coeff | logr_b_coeff |
| :--- | :---: | ---: |
| numerical__missingindicator_apache_4a_hospital_death_prob | 0.078 | -0.044 |
| numerical__hematocrit_apache | 0.063 | -0.010 | 
| numerical__missingindicator_d1_spo2_min | 0.017 | -0.003 | 
| numerical__h1_glucose_max | 0.015 | -0.027 | 
| numerical__bilirubin_apache | 0.015 | -0.009 | 
| numerical__d1_potassium_min | 0.011 | -0.009 | 
| numerical__missingindicator_d1_wbc_min | 0.008 | -0.060 | 
| numerical__missingindicator_d1_resprate_max | 0.007 | -0.001 | 
| numerical__missingindicator_d1_resprate_min | 0.007 | -0.001 | 
| categorical__gender_F | -0.321 | 0.041 | 
| categorical__gender_M | -0.289 | 0.093 | 
| high_cardinality__apache_3j_diagnosis_211.09 | -0.232 | 0.037 | 
| categorical__apache_3j_bodysystem_Sepsis | -0.115 | 0.003 | 
| categorical__hospital_admit_source_Emergency Department | -0.107 | 0.013 | 
| numerical__missingindicator_apache_4a_icu_death_prob | -0.094 | 0.012 | 
| numerical__apache_4a_icu_death_prob | -0.077 | 0.014 | 
| high_cardinality__apache_3j_diagnosis_204.01 | -0.061 | 0.092 | 

- high_cardinality__apache_3j_diagnosis_204.01: ARDS — Acute Respiratory Distress Syndrome / non-cardiogenic pulmonary edema
- high_cardinality__apache_3j_diagnosis_211.09: Respiratory disorder, other

### Some of the most prominent positive features for logr and negative for logr_b are:
- hematocrit_apache
- bilirubin_apache
- d1_spo2_min: lowest oxygen saturation measured in first 24 hours
- h1_glucose_max: highest glucose measured in first hour
- d1_potassium_min: lowest potassium measured in first 24 hours
- Those features are more likely associated with mortality for original logr but NOT associated with mortality in balanced logr. However, small sign changes close to zero may not be practically meaningful.


### Some of the most prominent negative features for logr and positive for logr_b are:
- ARDS — Acute Respiratory Distress Syndrome / non-cardiogenic pulmonary edema
- hospital_admit_source_Emergency Department
- apache_3j_bodysystem_Sepsis: diagnosed as sepsis case
- Respiratory disorder, other.
- Those features are more likely associated with mortality for balanced logr but NOT associated with mortality in original logr. However, small sign changes close to zero may not be practically meaningful.


### Gender difference is as follows:
- Original logr: negative for both male and female, meaning neither genders is associated with increased mortality i.e. gender doesn't play a role in mortality prediction. However, male gender is more likely associated with mortality because it demonstrates less negative coefficient. 
- Balanced logr: positive for both male and female, meaning both genders are associated with increased mortality i.e. gender plays a role in mortality prediction. However, male gender is more like associated with mortality because it demonstrates higher positive value.
- However, this is inconclusive and we still need to investigate permutation importance and tree importances. 


### Intracranial haemorrhage, respiratory arrest, cardiac arrest are the top 3 highest positive features for both logr and logr_b indicating that these conditions are associated with our target class the most, as they exist, so is the chance of mortality does.

### Other features agreed on the most by the balanced and original models that also contribute to our positive target class are: 
- ventilated_apache: whether the patient received ventilation or not
- solid_tumor_with_metastasis: binary
- Subdural/Epidural haematoma
- Acute hepatic failure
- Subarachnoid haemorrhage / intracranial aneurysm
- Head (CNS) only trauma
- arf_apache: Acute renal failure in first 24 hours of hospital admission
- immunosuppression: binary feature
- Head trauma +/- multi trauma
- Acid-Base / electrolyte disturbance

#### Notice that all those features are mostly derived from the high cardinality "apache_3j_diagnosis" feature. The presence of any of these reflects the most association with mortality.


### On the other hand, the most negative features agreed on by both original and balanced logr are:
- Seizures (primary-no structural brain disease)
- Coma/change in level of consciousness
- elective_surgery: Binary whether the patient was admitted for elective surgery
- Bleeding, lower GI: like hemorrhoids, anal fistula/fissure
- CABG alone, coronary artery bypass grafting
- icu_admit_source_Operating Room / Recovery
- Bleeding, upper GI: like Peptic ulcer disease
- Asthma
- Carbon monoxide, arsenic, or cyanide poisoning
- Diabetic ketoacidosis (DKA)

#### These features are the least associated with in-hospital mortality and they all belong to the high cardinality "apache_3j_diagnosis" feature. 




# Decision trees and random forests feature importances

#### Original and balanced decision tree models are correlated in their choices of feature importance for purity and homogeneity and decreasing their impurity. They both use these same features set the most:
- apache_4a_icu_death_prob: probabilistic prediction of in ICU mortality for the patient based on Apache 4a. Original decision tree gives it 0.445 feature importance for homogenity.
- apache_4a_hospital_death_prob: probabilistic prediction of in-hospital mortality based on Apache 4a. Balanced decision tree gives it 0.793 feature importance for homogenity.
- d1_lactate_max: Highest lactate concentration in first 24 hours.
- d1_heartrate_min: Lowest heart rate in first 24 hours.
- d1_spo2_min: Lowest o2 saturation in first 24 hours.
- d1_temp_max: Highest temperature recorded in first 24 hours.
- d1_sysbp_min: Lowest systolic bp recorded in first 24 hours.


#### Original and balanced random forest models use the same features above for purity & homogeneity and even other features including:
- numerical__d1_sysbp_noninvasive_min: Lowest systolic blood pressure in first 24 hours, non-invasively measured
- numerical__d1_sysbp_min: Lowest systolic blood pressure during in first 24 hours, either non-invasively or invasively measured
- d1_arterial_ph_min: Lowest arterial pH in first 24 hours
- gcs_motor_apache: motor component of the Glasgow Coma Scale


| Model | Feature | Tree importance |
| :--- | :---: | ---: |
| dt | apache_4a_icu_death_prob | 0.445 |
| dt_b | apache_4a_icu_death_prob | 0.058 |
| rf | apache_4a_icu_death_prob | 0.083 |
| rf_b | apache_4a_icu_death_prob | 0.091 |
| dt | apache_4a_hospital_death_prob | 0.143 |
| dt_b | apache_4a_hospital_death_prob | 0.793 |
| rf | apache_4a_hospital_death_prob | 0.092 |
| rf_b | apache_4a_hospital_death_prob | 0.093 |

We can see how the balanced dt model relies on apache_4a_hospital_death_prob the most for purity, and original dt relies the most on apache_4a_icu_death_prob. Meanwhile, original and balanced rf rely on many features for purity and both of these features are relied on a little for their purity. 



# Permutation importances

### ROC-AUC is used to measure performance changes between original validation ROC-AUC and mean shuffled ROC-AUC. All models logistic regression, decision trees, random forests, and gradient boosting originals and balanced rely on similar set of features for ranking positive from negative classes including:
- logr + logr_b: age - apache_4a_hospital_death_prob - h1_mbp_noninvasive_min - d1_bun_max - d1_hemaglobin_min - apache_3j_diagnosis - d1_mbp_min 
- dt + dt_b: apache_4a_hospital_death_prob - apache_4a_icu_death_prob - d1_spo2_min - d1_lactate_max 
- rf + rf_b: apache_4a_hospital_death_prob - apache_4a_icu_death_prob - age - ventilated_apache 
- hgb + hgb_b: apache_4a_hospital_death_prob - apache_4a_icu_death_prob - age - ventilated_apache - d1_spo2_min
- hgb is our model of choice and it uses apache_4a_hospital_death_prob the most for permutation importance. It's more important than any other individual feature. 


#### However, there is an agreement between trees feature importance and permutation importance. So, original & balanced dt tree importances and permutation importances are both positive. 

| Model | Feature | Tree importance | Permutation importance |
| :--- | :---: | :---: | ---: |
| dt | apache_4a_hospital_death_prob | 0.143 | 0.11 |
| dt | apache_4a_icu_death_prob | 0.445 | 0.038 |
| dt | d1_spo2_min | 0.031 | 0.006 |
| dt | d1_lactate_max | 0.066 | 0.006 |
| dt | age | 0.005 | 0.000 |
| dt | ventilated_apache | 0.001 | 0.000 |
| rf | apache_4a_hospital_death_prob | 0.092 | 0.013 |
| rf | apache_4a_icu_death_prob | 0.083 | 0.010 |
| rf | age | 0.010 | 0.003 |
| rf | ventilated_apache | 0.017 | 0.003 |


#### This means these features contribute a lot in purity of the decision trees and random forests and actually provided lower shuffled ROC-AUC than the original validation ROC-AUC. Which means shuffling the feature hurts performance because shuffling harmed ROC-AUC and made it lower. 



# Test set evaluation

### Our model of choice is: gradient boosting at threshold 0.10.

| Metric | Validation | Test |
| :--- | :---: | ---: |
| Acc | 0.841 | 0.846 |
| Prc | 0.324 | 0.334 | 
| Rec | 0.778 | 0.788 | 
| F1 | 0.458 | 0.469 | 
| Spc | 0.847 | 0.852 | 
| Roc | 0.894 | 0.904 | 
| AP | 0.561 | 0.602 | 
| Brier | 0.054 | 0.051 |
| TP | 923 | 935 |
| FP | 1923 | 1862 |
| TN | 10647 | 10708 |
| FN | 264 | 252 |

- Based on the results shown, we can see that testing and validation are pretty similar and there's a slight improvement on the testing set supporting consistency and slight improvement of results and good generalization with unseen patients within the same dataset. Discrimination also remains strong, actually, average precision has increased in testing set and Brier decreased indicating better probability prediction quality.
- External validation however is still required before considering clinical deployment.




# Project limitations
- Imbalanced dataset with the positive class representing only 8.63% of the entire dataset.
- A historical dataset: WiDS Datathon 2020: ICU Mortality Prediction. 
- Lack of external validation
- Strong reliance on APACHE mortality probabilities
- Some missingness in lab measurements
- Some feature redundancy
- Possible hospital-specific measurement practices
- Limited threshold exploration


 # Future improvements
 - Additional clinical predictors
 - More thresholds to be selected like [0.07, 0.15, 0.25]
 - More feature engineering and external validation


# Abbreviation guide
| Abbreviation | Guide |
| :--- | ---: |
| logr | Logistic Regression | 
| dt | Decision Tree | 
| rf | Random Forest | 
| hgb | Histogram Gradient Boosting |
| _b | balanced |
| _c | calibrated |
| _b_c | balanced & calibrated |
| imp | tree importances |
| imp_m | mean permutation importance |
| imp_std | standard deviation permutation importance |

