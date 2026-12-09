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
- Models: DummyRegressor, Linear regression, Ridge, Decision tree, Random forest, and Gradient boosting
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

- I prioritize RMSE due to its greater sensitivity to large errors of over and underpredictions as this is a LOS prediction so we should prioritize not having large over or underpredictions cases.
- The best models that combine lowest MAE, RMSE, and highest R² are:


| Model | MAE | RMSE | R² | MAE_T | RMSE_T | R²_T | mean_resid | med_resid | std_resid | underpred_% | overpred_% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| ridge | 2.59 | 5.34 | 0.62 | 2.60 | 5.45 | 0.61 | 0.018 | -0.36 | 5.34 | 43.09 | 56.90 | 
| dt | 1.53 | 3.46 | 0.84 | 1.45 | 3.09 | 0.87 | 0.015 | -0.06 | 3.46 | 43.85 | 55.19 | 
| rf | 1.45 | 3.21 | 0.86 | 1.41 | 3.05 | 0.87 | 0.021 | -0.10 | 3.21 | 43.74 | 56.25 | 
| hgb | 1.73 | 3.55 | 0.83 | 1.72 | 3.53 | 0.83 | 0.012 | -0.17 | 3.55 | 44.88 | 55.11 | 



### I measure metrics on both validation and training partitions. Training partitions are represented with the T letter after a metric. When looking at training & validation metrics, we can see that no overfitting occured at any metric. Also, this indicates good generalisation on unseen data within the same dataset of +2 million records.

#### The choice here is difficult because there are many good models with tempting low RMSE values but one that stands out is the random forest as the most promising. MAE of 1.45 tells us that model's predictions are on average only 1.45 days away from actual LOS. Due to its lowest RMSE, rf reflects that it has the least big errors. Higher RMSE means more big errors as RMSE squares big errors and punishes them

#### random forest also has the closest R² to 1. R² indicates how much the model improves above the mean of the validation set. the closer to 1, the better. Generally, 0.8 value for R² indicates substantial improvement over the mean baseline



### Random forest regressor displays the lowest MAE, RMSE, and highest R² for training and validation sets among all competitor models shown. It's the model of choice as it balances all metrics perfectly.

#### Non-linear models performed better than linear models in our results. Also, all models outperfom the dummy regressors. 
### Ridge performed identically the same as linear regression indicating that controlling model's complexity & coefficients with L2 regularization doesn't help in providing better results even though we used 4 different alpha values in hyperparameter tuning to control regularization in Ridge. The higher the alpha value the more regularization will be implemented. 

#### Tree and ensemble models however display very similar performance across metrics, they differ only in decimal values. Underprediction and overprediction are also close to identical across these models. Overprediction percentage however is more than underprediction percentage by approx. 55% overprediction and 45% underprediction.



### Other competitor models that are actually outperformed significantly by our selected models are: 

| Model | MAE | RMSE | R² | MAE_T | RMSE_T | R²_T | mean_resid | med_resid | std_resid | underpred_% | overpred_% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| linr_reg | 2.59 | 5.34 | 0.62 | 2.60 | 5.45 | 0.61 | 0.018 | -0.36 | 5.34 | 43.09 | 56.90 | 
| dummy_med | 3.94 | 9.20 | -0.10 | 3.94 | 9.25 | -0.10 | 2.81 | 0 | 8.76 | 45.88 | 38.82 | 
| dummy_mean | 4.64 | 8.76 | -2.12 | 4.64 | 8.82 | 0 | 0.012 | -2.80 | 8.76 | 29.28 | 70.71 | 

- We can see that DummyRegressor mean has slightly lower RMSE than the median DummyRegressor. However, mean DummyRegressor performs worse MEA and R². Furthermore, they both have negative R² indicating they have worse prediction than the mean of the validation set. Unlike R² of training set (R²_T), which they both approx. gave equal prediction to the training set mean demonstarted by 0 R² in the training set R². They both however don't demonstrate overfitting 
- They were both significantly outperformed by linear regression which shows an identical performance to the Ridge as discussed earlier 




# Clinical deployment
Choosing the best model depends on clinical engineering judgement and requirements like:
- Accepted error boundary. We need to understand what makes the error boundary intolerable. Our MAE for our selected model is 1.45 days i.e. on average only 1.45 days away from actual LOS. RMSE is 3.21 days reflecting slight increase from MAE and slightly more big errors by approx. 1 day.   
- Consequences of overpredictions and underpredictions. So, we need to know total number of under or overpredicted days that can be accommodated especially in such a sensitive case like LOS. Also, we need to know which is worse, Overprediction or underprediction? In our case there are slightly higher overpredictions than underpredictions.
- External validation using patients from other hospitals.
- Clinical deployment also relies on data quality and representativeness, security & trustworthy ML, hospital requirements and more validation procedures.



# Hyperparamter Tuning
- refit="mae" Mean Absolute Error is selected for refitting.  
- The parameters of our top models that provided best scores are:
- hgb: 'model__max_leaf_nodes': 15, 'model__max_iter': 100, 'model__learning_rate': 0.1. indicating that the higher balance is the best balance in gradient boosting for our 4 iterations in RandomizedSearchCV.
- rf achieved best results at: 'model__n_estimators': 50, 'model__max_depth': 15. All these represent the highest values. This indicates the increase of trees and the more depth in random forests with our default minimum samples per leaf of 10, the more accurate results will be produced.
- dt achieved best results at: 'model__max_depth': 15, 'model__min_samples_leaf': 10. This is the maximum depth and lowest samples per leaf I selected indicating that as we go with with higher depth, more learning could happen instead of overfitting. Also, preferring mixing max depth with lowest samples per leaf to learn more about the data.
- Ridge achieved best results at: 'model__alpha': 1.0. This is the highest alpha value implemented among 3 other values and it indicates the highest regularization implemented showing that linear regression models produce best results when regularized more.






# Linear regression & Ridge coef interpretation

## Top and bottom features sorted by linr:

| Feature | linr_coeff | ridge_coeff |
| :--- | :---: | ---: |
| categorical__APR MDC Description_MENTAL DISEASES AND DISORDERS | 3.615 | 3.615 |
| categorical__Payment Typology 3_Department of Corrections | 3.552 | 3.350 | 
| numerical__Total Costs | 3.344 | 3.344 | 
| categorical__Patient Disposition_Psychiatric Hospital or Unit of Hosp | 2.243 | 2.242 | 
| numerical__Total Charges | 2.050 | 2.050 | 
| categorical__Patient Disposition_Skilled Nursing Home | 1.915 | 1.914 | 
| categorical__APR MDC Description_ALCOHOL/DRUG USE AND ALCOHOL/DRUG INDUCED ORGANIC MENTAL DISORDERS | 1.755 | 1.755 | 
| categorical__APR MDC Description_PREGNANCY, CHILDBIRTH AND THE PUERPERIUM | 1.700 | 1.699 | 
| APR MDC Description_NEWBORNS AND OTHER NEONATES WITH CONDTN ORIG IN PERINATAL PERIOD | 1.606 | 1.605 | 
| categorical__Patient Disposition_Hosp Basd Medicare Approved Swing Bed | 1.279 | 1.277 | 
| categorical__Health Service Area_Long Island | -1.345 | -1.344 |
| categorical__APR MDC Description_MULTIPLE SIGNIFICANT TRAUMA | -1.352 | -1.352 |
| categorical__Patient Disposition_Short-term Hospital | -1.410 | -1.410 |
| categorical__APR MDC Description_BURNS | -1.414 | -1.413 |
| categorical__Health Service Area_New York City | -1.512 | -1.511 |
| categorical__Patient Disposition_Expired | -1.848 | -1.849 |
| categorical__Patient Disposition_Critical Access Hospital | -2.054 | -2.043 |
| categorical__Patient Disposition_Left Against Medical Advice | -2.087 | -2.087 |
| categorical__APR MDC Description_LYMPHATIC, HEMATOPOIETIC, OTHER MALIGNANCIES, CHEMOTHERAPY AND RADIOTHERAPY | -2.304 | -2.304 |

## Top and bottom features sorted by Ridge are identical to sorting by linr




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
- A historical dataset: Hospital Inpatient Discharges (SPARCS De-Identified): 2024 
- Lack of external validation
- Some missingness in lab measurements
- Some feature redundancy
- Possible hospital-specific measurement practices




 # Future improvements
 - Additional clinical predictors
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

