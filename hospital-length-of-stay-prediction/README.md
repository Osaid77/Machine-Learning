# Project overview

A machine learning model to Predict hospital Length of Stay (LOS) using clinical information collected about the patient. It includes two experiments, first is retrospective experiment that includes all the clinical information about the patient by the time of their discharge, I use all features in the dataset in this experiment. Second is an admission experiment to predict LOS by the time of admission only using information available by the time of admission, no other features were used to prevent temporal data leakage. I use multiple regressors to predict our target including the dummy regressor.
Data is split into 70% training, 15% validation, and 15% for testing and data is already unique i.e. each record represents a hospital discharge encounter. Repeat patients cannot be ruled out.



| | Experiment 1 | Experiment 2 |
| :--- | :---: | ---: |
| Name | Retrospective LOS | Admission-time LOS |
| Features | All features in the dataset including discharge info (26 features) | Only features available at admission (13 features) | 
| Objective | Investigate factors associated with LOS | Predict LOS at admission | 
| Application | Retrospective analysis | Prospective clinical decision support | 
| Relevance | Operational analytics | Predictions | 

### To ensure fair comparison, I preserved the same partitions split, metrics, models, parameter grids, and cross validation. 


# Summary

| | Experiment 1 | Experiment 2 |
| :--- | :---: | ---: |
| Name | Retrospective LOS | Admission-time LOS |
| Dataset | +2.19M | +2.19M |
| Predictors | 26 | 13 | 
| Chosen model | Random forest | Random forest | 
| Test MAE | 1.463 | 4.092 | 
| Test RMSE | 3.260 | 8.251 | 
| Test R² | 0.866 | 0.143 | 



# Clinical problem & objective

Hospital LOS should be both assessed retrospectively and predicted because it assists in hospital planning, logistics, dynamics, resource allocation, and management. I built a model to predict LOS using a variety of features including categorical, numerical, binary, ordinal, and high-cardinality features.





# Dataset description

- Dataset: Hospital Inpatient Discharges (SPARCS De-Identified): 2024. Data Provided By: New York State Department of Health
- Instances: 2,196,737
- No duplicates exist
- Total Features in the dataset: 33 including the target and the identifiers
- Examined each of the 33 features based on which ones are appropriate from clinical sense perspective, value counts, nunique, missingness percentage, skewness, equality, correlation, and mode i.e. most frequent category for each feature. Only kept the most relevant features for predictions.

- Features used in this project experiment 1 are 26 in total and in experiment 2 are 13 in total including categorical, numerical, binary, high-cardinality, and ordinal features. They span demographic, statistics, scores, severity of illness, and diagnoses.

| Feature group | Count | Examples |
| :--- | :---: | ---: |
| Categorical | 12 | gender, race, type of admission, patient disposition |
| Numerical | 3 | total charges, total costs | 
| Binary | 1 | Emergency Department Indicator | 
| Ordinal | 3 | Age group, APR Severity of Illness Description, APR Risk of Mortality | 
| High-cardinality | 7 | Hospital County, CCSR Diagnosis Description, CCSR Procedure Description | 
| Total features for experiment 1 | 26 |  | 
| Total features for experiment 2 | 13 | Removed all features unavailable by the time of admission | 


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
| random forest and gradient boosting: max_features=0.5 | Randomly using only half of the total transformed features available after encoding will be used at each split. This also enhances generalization by reducing correlation between trees |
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



<br>
<br>

### Target feature (LOS) analysis reveals the following 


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

##### these information tell us:
- Mean LOS in the dataset is 5.804 days
- Median tell us at least 50% of encounters last 3 days or less. We can notice how long stays affect the mean/average above by making it higher than the median.
- Std tells us there's a high variation in LOS 
- Minimum stay is 1 day
- Maximum stay is capped at 120 days
- Skewness tells us there is an extremely right skewed distribution
- 25th percentile: at least 25% of stays last 2 days or less
- 75th percentile: at least 75% of stays last 6 days or less
- 95th percentile: at least 95% of stays last 19 days or less
- 99th percentile: at least 99% of stays last 42 days or less
- This suggests that most hospital LOS are short while a small proportion involves long hospitalization. long stays should be retained as we did because they carry meaningful clinical observations.
- The target statistics motivate us to use multiple regression metrics like MAE and RMSE, to assess prediction error and sensitivity to large errors in prolonged hospitalisations.
- All statistics were calculated using the training partition.


<br>
<br>

### Numerical features summary

                      mean          median     skewness      missing_%
                      
    Total Costs    26388.542127    14098.95    21.496730     0.000000


    Total Charges  90613.453145    47225.00    17.316512     0.000000


    Birth Weight   3176.034822     3200.00     -0.736554     90.527959


- Imputation is unnecessary for total costs and charges since they're missing 0% each. However, they're both extremely right skewed and would benefit from median imputation if they had missing values.
- Birth weight is moderately left skewed, that's why I implemented median imputation which is better for such a case. We can see that 90% of birth weights are missing in the dataset this reflects that neonates only represent 10% of the dataset. Missingness reflects non-applicability to non-neonatal encounters. Exact neonatal prevalence requires verification.

<br>
<br>

### Categorical features summary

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

<br>
<br>

### High-cardinality features summary

                                     nunique                                          mode                   missing_%
    Hospital County                    57                                           New York                  0.240682
    Operating Certificate Number      158                                          7002054.0                  0.240682
    Permanent Facility Id             205                                             1456.0                  0.240682
    Facility Name                     203                               MOUNT SINAI HOSPITAL                  0.000000
    CCSR Diagnosis Description        475                                           LIVEBORN                  0.000000
    CCSR Procedure Description        320                       SPONTANEOUS VAGINAL DELIVERY                  29.322989
    APR DRG Description               336  NEONATE BIRTH WEIGHT > 2499 GRAMS, NORMAL NEWB...                  0.000000

- They all have + 50 unique values, that's why I categorized them as high-cardinality categorical features. Mode tells us the most frequent value for each feature.

<br>
<br>

### Binary feature summary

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
random_state=42 was implemented across training, validation, and testing splitting. It's also implemented in all models training, hyperparameter tuning and stratification, and permutation importance.



# Machine Learning methodology

- Preprocessing techniques including imputing, scaling, one-hot encoding, target encoding, and ordinal encoding
- Models: DummyRegressor, Linear regression, Ridge, Decision tree, Random forest, and Gradient boosting
- Pipelines and Columntransformers
- Metrics including Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R squared
- Dealing with a huge dataset of +2 million records
- Cross validation
- Hyperparameter tuning
- Computational optimization
- Permutation importance
- Linear regression & ridge coefficients
- Decision tree and Random forests feature importances for impurity reduction



# Results Interpretation

- I prioritize RMSE because it gives greater weight to large errors of over and underpredictions as this is a LOS prediction so we should prioritize not having large over or underpredictions cases.
- The best models that combine lowest MAE, RMSE, and highest R² for experiment 1 are:

| Model | MAE | RMSE | R² | MAE_T | RMSE_T | R²_T | mean_resid | med_resid | std_resid | underpred_% | overpred_% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| ridge | 2.59 | 5.34 | 0.62 | 2.60 | 5.45 | 0.61 | 0.018 | -0.36 | 5.34 | 43.09 | 56.90 | 
| dt | 1.53 | 3.46 | 0.84 | 1.45 | 3.09 | 0.87 | 0.015 | -0.06 | 3.46 | 43.85 | 55.19 | 
| rf | 1.45 | 3.21 | 0.86 | 1.41 | 3.05 | 0.87 | 0.021 | -0.10 | 3.21 | 43.74 | 56.25 | 
| hgb | 1.73 | 3.55 | 0.83 | 1.72 | 3.53 | 0.83 | 0.012 | -0.17 | 3.55 | 44.88 | 55.11 | 


### I measure metrics on both validation and training partitions. Training partitions are represented with the T letter after a metric. When looking at training & validation metrics, we can see that no overfitting occured at any metric. Also, this indicates good generalisation on unseen data within the same dataset of +2 million records.

#### The choice here is difficult because there are many good models with tempting low RMSE values but one that stands out is the random forest as the most promising. MAE of 1.45 tells us that model's predictions are on average only 1.45 days away from actual LOS. Due to its lowest RMSE, rf reflects that it has the least big errors. Higher RMSE means more big errors as RMSE squares big errors and punishes them

#### random forest also has the closest R² to 1. R² indicates how much the model improves above the mean of the validation set. the closer to 1, the better. Generally, 0.8 value for R² indicates substantial improvement over the mean baseline

<br>
<br>


### Random forest regressor displays the lowest MAE, RMSE, and highest R² for training and validation sets among all competitor models shown. It's the model of choice as it balances all metrics perfectly.

#### Non-linear models performed better than linear models in our results. Also, all models outperfom the dummy regressors. 
#### Ridge performed identically the same as linear regression indicating that controlling model's complexity & coefficients with L2 regularization doesn't help in providing better results even though we used 4 different alpha values in hyperparameter tuning to control regularization in Ridge. The higher the alpha value the more regularization will be implemented. 

#### Tree and ensemble models however display very similar performance across metrics, they differ only in decimal values. Underprediction and overprediction are also close to identical across these models. Overprediction percentage however is more than underprediction percentage by approx. 55% overprediction and 45% underprediction.

<br>
<br>


### Other competitor models that are actually outperformed significantly by our selected models are: 

| Model | MAE | RMSE | R² | MAE_T | RMSE_T | R²_T | mean_resid | med_resid | std_resid | underpred_% | overpred_% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| linr_reg | 2.59 | 5.34 | 0.62 | 2.60 | 5.45 | 0.61 | 0.018 | -0.36 | 5.34 | 43.09 | 56.90 | 
| dummy_med | 3.94 | 9.20 | -0.10 | 3.94 | 9.25 | -0.10 | 2.81 | 0 | 8.76 | 45.88 | 38.82 | 
| dummy_mean | 4.64 | 8.76 | -2.12 | 4.64 | 8.82 | 0 | 0.012 | -2.80 | 8.76 | 29.28 | 70.71 | 

- We can see that DummyRegressor mean has slightly lower RMSE than the median DummyRegressor. However, mean DummyRegressor performs worse MEA and R². Furthermore, they both have negative R² indicating they have worse prediction than the mean of the validation set. Unlike R² of training set (R²_T), which they both approx. gave equal prediction to the training set mean demonstarted by 0 R² in the training set R². They both however don't demonstrate overfitting 
- They were both significantly outperformed by linear regression which shows an identical performance to the Ridge as discussed earlier 

<br>
<br>


### Experiment 2: Admission-time prediction 
- All the above was for experiment 1 retrospective analysis. Let's look at experiment 2 prediction by admission time features results:

| Model | MAE | RMSE | R² | MAE_T | RMSE_T | R²_T | mean_resid | med_resid | std_resid | underpred_% | overpred_% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| dummy_med | 3.94 | 9.20 | -0.1 | 3.94 | 9.25 | -0.10 | 2.81 | 0 | 8.76 | 45.88 | 38.82 | 
| dummy_mean | 4.64 | 8.76 | -2.12 | 4.64 | 8.82 | 0 | 0.01 | -2.80 | 8.76 | 29.28 | 70.71 | 
| ridge | 4.38 | 8.39 | 0.08 | 4.39 | 8.43 | 0.08 | 0.01 | -1.77 | 8.39 | 31.67 | 68.32 | 
| dt | 4.10 | 8.16 | 0.13 | 4.07 | 8.13 | 0.14 | -0.004 | -1.27 | 8.16 | 31.24 | 68.75 | 
| rf | 4.06 | 8.11 | 0.14 | 4.05 | 8.11 | 0.15 | 0.01 | -1.32 | 8.11 | 30.58 | 69.41 | 
| hgb | 4.13 | 8.16 | 0.13 | 4.13 | 8.19 | 0.13 | 0.008 | -1.45 | 8.16 | 29.74 | 70.25 | 


#### I would still choose random forest as my choice for experiment 2. However, we can see that for most models MAE and RMSE have increased significantly due to less features and information given as we go from 26 features in experiment 1 to 13 features in experiment 2. R² also decreases significantly reflecting close to equal prediction to the validation set mean, unlike experiment 1 which performed better prediction than the mean.

#### This reveals how retrospective (Experiment 1) access to information can create an overly optimistic impression of what a model could achieve in prospective (Experiment 2) clinical practice.

#### Again non-linear models performed better than linear models. Ridge performed identically the same as linear regression indicating that there's no impact from regularization. In this experiment, we can see that dummy regressors median have lower MAE than all models. So, simply predicting median is better than training ML models. However, ML models have lower RMSE, and higher R² than the dummy regressors. 



<br>
<br>



# Hyperparamter Tuning
- refit="mae" Mean Absolute Error is selected for refitting, meaning hyperparameters were selected by minimising MAE. The final model above was selected based on lowest RMSE while considering other metrics.
- Both experiment 1 and experiment 2 use the same hyperparamters configurations.
- The parameters of our top models that provided best scores are:
- hgb: 'model__max_leaf_nodes': 15, 'model__max_iter': 100, 'model__learning_rate': 0.1. indicating that the higher balance is the best balance in gradient boosting for our 4 iterations in RandomizedSearchCV.
- rf achieved best results at: 'model__n_estimators': 50, 'model__max_depth': 15. All these represent the highest values. This indicates the increase of trees and the more depth in random forests with our default minimum samples per leaf of 10, the more accurate results will be produced.
- dt achieved best results at: 'model__max_depth': 15, 'model__min_samples_leaf': 10. This is the maximum depth and lowest samples per leaf I selected indicating that as we go with with higher depth, more learning could happen instead of overfitting. Also, preferring mixing max depth with lowest samples per leaf to learn more about the data. Although experiment 2 uses min_samples_leaf 20 because it needs to see more information from the less features it has.
- Ridge achieved best results at: 'model__alpha': 1.0. This is the highest alpha value implemented among 3 other values and it indicates the highest regularization implemented showing that linear regression models produce best results when regularized more.






# Linear regression & Ridge coef interpretation

## Top and bottom features sorted by linr for experiment 1 are:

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
| categorical__APR MDC Description_NEWBORNS AND OTHER NEONATES WITH CONDTN ORIG IN PERINATAL PERIOD | 1.606 | 1.605 | 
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

### Top and bottom features sorted by Ridge are identical to sorting by linr


### Among all 26 features including demographic, statistics, severity of illness, diagnoses and others, categorical features share the highest percentage & extremely dominated linear regression & ridge ranking especially the features "APR MDC Description" and "Patient Disposition". Also, there is an extreme correlation between linr & ridge with a correlation score of 0.999 which is very strong correlation.


### Top positive features for linr & ridge in order are:

- Mental diseases & disorders
- Payment type department of correction
- Total costs
- Patient disposition to psychiatric Hospital or Unit of Hosp
- Total charges
- Patient disposition to skilled Nursing Home
- ALCOHOL/DRUG USE AND ALCOHOL/DRUG INDUCED ORGANIC MENTAL DISORDERS
- PREGNANCY, CHILDBIRTH AND THE PUERPERIUM
- NEWBORNS AND OTHER NEONATES WITH CONDTN ORIG IN PERINATAL PERIOD
- It means they're associated with our target regression of LOS the most holding other features constant. As these features exist, so is LOS prediction. The higher the coefficient number is, the more association with LOS. The lower the number is, the lower association. For example, An increase of one encoded unit of Mental diseases & disorders is associated with 3.615 additional predicted days.


  
### Top negative features for linr & ridge in order are:

- LYMPHATIC, HEMATOPOIETIC, OTHER MALIGNANCIES, CHEMOTHERAPY AND RADIOTHERAPY
- Patient Disposition: Left Against Medical Advice
- Patient Disposition: Critical Access Hospital
- Patient Disposition: Expired
- Health Service Area: New York City
- BURNS
- Short-term Hospital
- Area_Long Island
- Meaning they're negatively associated with our target regression of LOS holding other features constant. The more negative the number is, the less the LOS will be. For example, An increase of one encoded unit of Critical Access Hospital is associated with 2.054 fewer predicted days.


#### Other positive features agreed on by both models are: 
- Medicare Cert Long Term Care Hospital
- Patient Disposition_Hospice - Home
- Health Service Area_Southern Tier
- Type of Admission_Newborn, DISEASES AND DISORDERS OF THE FEMALE REPRODUCTIVE SYSTEM

#### Other negative features agreed on by both models are:
- Patient Disposition: Home or Self Care
- DISEASES AND DISORDERS OF THE CIRCULATORY SYSTEM
- INFECTIOUS AND PARASITIC DISEASES, SYSTEMIC OR UNSPECIFIED SITES
- Type of Admission: Trauma

#### Notice that all those features are categorical features. Also, it's worth mentioning that there are no conflicting features where they're positive for linr and negative for ridge or vice versa. 




### Gender difference is as follows:
               linr_coef       ridge_coef
    Male         0.222            0.222
    Female       0.196            0.169

- Coefficients are slightly positive for both male and female, meaning both genders are slightly associated with LOS prediction i.e. gender plays a minor role in LOS prediction. However, male gender is more likely associated with LOS because it demonstrates slightly higher positive coefficients.
- However, this is inconclusive and we still need to investigate permutation importance and tree importances. 




## For experiment 2 coefficients, we have these top and bottom features sorted by linr:

| Feature | linr_coeff | ridge_coeff |
| :--- | :---: | ---: |
| categorical__Type of Admission_Not Available | 2.179 | 2.196 |
| high_cardinality__Permanent Facility Id | 1.129 | 1.129 | 
| categorical__Zip Code_139 | 0.929 | 0.929 | 
| categorical__Zip Code_138 | 0.811 | 0.811 | 
| categorical__Type of Admission_Trauma | 0.624 | 0.623 | 
| ordinal__Age Group | 0.609 | 0.609 | 
| categorical__Type of Admission_Urgent | 0.597 | 0.597 | 
| categorical__Health Service Area_Southern Tier | -0.613 | -0.613 | 
| categorical__Zip Code_145 | -0.834 | -0.834 | 
| numerical__Birth Weight | -1.152 | -1.152 | 
| categorical__Type of Admission_Elective | -1.425 | -1.425 | 
| categorical__Type of Admission_Newborn | -1.716 | -1.715 | 

- Correlation score between linr & ridge in experiment 2 is 0.9999 which indicates near identical coefficients. Again categorical features dominate the seen even in this experiment of only 13 features. No conflicting features exist where a feature is positive for a model and negative for the other model. Also noted is a big gender difference in experiment 2:

                 linr_coef       ridge_coef
      Male         0.545            0.544
      Female      -0.272           -0.273

- Males are associated with LOS and they increase it. Meanwhile, females go in opposite direction and actually decrease it. 








# Decision trees and random forests regressors feature importances

### Retrospective Experiment 1: decision tree models are correlated in their choices of feature importance for purity and homogeneity and decreasing their impurity. Correlation score is 0.898 which indicates very strong correlation. They both use these same features set the most:

| Feature | dt_imp | rf_imp |
| :--- | :---: | ---: |
| numerical__Total Costs | 0.686 | 0.441 |
| categorical__APR MDC Description_MENTAL DISEASES AND DISORDERS | 0.042 | 0.037 | 
| high_cardinality__APR DRG Description | 0.040 | 0.050 | 
| numerical__Total Charges | 0.038 | 0.244 | 
| high_cardinality__Permanent Facility Id | 0.033 | 0.022 | 
| high_cardinality__Operating Certificate Number | 0.027 | 0.027 | 
| categorical__Type of Admission_Elective | 0.011 | 0.010 |

- Some of these features aren't assuring as they indicate overfitting and inability of the model to generalize well. Those features include: facility_id, operating certificate number.
- However, we cannot judge generalization until we first see the performance of our selected model on the testing set and validate it on external data. It's worth mentioning that there are great features to lower impurity such as total_costs, total_charges, mental diseases, and elective visits who actually hold the majority share in impurity reduction.
- We can see that our model of choice the rf relies heavily on financial information for impurity reduction as total costs & charges make up 68.5% of the impurity reduction. This will not be seen next in experiment 2.


### Admission prediction Experiment 2: Correlation score between decision tree and random forest is: 0.927 which indicates very strong correlation. Features for impurity reduction:
| Feature | dt_imp | rf_imp |
| :--- | :---: | ---: |
| high_cardinality__Permanent Facility Id | 0.297 | 0.174 |
| numerical__Birth Weight | 0.283 | 0.268 | 
| ordinal__Age Group | 0.107 | 0.085 | 
| high_cardinality__Facility Name | 0.045 | 0.136 | 
| high_cardinality__Hospital County | 0.043 | 0.039 | 
| high_cardinality__Operating Certificate Number | 0.035 | 0.069 | 
| high_cardinality__Hospital County | 0.043 | 0.039 | 

- A lot of these features also indicate overfitting as they are also specific to each patient and hospital. There are 4 hospital identification features. So, model relies on hospital-specific info. 








# Permutation importances

### Experiment 1: MAE is used to measure performance changes between original validation MAE and mean shuffled MAE. Same with RMSE, original validation RMSE minus mean shuffled RMSE. All models linear regression, ridge, decision trees, random forests, and gradient boosting regressors rely on similar set of features for Minimising average absolute error MAE and Minimising large prediction errors RMSE. These are the permutation importances for MAE and all have negligible std as shown:

| Feature | linr_imp | ridge_imp | dt_imp | rf_imp | hgb_imp | 
| :--- | :---: | :---: | :---: | :---: | ---: |
| Total charges | 0.44 | 0.44 | 0.93 | 1.00 | 0.96 |
| Total costs | 0.87 | 0.87 | 3.09 | 2.59 | 2.24 |
| APR MDC Description | 0.40 | 0.40 | 0.36 | 0.24 | 0.23 |
| Health Service Area | 0.25 | 0.25 | 0.62 | 0.37 | 0.32 |
| Patient Disposition | 0.18 | 0.18 | 0.06 | 0.06 | 0.10 |
| APR DRG Description | 0.13 | 0.13 | 0.20 | 0.15 | 0.15 |
| APR Medical Surgical Description | 0.03 | 0.03 | 0.47 | 0.45 | 0.34 |

- These correlation scores show extreme correlation among models indicating that models use the same features for MAE permutation importance to minimize average absolute error:
- Correlation score between linr & ridge MAE: 0.999
- Correlation score between linr & dt MAE: 0.902
- Correlation score between dt & rf MAE: 0.992
- Correlation score between rf & hgb MAE: 0.998


### Next I show the permutation importances for RMSE:

| Feature | linr_imp | ridge_imp | dt_imp | rf_imp | hgb_imp | 
| :--- | :---: | :---: | :---: | :---: | ---: |
| Total charges | 0.74 | 0.74 | 1.83 | 2.03 | 1.93 |
| Total costs | 1.75 | 1.75 | 6.82 | 5.00 | 4.51 |
| Health Service Area | 0.13 | 0.13 | 1.14 | 0.47 | 0.54 |
| APR MDC Description | 0.227 | 0.227 | 1.08 | 0.68 | 0.68 |
| APR DRG Description | 0.17 | 0.17 | 0.39 | 0.27 | 0.23 |

- Next are correlation scores among models indicating that models use the same features for RMSE permutation importance to minimize large prediction errors:
- Correlation score between linr & ridge RMSE: 0.999
- Correlation score between linr & dt RMSE: 0.964
- Correlation score between dt & rf RMSE: 0.983
- Correlation score between rf & hgb RMSE: 0.998



#### However, there is an agreement between trees feature importance and permutation importance. So, dt and rf tree importances and permutation importances are both positive. 

| Model | Feature | Tree importance | Permutation importance MAE | Permutation importance RMSE |
| :--- | :---: | :---: | :---: | ---: |
| dt | Total Costs | 0.686 | 3.09 | 6.82 |
| dt | Total Charges | 0.038 | 0.93 | 1.83 | 
| dt | APR DRG Description | 0.040 | 0.20 | 0.39 | 
| rf | Total Costs | 0.441 | 2.59 | 5.00 | 
| rf | Total Charges | 0.244 | 1.00 | 2.03 | 
| rf | APR DRG Description | 0.050 | 0.15 | 0.27 | 


#### This means these features contribute a lot in purity of the decision trees and random forests and actually provided higher shuffled MAE & RMSE than the original validation MAE & RMSE. Which means shuffling the feature hurts performance because shuffling harmed these metrics and made them lower. 



## Experiment 2 permutation importance:

### MAE permutation importance

| Feature | linr_imp | ridge_imp | dt_imp | rf_imp | hgb_imp | 
| :--- | :---: | :---: | :---: | :---: | ---: |
| Permanent Facility Id | 0.32 | 0.32 | 0.59 | 0.37 | 0.14 |
| Facility Name | 0.025 | 0.025 | 0.156 | 0.217 | 0.068 |
| Type of Admission | 0.02 | 0.02 | 0.60 | 0.38 | 0.10 |
| Birth Weight | 0.01 | 0.01 | 0.42 | 0.13 | 0.08 |
| Age Group | 0.09 | 0.09 | 0.52 | 0.34 | 0.20 |
| Emergency Department Indicator | -0.01 | -0.01 | 0.31 | 0.17 | 0.03 |
| Operating Certificate Number | -0.01 | -0.01 | 0.26 | 0.18 | 0.02 |

- These correlation score reveal an extreme correlation in MAE permutation importance for experiment 2:
- Corr score between linr & ridge MAE: 0.999
- Corr score between linr & dt MAE: 0.611
- Corr score between dt & rf MAE: 0.920
- Corr score between rf & hgb MAE: 0.839



### RMSE permutation importance


| Feature | linr_imp | ridge_imp | dt_imp | rf_imp | hgb_imp | 
| :--- | :---: | :---: | :---: | :---: | ---: |
| Permanent Facility Id | 0.48 | 0.48 | 0.68 | 0.23 | 0.15 |
| Birth Weight | 0.15 | 0.15 | 0.61 | 0.30 | 0.28 |
| Operating Certificate Number | -0.02 | -0.02 | 0.24 | 0.07 | 0.02 |
| Type of Admission | 0.02 | 0.02 | 0.45 | 0.19 | 0.10 |
| Hospital County | -0.02 | -0.02 | 0.16 | 0.036 | 0.036 |
| Age Group | 0.06 | 0.06 | 0.35 | 0.19 | 0.12 |



- These correlation score reveal an extreme correlation in RMSE permutation importance for experiment 2:
- Corr score between linr & ridge RMSE: 0.999
- Corr score between linr & dt RMSE: 0.783
- Corr score between dt & rf RMSE: 0.952
- Corr score between rf & hgb RMSE: 0.957






# Test set evaluation

### Our model of choice is: random forest regressor for both experiments as mentioned.

### Experiment 1                                                     
| Metric | Validation | Test |                                      
| :--- | :---: | ---: |
| MAE | 1.45 | 1.46 | 
| RMSE | 3.21 | 3.26 | 
| R² | 0.86 | 0.86 | 
| mean_resid | 0.021 | 0.014 |
| med_resid | -0.10 | -0.11 |
| std_resid | 3.21 | 3.26 |
| underpred_% | 43.74 | 43.49 |
| overpred_% | 56.25 | 56.50 |


 ### Experiment 2

| Metric | Validation | Test |                                      
| :--- | :---: | ---: |
| MAE | 4.064 | 4.092 | 
| RMSE | 8.112 | 8.251 | 
| R² | 0.143 | 0.143 | 
| mean_resid | 0.019 | 0.032 |
| med_resid | -1.321 | -1.335 |
| std_resid | 8.112 | 8.251 |
| underpred_% | 30.589 | 30.455 |
| overpred_% | 69.411 | 69.545 |



- Based on the results shown, we can see that testing and validation are pretty similar for both experiments supporting consistency of results and good generalization with unseen patients within the same dataset.
- External validation however is still required before considering clinical deployment.




# Clinical deployment
Choosing the best model depends on clinical engineering judgement and requirements like:
- Accepted error boundary. We need to understand what makes the error boundary intolerable. Our experiment 1 MAE for our selected rf model is 1.45 days i.e. on average only 1.45 days away from actual LOS. RMSE is 3.21 days reflecting slight increase from MAE and slightly more big errors by approx. 1 day.
- The retrospective experiment above demonstrated strong predictive performance when discharge information were available. However, this performance should not be interpreted as achievable at hospital admission. Our experiment 2 admission prediction MAE for rf is 4.06 i.e. on average only 4.06 days away from actual LOS. RMSE is 8.112 reflecting high increase from MAE and more big errors by approx. 4 day.
- These findings reveal the limited predictive information contained in admission features in this dataset and motivate the inclusion of additional clinical predictors, such as vital signs, laboratory results and initial clinical assessments.
- Consequences of overpredictions and underpredictions. So, we need to know total number of under or overpredicted days that can be accommodated especially in such a sensitive case like LOS. Also, we need to know which is worse, Overprediction or underprediction? In our case there are slightly higher overpredictions than underpredictions.
- External validation using patients from other hospitals.
- Clinical deployment also relies on data quality and representativeness, security & trustworthy ML, hospital requirements and more validation procedures.




# Project limitations
- A historical dataset: Hospital Inpatient Discharges (SPARCS De-Identified): 2024 
- Lack of external validation
- Some missingness in lab measurements
- Some feature redundancy
- Possible hospital-specific measurement practices




 # Future improvements
 - Additional clinical predictors for the admission prediction experiment 2
 - Absence of detailed physiological and laboratory predictors.
 - Limited admission-time predictive performance.
 - Failure to outperform the median DummyRegressor in admission-time MAE of all our models.
 - Discharge-related information are unsuitable for prospective admission time prediction.
 - Top-coding of hospital stays at 120 days.
 - Possible dependence on hospital-specific characteristics especially for dt, rf and permutation importance. 
 - More computational power might allow better results
 - More feature engineering and external validation


# Abbreviation guide
| Abbreviation | Guide |
| :--- | ---: |
| linr | Linear Regression | 
| dt | Decision Tree | 
| rf | Random Forest | 
| hgb | Histogram Gradient Boosting |
| imp | tree importances |
| imp_m | mean permutation importance |

