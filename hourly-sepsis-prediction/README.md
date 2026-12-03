# Project overview

A machine learning model to hourly predict in-hospital sepsis using clinical information collected every hourly stay in the hospital. I use multiple classifiers to predict our target including the dummy classifier.
Data is split into 70% training, 15% validation, and 15% for testing. The project uses longitudinal data where each hour stayed in the hospital is represented in a row i.e. each row represents an hour. For example, patient who stayed 42 hours in the hospital will have 42 rows, each row is an hour and columns represent clinical information collected in that hour. 
Patient_ID is the key identifier and it is unique for each patient, no duplictes for it. 
Class imbalance is spotted as the positive class labels represent approx. 1.79% of the dataset.


# Clinical problem & objective

Sepsis is a major issue that could happen after being hospitalized for certain amount of time. I built a model to predict whether a patient will experience in-hospital sepsis using a variety of features including numerical and categorical features.



# Dataset description

- Dataset: Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019
- Instances: 1,552,210
- Each row represents an hour in hospital stay for 40,336 unique Patient_ID 
- Total Features in the dataset: 44 including the target and the identifiers
- Examined each of the 44 features based on which ones are appropriate from clinical sense perspective, value counts, missingness percentage, skewness, equality, and correlation. Only kept the most relevant ones for predictions. 
- Features used in this project are 41 in total including numerical and binary features. They span demographic, vitals, lab, and electrolyte values.

| Feature group | Count | Examples |
| :--- | :---: | ---: |
| Numerical | 38 | age, creatinine, lactate, haemoglobin, glucose, sodium, magnesium | 
| Binary | 3 | gender, Unit1, Unit2. Unit1 is binary identifier for MICU & Unit2 is for SICU | 
| Total | 41 |  | 

- The complete list of selected features can be found in model.py.
- Limitation: There is a very minor redundancy within the selected features e.g. "Hour" & "ICULOS" but generally there's low correlation between them i.e. in the ranges of 0.30 - 0.60
- Target: Sepsis within hospitalization
- Target percentage: 1.79%
- The features "FiO2" included invalid value ranges for approx. 10000 records. I replaced these abnormal values with NaN and then filled these NaN values with training-fitted median imputation i.e. used the median value for NaN as there was some skewness spotted and mean was inappropriate to be used
- Citation:
Reyna, Matthew, et al. "Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019" (version 1.0.0). PhysioNet (2019). RRID:SCR_007345. https://doi.org/10.13026/v64v-d857 

# Data preparation & leakage prevention

#### As mentioned earlier, this is a longitudinal dataset ML project where each record represents an hour in the hospital length of stay of the patient. It involves slightly different processes in its implementation from regular static tabular ML and multimodal ML.

- Longitudinal ML process: First step was identifying the features as discussed earlier. Then, I implemented chronological preparation by "Patient_ID" and "Hour" features ascending so now each patient records are arranged in order of first hour stayed to last hour stayed in the hospital per patient. After that, I implemented ffill() that does forward filling of empty hours with the measured value of the feature.
- No duplicates of "Patient_ID" and "Hour" exist in the data 
- Splitting before preprocessing as I do stratification which preserves approximately the same class proportions among training, validation and testing set. So, the positive class becomes 1.79% among all sets.
- fitting transformation on training data only
- Separated the preprocessing of each of the feature categories: numerical and binary features. Each in its own preprocessing pipeline as shown:

| Feature group | Preprocessing |
| :--- | ---: |
| Numerical | Median imputation, missing indicators & scaling | 
| Binary | Most-frequent imputation & missing indicators | 




# Technologies

- Python
- Numpy
- Pandas
- Scikit-Learn




# Installation & usage
| Step | Instruction |
| :--- | ---: |
| 1 | Download the dataset | 
| 2 | Place Dataset.csv inside the project folder | 
| 3 | Install dependencies using pip install numpy pandas scikit-learn joblib | 
| 4 | Execute the script using Python model.py



# Reproducibility
rnadom_state=42 was implemented across training, validation, and testing splitting. It's also implemented in all models training, hyperparameter tuning and stratification, and permutation importance.



# Machine Learning methodology

- Preprocessing techniques including imputing and scaling
- Patient-level stratification
- StratifiedGroupKFold
- Temporal leakage prevention
- Models: DummyClassifier, Logistic regression, Decision tree, Random forest, and Gradient boosting
- Hourly risk prediction
- Pipelines and Columntransformers
- Metrics including precision, recall, f1 score, ROC-AUC, and Average precision
- Confusion Matrix
- Dealing with an imbalanced dataset
- Calibration
- Cross validation
- Hyperparamter tuning
- Dual-metric permutation importance
- Logistic regression coefficients
- Decision tree and Random forests feature importances



# Results Interpretation

- I prioritzed recall due to the sensitivity of missing TP alerts as this is a sepsis prediction so we should prioritize not missing TP cases and minimize FN even in the expense of having excessive alerts.
- The best models that combine highest recall, precision, specificity, f1, ROC-AUC, AP, and lowest Brier are:


| Model | Thresh | Prc | Rec | F1 | Spec | ROC-AUC | AvgPrc | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| hgb | 0.01 | 0.03 | 0.88 | 0.06 | 0.53 | 0.81 | 0.11 | 0.01 |
| hgb_b | 0.10 | 0.01 | 0.99 | 0.03 | 0.05 | 0.82 | 0.10 | 0.15 |
| hgb_b | 0.20 | 0.02 | 0.96 | 0.04 | 0.28 | 0.82 | 0.10 | 0.15 |
| hgb_b | 0.30 | 0.03 | 0.90 | 0.06 | 0.49 | 0.82 | 0.10 | 0.15 |
| rf_b | 0.20 | 0.02 | 0.98 | 0.04 | 0.18 | 0.81 | 0.09 | 0.13 |
| rf_b | 0.30 | 0.03 | 0.91 | 0.06 | 0.49 | 0.81 | 0.09 | 0.13 |
| rf | 0.01 | 0.03 | 0.90 | 0.06 | 0.49 | 0.81 | 0.10 | 0.01 |


### Overall results are justified for our severe class imbalance of 1.79% of positive class prevalence and each row of the 1,552,210 representing an hour of patient stay which is the longitudinal nature of this ML project.

### Highest ROC-AUC and Avg Precision scores are demonstrated with random forests and gradient boosting models that's why I focused on them the most in my chosen model list.

### The choice here is difficult because there are many good models with tempting high recall values but generally the balanced hgb at threshold 0.20 is the most promising, at 0.96 recall, 0.0246 precision, 0.04 F1, 0.28 specificity, 0.82 ROC-AUC, 0.10 Average precision, and 0.15 Brier score. However, this 96% recall reflects positive hourly observations not necessarily 96% of patients who developed sepsis. 

### It displays the best balance of high recall, F1, ROC-AUC, Average prec, and specificity, and low Brier score among all competitor models shown. It's the model of choice as it balances all metrics the most.

### Other competitor options we might consider if we care about positive alerts quality being TP and could tolerate lower recall are: 
| Model | Thresh | Prc | Rec | F1 | Spec | ROC-AUC | AvgPrc | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| hgb | 0.05 | 0.11 | 0.39 | 0.17 | 0.94 | 0.81 | 0.11 | 0.01 |
| hgb | 0.10 | 0.15 | 0.25 | 0.19 | 0.97 | 0.81 | 0.11 | 0.01 |



### All models however display good discrimination at ROC-AUC 0.81-0.82 for most models. 

### Dummy classifier was outperformed by all our models. Even though it displayed accuracy of 0.98 which is one of the highest accuracies among all models, it showed 0 recall and precision with 0.50 ROC-AUC which is also the lowest. That's why accuracy alone is misleading when interpreted alone. 




## Threshold Interpretation
- Best performance in general is distributed among all thresholds across all models especially our selected shortlisted models. There are no particular thresholds that outperformed others.
- 0.10 threshold in particular shows the highest recall among other thresholds within same model e.g. hgb threshold 0.10 has higher recall than hgb thresholds 0.20, 0.30, and 0.50.
- In general, as the threshold decreases, recall increases, precision decreases, and specificity decreases. This applies to most if not all models. 
- Generally, balanced models achieved their best results with middle thresholds of 0.20 and 0.30. Meanwhile, original models achieved their best results at the low thresholds of 0.01, 0.05 and 0.10. Highest threshold of 0.50 shows lowest performance among all thresholds. 



## Class balancing Interpretation
- Class balance gives more attention & weight contribution to minority positive class which only represents 1.79% in our dataset. In general, balanced models tend to perform much better than original models in our project. Balanced models however tend to produce significantly higher recall but in the expense of lower precision & specificity for the same threshold. 




## Calibration interpretation
- Calibration generally produces lower Brier scores for calibrated models meaning it improves probability quality which is a good sign of making better calibration but on the expense of worsening some other metrics especially for our selected models.
- Calibration changes some other metrics like precision and recall sometimes it improves or worsens one of them them or both for the same model. Calibration shows significantly different performance across models.
- Our selected models of choice above produce better balance of metrics without calibration. Recall is the most important metric in our case and calibration lowers it for most models.
- It doesn't generally add benefit to our model of choice: hgb_b at thre 0.20.




# Clinical deployment
Choosing the best model depends on clinical engineering judgement and requirements like:
- highest accepted Positive alerts number that combines TP and FP, we need to understand what makes an alert fatigue from excessive FP alerts.
- Consequences of missing TP cases i.e. higher FN cases. So, we need to know total number of missed positive cases that can be accommodated especially in such a sensitive case like sepsis.
- External validation using patients from other hospitals.
- Clinical deployment also relies on data quality and representativeness, security & trustworthy ML, hospital requirements and more validation procedures.



# Hyperparamter Tuning
### refit="ap" average precision is selected for refitting. The parameters of our top models that provided best scores are:
- hgb models all performed best at: 'model__max_leaf_nodes': 10, 'model__max_iter': 100, 'model__learning_rate': 0.05. indicating that the lowest balance is the best balance in gradient boosting for our 8 iterations in RandomizedSearchCV.
- rf models all achieved best results at: 'model__n_estimators': 150, 'model__min_samples_leaf': 20, 'model__max_depth': 10. All these represent the middle values. This indicates the slight increase of trees and the more depth in rf with a little higher minimum samples per leaf, the more accurate results will be produced.
- Regarding Original dt: 'model__max_depth': 10, 'model__min_samples_leaf': 15. Original models performed best at the middle balance of dt hyperparameters 
- Regarding Balanced dt: 'model__max_depth': 5, 'model__min_samples_leaf': 20. Balanced models performed best at the lowest balance of dt hyperparameters
- This indicates that as we go with with high depth for dt, overfitting could happen. Also, preferring mixing low depth with higher samples per leaf to learn more about the data.
- Original logr best C: 'model__C': 0.1. This is the smallest C value implemented and it indicates the highest regularization implemented showing that original logistic regression models produce best results when regularized more.
- Balanced logr best C: 'model__C': 0.5. This indicates that balanced logistic regression models produce best results at middle regularization. 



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

