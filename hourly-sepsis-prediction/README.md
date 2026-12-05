# Project overview

A machine learning model to hourly predict in-hospital sepsis using clinical information collected every hourly stay in the hospital. I use multiple classifiers to predict our target including the dummy classifier.
Data is split into 70% training, 15% validation, and 15% for testing. The project uses longitudinal data where each hour stayed in the hospital is represented in a row i.e. each row represents an hour. For example, patient who stayed 42 hours in the hospital will have 42 rows, each row is an hour and columns represent features/clinical information collected in that hour. 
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
| Numerical | 38 | age, creatinine, lactate, haemoglobin, glucose, magnesium | 
| Binary | 3 | gender, Unit1, Unit2. Unit1 is binary identifier for MICU & Unit2 is for SICU | 
| Total | 41 |  | 

- The complete list of selected features can be found in model.py.
- Limitation: There is a very minor redundancy within the selected features. Actually, the only redundancy that exists within features is between "Hour" and "ICULOS" at 0.99 correlation score.
- Target: Sepsis within hospitalization
- Target percentage: 1.79%
- The features "FiO2" included invalid value ranges for approx. 395 records. I replaced these abnormal values with NaN and then filled these NaN values with training-fitted median imputation i.e. used the median value for NaN as there was some skewness spotted and mean was inappropriate to be used
- Citation:
Reyna, Matthew, et al. "Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019" (version 1.0.0). PhysioNet (2019). RRID:SCR_007345. https://doi.org/10.13026/v64v-d857

- Summary

| Dataset characteristic | Value |
| :--- | ---: |
| Hourly observations | 1,552,210 | 
| Unique patients | 40,336 | 
| Positive hourly prevalence | 1.79% | 
| Sepsis positive patient prevalence | 7.26% | 
| Duplicate patients or patient-hour combination | 0 | 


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
random_state=42 was implemented across training, validation, and testing splitting. It's also implemented in all models training, hyperparameter tuning and stratification, and permutation importance.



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
- Hyperparameter tuning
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



# Hyperparameter Tuning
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
| binary__missingindicator_Unit1 | 0.335 | 0.349 |
| binary__missingindicator_Unit2 | 0.335 | 0.349 | 
| numerical__Temp | 0.222 | 0.173 | 
| numerical__HR | 0.218 | 0.237 | 
| numerical__missingindicator_SBP | 0.209 | 0.228 | 
| numerical__missingindicator_Glucose | 0.153 | 0.118 | 
| numerical__missingindicator_Lactate | -0.145 | -0.120 | 
| numerical__missingindicator_FiO2 | -0.202 | -0.257 | 
| numerical__missingindicator_Calcium | -0.206 | -0.180 | 
| numerical__missingindicator_MAP | -0.224 | -0.282 |
| binary__Unit1 | -1.184 | 0.096 |
| binary__Unit2 | -1.897 | -0.597 |

## Top and bottom features sorted by logr_b:

| Feature | logr_coeff | logr_b_coeff |
| :--- | :---: | ---: |
| binary__missingindicator_Unit1 | 0.335 | 0.349 |
| binary__missingindicator_Unit2 | 0.335 | 0.349 | 
| numerical__HR | 0.218 | 0.237 | 
| numerical__missingindicator_SBP | 0.209 | 0.228 | 
| numerical__Hour | 0.145 | 0.216 | 
| numerical__missingindicator_PaCO2 | 0.055 | 0.206 | 
| numerical__missingindicator_Hgb | 0.110 | 0.205 | 
| numerical__missingindicator_EtCO2 | -0.124 | -0.164 | 
| numerical__missingindicator_Calcium | -0.206 | -0.180 | 
| numerical__missingindicator_BaseExcess | -0.104 | -0.189 | 
| numerical__missingindicator_FiO2 | -0.202 | -0.257 | 
| numerical__missingindicator_MAP | -0.224 | -0.282 |
| binary__Unit2 | -1.897 | -0.597 |


### Among all 41 features including labs, vitals, demographics and others, the missing indicators features in general share the highest percentage in logistic regression ranking. Missing indicator features are inconclusive in nature, that's why we will do an ablation study where we remove the indicators by removing the clause: ***add_indicator=True*** from the numerical and the binary pipelines. 

### Generally, there is a relatively strong correlation between the original and the balanced logr with a correlation score of 0.663 which is relatively strong correlation.

### logr top positive features in order are:

- missingindicator_Unit1: Unit 1 represents MICU
- missingindicator_Unit2: Unit 2 represents SICU
- numerical__Temp
- numerical__HR
- numerical__missingindicator_SBP
- numerical__missingindicator_Glucose
- It means they're associated with our target class of sepsis the most holding other features constant. As these features exist, so is the chance of sepsis. The higher the number is, the more association with sepsis. The lower the number is, the lower the association. 

  
### logr top negative features in order are:

- binary__Unit2: SICU
- binary__Unit1: MICU
- numerical__missingindicator_MAP
- numerical__missingindicator_Calcium
- numerical__missingindicator_FiO2
- Meaning they're the least associated with our target class of sepsis holding other features contant. The more negative the number is, the less the association with sepsis. The less negative the number is, the less is the association. 

#### logr_b top positive features are binary__missingindicator_Unit1, binary__missingindicator_Unit2, numerical__HR, numerical__missingindicator_SBP, and numerical__Hour. 
#### logr_b top negative features are binary__Unit2, numerical__missingindicator_MAP, numerical__missingindicator_FiO2, numerical__missingindicator_BaseExcess, and numerical__missingindicator_Calcium. 
  
## Although both models share an extreme correlation in positive and negative features. However, they disagree on some features such as:

| Feature | logr_coeff | logr_b_coeff |
| :--- | :---: | ---: |
| numerical__Magnesium | 0.023 | -0.011 |
| numerical__missingindicator_TroponinI | 0.010 | -0.031 | 
| numerical__Chloride | 0.002 | -0.006 | 
| numerical__Alkalinephos | 0.000 | -0.025 | 
| numerical__Bilirubin_total | -0.000499 | 0.024440 | 
| numerical__Lactate | -0.012904 | 0.006428 | 
| numerical__missingindicator_Bilirubin_total | -0.022775 | 0.053526 | 
| binary__Unit1 | -1.184011 | 0.095675 | 


### Some of the most prominent positive features for logr and negative for logr_b are:
- numerical__Magnesium
- numerical__missingindicator_TroponinI
- numerical__Chloride
- numerical__Alkalinephos
- Those features are more likely associated with sepsis for original logr but NOT associated with sepsis in balanced logr. However, small sign changes close to zero may not be practically meaningful.


### Some of the most prominent negative features for logr and positive for logr_b are:
- binary__Unit1
- numerical__missingindicator_Bilirubin_total
- numerical__Lactate
- numerical__Bilirubin_total
- Those features are more likely associated with sepsis for balanced logr but NOT associated with sepsis in original logr. However, small sign changes close to zero may not be practically meaningful.


### missing indicators of unit 1 and 2, heart rate, temperature, SBP, glucose, PaCO2, and Hgb are the top highest positive features for both logr and logr_b indicating that these conditions are associated with our target class the most, as they exist, so is the chance of sepsis does.


### Other features agreed on the most by the balanced and original models that also contribute to our positive target class are: 
- missingindicator_Creatinine
- numerical__WBC
- numerical__FiO2
- numerical__missingindicator_Glucose
- numerical__Creatinine
- numerical__BUN
- numerical__missingindicator_Potassium
- numerical__missingindicator_Temp

#### The presence of any of these reflects the most association with sepsis.


### On the other hand, the most negative features agreed on by both original and balanced logr are:
- numerical__missingindicator_MAP
- numerical__missingindicator_Calcium
- numerical__missingindicator_FiO2
- numerical__missingindicator_HCO3
- numerical__missingindicator_PTT
- numerical__Calcium
- numerical__missingindicator_Lactate

#### These features are the least associated with in-hospital sepsis. 


## Now, let's take a look at the ablation study after removing missing indicators, this would be a more revealing part of logistic regression feature contribution:

## Top and bottom features sorted by logr:

| Feature | logr_coeff | logr_b_coeff |
| :--- | :---: | ---: |
| numerical__Temp | 0.263 | 0.187 |
| numerical__HR | 0.244 | 0.245 | 
| numerical__ICULOS | 0.190 | 0.219 | 
| numerical__FiO2 | 0.188 | 0.210 | 
| numerical__Hour | 0.165 | 0.241 | 
| numerical__BUN | 0.109 | 0.148 | 
| numerical__DBP | -0.044 | -0.026 | 
| numerical__Calcium | -0.073 | -0.085 | 
| numerical__MAP | -0.122 | -0.121 |
| binary__Unit1 | -1.317 | -0.005 |
| binary__Unit2 | -1.541 | -0.255 |


## Top and bottom features sorted by logr_b:

| Feature | logr_coeff | logr_b_coeff |
| :--- | :---: | ---: |
| numerical__HR | 0.244 | 0.245 | 
| numerical__Hour | 0.165 | 0.241 | 
| numerical__ICULOS | 0.190 | 0.219 | 
| numerical__FiO2 | 0.188 | 0.210 | 
| numerical__Temp | 0.263 | 0.187 |
| numerical__BUN | 0.109 | 0.148 | 
| numerical__HospAdmTime | -0.042 | -0.078 | 
| numerical__Potassium | -0.044 | -0.082 |
| numerical__Calcium | -0.073 | -0.085 | 
| numerical__MAP | -0.122 | -0.121 |
| binary__Unit2 | -1.541 | -0.255 |

### These values are more revealing than the missing indicators ablation study that wasn't revealing as much as here. However, the features that are more associated with sepsis according to logistic regression are Temp, Hour, ICU length of stay, FiO2, Heart rate, and BUN. The features that are the least associated with sepsis are Unit1 and Unit2 representing MICU and SICU respectively, MAP, Calcium, Potassium, and hospital admission time. 
### Correlation between original and balanced logistic regression in this ablation study is 0.574 which relatively strong correlation. 




# Decision trees and random forests feature importances

#### Original and balanced decision tree models are correlated in their choices of feature importance for purity and homogeneity and decreasing their impurity. They have a correlation score of 0.93 which indicates very strong correlation and they both use these same features set the most:
- numerical__ICULOS
- numerical__Temp
- numerical__WBC
- numerical__Phosphate
- numerical__HospAdmTime
- numerical__Creatinine
- numerical__pH
- numerical__Age
- numerical__Platelets
- numerical__Alkalinephos
- numerical__Lactate
#### When looking at full tree_importances.csv, we can notice that missing indicators are very rarely used by decision trees to decrease impurity unlike the case with logistic regression coefficients. 


#### Original and balanced random forest models are correlated in their choices of feature importance for purity and homogeneity and decreasing their impurity. They have a correlation score of 0.95 which indicates very strong correlation and they both use these same features set the most and like the decision trees:
- numerical__ICULOS
- numerical__Hour
- numerical__Temp
- numerical__WBC
- numerical__HospAdmTime
- numerical__Platelets
- numerical__Hct
- numerical__HR
- numerical__BUN
- numerical__Creatinine
- numerical__Lactate
- numerical__Glucose
- numerical__Hgb
#### We can also notice that missing indicators are rarely used by random forests to decrease impurity just like with the decision trees, unlike the case with logistic regression coefficients. 



#### We can see how the original & balanced dt, original & balanced rf models rely on ICU length of stay the most for purity. Also, original and balanced rf rely on many features to decrease impurity including: Temp, WBC, Platelets, Hct and heart rate.  

| Model | Feature | Tree importance |
| :--- | :---: | ---: |
| dt | numerical__ICULOS | 0.272 |
| dt_b | numerical__ICULOS | 0.582 |
| rf | numerical__ICULOS | 0.152 |
| rf_b | numerical__ICULOS | 0.155 |
| dt | numerical__Temp | 0.055 |
| dt_b | numerical__Temp | 0.133 |
| rf | numerical__Temp | 0.052 |
| rf_b | numerical__Temp | 0.054 |
| dt | numerical__WBC | 0.038 |
| dt_b | numerical__WBC | 0.003 |
| rf | numerical__WBC | 0.033 |
| rf_b | numerical__WBC | 0.021 |




# Permutation importances

## Used both ROC-AUC and Average Precision for permutation importance scoring. ROC-AUC to measure feature contribution to overall discrimination, average precision to measure feature contribution to precision-recall ranking performance. Both of which are necessary for sepsis prediction in a severely imbalanced dataset like ours.

### ROC-AUC is used to measure performance changes between original validation ROC-AUC and mean shuffled ROC-AUC. All models logistic regression, decision trees, random forests, and gradient boosting originals and balanced rely on similar set of features for ranking positive from negative classes & overall discrimination including:
- logr + logr_b: Unit2 - Unit1 - HR - MAP - FiO2 - ICULOS - Calcium - WBC - Hgb - Phosphate & TroponinI especially play a major role in logr_b
- dt + dt_b: Temp - MAP - AST - FiO2 - Alkalinephos - Hgb - Platelets - Unit1 - Gender - PaCo2 is especially important for balanced dt
- rf + rf_b: Temp - FiO2 - Magnesium - Gender - Glucose & Potassium are especially relevant for balanced rf
- hgb + hgb_b: Temp - BaseExcess - pH - PaCO2 - SaO2 - Magnesium - Potassium - Fibrinogen - Chloride

- hgb_b is our model of choice and it uses pH, Chloride, Phosphate, Bilirubin, PaCO2, SaO2 and BaseExcess the most for permutation importance. They're more important than any other individual feature. 


#### However, there is an agreement between trees feature importance and permutation importance. So, original & balanced dt tree importances and permutation importances are both positive. 

| Model | Feature | Tree importance | Permutation importance |
| :--- | :---: | :---: | ---: |
| dt | MAP | 0.016 | 2.70 |
| dt | AST | 0.011 | 4.01 |
| dt | Hgb | 0.013 | 2.60 |
| dt | Platelets | 0.027 | 9.82 |
| dt | Gender | 0.002 | 8.64 |
| dt | Unit1 | 0.002 | 1.92 |
| rf | Magnesium | 0.012 | 7.14 |
| rf | Gender | 0.002 | 3.39 |
| rf | ICULOS | 0.015 | 0.022 |
| rf | Temp | 0.051 | 0.018 |


#### This means these features contribute in purity of the decision trees and random forests and actually provided lower shuffled ROC-AUC than the original validation ROC-AUC. Which means shuffling the feature hurts performance because shuffling harmed ROC-AUC and made it lower. 



### Average precision was also used to measure performance changes between original validation AP and mean shuffled AP. All models logistic regression, decision trees, random forests, and gradient boosting originals and balanced rely on similar set of features to asses precision-recall ranking performance, including:
- logr + logr_b: SaO2 - Unit1 - Unit2 - Temp - Hour - SBP - MAP - BaseExcess - FiO2 - Calcium - ICULOS - Platelets & Bilirubin total are relied on the most for the balanced logr. 
- dt + dt_b: Magnesium - Gender - Temp - FiO2 - ICULOS - Hour - Alkalinephosph - WBC - PTT, Platelets, PaCO2 & SaO2 are relied on the most by balanced dt
- rf + rf_b: Temp - Phosphate - ICULOS - Hour - PTT is important for balanced rf
- hgb + hgb_b: Temp - BUN - Unit2 - Heart rate - Hour - MAP - SBP - FiO2 - ICULOS - Bilirubin_total, TroponinI, Unit2 are relied on the most by balanced hgb

- hgb_b is our model of choice and it uses Bilirubin_total, TroponinI and Unit2, Temp, SBP and MAP the most for permutation importance. They're more important than any other individual feature.




### There is generally a strong correlation in permutation importance between models as demonstrated:

| Model | Correlation score of ROC-AUC |
| :--- | ---: |
| logr & logr_b | 0.53 |
| dt & dt_b | 0.97 |
| rf & rf_b | 0.95 |
| hgb & hgb_b | 0.99 |
| dt & rf | 0.88 |
| rf & hgb | 0.81 |

| Model | Correlation score of Avg Prec |
| :--- | ---: |
| logr & logr_b | 0.34 |
| dt & dt_b | 0.95 |
| rf & rf_b | 0.89 |
| hgb & hgb_b | 0.97 |
| dt & rf | 0.87 |
| rf & hgb | 0.87 |

| Model | Correlation score ROC-AUC vs Avg Prec |
| :--- | ---: |
| logr | 0.93 |
| dt | 0.88 |
| rf | 0.86 |
| hgb | 0.92 |






# Test set evaluation

### Our model of choice is: balanced gradient boosting at threshold 0.20 i.e. hgb_b 0.20.

| Metric | Validation | Test |
| :--- | :---: | ---: |
| Acc | 0.30 | 0.28 |
| Prc | 0.0246 | 0.024 | 
| Rec | 0.96 | 0.96 | 
| F1 | 0.04 | 0.04 | 
| Spc | 0.28 | 0.26 | 
| Roc | 0.82 | 0.81 | 
| AP | 0.10 | 0.10 | 
| Brier | 0.15 | 0.16 |
| TP | 4057 | 4053 |
| FP | 160867 | 168069 |
| TN | 65685 | 61515 |
| FN | 129 | 132 |



- Based on the results shown, we can see that testing and validation are pretty similar and there's a neglible worsening on the testing set supporting consistency of results and good generalization with unseen patients within the same dataset. Discrimination also remains strong. However, the model is still unsuitable for clinical deployment without refinement
- External validation is also still required before considering clinical deployment.




# Project limitations
- Low precision and high FP alerts
- Imbalanced dataset with the positive class representing only 1.79% of the entire dataset
- A historical dataset: Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019
- Lack of external validation
- Strong reliance on missing indicators before removing them for logistic regression
- Some missingness in lab measurements even after forward filling
- Very slight feature redundancy between "HOUR" and "ICULOS"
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

