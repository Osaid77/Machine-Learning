# Machine Learning Projects

A collection of healthcare-focused ML projects built while developing strong foundations in Machine Learning engineering. This shows that all my understanding of ML was built on the healthcare industry.

## Projects
### 1. Hospital Readmission prediction
A machine learning model to predict readmission within 30 days after discharge. We use multiple classifiers to predict our target including the dummy classifier. Data is split into 70% training, 15% validation, and 15% for testing and only 1 record per patient is allowed. Class imbalance is spotted as the positive class labels represents only 8.79% of the dataset. [View project](./hospital-readmission-prediction)


### 2. In-hospital Mortality prediction
A machine learning model to Predict in-hospital mortality using clinical information collected within first 24 hours of hospitalization. I use multiple classifiers to predict our target including the dummy classifier. Data is split into 70% training, 15% validation, and 15% for testing and data is already unique i.e. each record represents a different patient because of unique patient_id Class imbalance is spotted as the positive class labels represents only 8.63% of the dataset. [View project](./in-hospital-mortality-prediction)


### 3. Hourly Sepsis prediction
A machine learning model to hourly predict in-hospital sepsis using clinical information collected at every hourly stay in the hospital. I use multiple classifiers to predict our target including the dummy classifier. Data is split into 70% training, 15% validation, and 15% for testing. The project uses longitudinal data where each hour stayed in the hospital is represented in a row i.e. each row represents an hour. For example, a patient who stayed 42 hours in the hospital will have 42 rows, each row is an hour and columns represent clinical information collected in that hour. Patient_ID is the key identifier and it is unique for each patient, no duplictes for it. Class imbalance is spotted as the positive class labels represent 1.79% of the dataset. [View project](./hourly-sepsis-prediction)


### 4. Hospital Length of Stay prediction
A machine learning model to Predict hospital Length of Stay (LOS) using clinical information collected about the patient. It includes two experiments, first is retrospective experiment that includes all the clinical information about the patient by the time of their discharge, I use most features in the dataset in this experiment. Second is an admission experiment to predict LOS by the time of admission only using information available by the time of admission, no other features were used to prevent temporal data leakage. I use multiple regressors to predict our target including the dummy regressor. Data is split into 70% training, 15% validation, and 15% for testing and data is already unique i.e. each record represents a hospital discharge encounter. Repeat patients cannot be ruled out. [View project](./hospital-length-of-stay-prediction)


### 5. Multimodal skin lesion classification
A machine learning multi-class model to Predict skin lesion using clinical information collected about the patient. It includes two experiments, first is a unimodal experiment that includes all the clinical information about the patient, I use all features in the dataset in this experiment. Second is a multimodal experiment to predict skin lesion using all data + images available. I use multiple classifiers to predict our target including the dummy classifier. Data is split into 70% training, 15% validation, and 15% for testing. A patient could have multiple rows/records, that's why I used patient-level stratified splitting to ensure that a patient doesn't get mixed between partitions e.g. a patient with all his/her records must be in training partition not in validation or testing and another patient must only be in validation set, not in training or testing sets. [View project](./multimodal-skin-lesion-classification)







