# Machine Learning Projects

A collection of healthcare-focused ML projects built while developing strong foundations in Machine Learning engineering. This shows that all my understanding of ML was built on the healthcare industry.

## Projects
### 1. Hospital Readmission prediction
A machine learning model to predict readmission within 30 days after discharge. We use multiple classifiers to predict our target including the dummy classifier. Data is split into 70% training, 15% validation, and 15% for testing and only 1 record per patient is allowed. Class imbalance is spotted as the positive class labels represents only 8.79% of the dataset. [View project](./hospital-readmission-prediction)


### 2. In-hospital Mortality prediction
A machine learning model to Predict in-hospital mortality using clinical information collected within first 24 hours of hospitalization. I use multiple classifiers to predict our target including the dummy classifier. Data is split into 70% training, 15% validation, and 15% for testing and data is already unique i.e. each record represents a different patient because of unique patient_id Class imbalance is spotted as the positive class labels represents only 8.63% of the dataset. [View project](./in-hospital-mortality-prediction)


### 3. Hourly Sepsis prediction
A machine learning model to hourly predict in-hospital sepsis using clinical information collected every hourly stay in the hospital. I use multiple classifiers to predict our target including the dummy classifier. Data is split into 70% training, 15% validation, and 15% for testing. The project uses longitudinal data where each hour stayed in the hospital is represented in a row i.e. each row represents an hour. For example, a patient who stayed 42 hours in the hospital will have 42 rows, each row is an hour and columns represent clinical information collected in that hour. Patient_ID is the key identifier and it is unique for each patient, no duplictes for it. Class imbalance is spotted as the positive class labels represent approx. 1.80% of the dataset. [View project](./hourly-sepsis-prediction)


