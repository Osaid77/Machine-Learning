# Project overview

A machine learning multi-class model to Predict skin lesion using clinical information collected about the patient. It includes two experiments, first is a unimodal experiment that includes all the clinical information about the patient, I use all features in the dataset in this experiment. Second is a multimodal experiment to predict skin lesion using all data + images available. I use multiple classifiers to predict our target including the dummy classifier. Data is split into 70% training, 15% validation, and 15% for testing. A patient could have multiple rows/records, that's why I used patient-level stratified splitting to ensure that a patient doesn't get mixed between partitions e.g. a patient with all his/her records must be in training partition not in validation or testing and another patient must only be in validation set, not in training or testing sets.

| Comparison | Experiment 1 | Experiment 2 |
| :--- | :---: | ---: |
| Experiment type | Unimodal | Multimodal |
| Clinical metadata | Included | Included | 
| Images | Excluded | Included | 
| Features | 21 metadata features | 21 metadata features + images | 
| Target | Diagnosis | Diagnosis | 
| Classification | Multiclass (6 classes) | Multiclass (6 classes) | 
| Patient-level splitting | 70/15/15 | Identical partitions | 
| CV | 5-fold StratifiedGroupKFold | 5-fold StratifiedGroupKFold | 
| Primary evaluation metric | Macro F1 | Macro F1 | 
| Objective | Establish metadata-only baseline | Evaluate the additional predictive value of images | 




# Clinical problem & objective

Skin lesions are widely common and dermatology clinics are among the most sought after clinics. I built a model to predict what skin lesion the patient has using a variety of features including categorical, numerical, binary, and ordinal features. And for experiment 2, add images to these features. 



# Dataset description

- Dataset: PAD-UFES-20: a skin lesion dataset composed of patient data and clinical images collected from smartphones
- Instances: 2,298
- A patient could have multiple rows/records
- Total Features in the dataset: 26 including the target and the identifiers
- Examined each of the 26 features based on which ones are appropriate from clinical sense perspective, value counts, missingness percentage, skewness, equality, and correlation. Only kept the most relevant ones for predictions.
- Features used in this project are 21 in total for both experiment 1, including categorical, numerical, binary, and ordinal features. They span demographic, medical history, lesion characteristics, image of the lesion, and Fitzpatrick score.
- For experiment 2, I used the 21 features + 27 image-derived features

| Feature group | Count | Examples |
| :--- | :---: | ---: |
| Categorical | 4 | gender, region |
| Numerical | 3 | age, diameter | 
| Binary | 13 | smoking, drinking, skin_cancer_history, has_piped_water, itch, bleed, hurt | 
| Ordinal | 1 | fitspatrick | 
| Total | 21 |  | 

- The complete list of selected features can be found in model.py.

- The skin lesions are: Basal Cell Carcinoma (BCC), Squamous Cell Carcinoma (SCC), Actinic Keratosis (ACK), Seborrheic Keratosis (SEK), Bowen’s disease (BOD), Melanoma (MEL), and Nevus (NEV). As the Bowen’s disease is considered SCC in situ, it's clustered them together, which results in six skin lesions in the dataset, three skin cancers (BCC, MEL, and SCC) and three skin disease (ACK, NEV, and SEK)

- Target: Diagnosis
- I removed the feature "biopsed" which indicates that the lesion has been biopsied because it introduces temporal data leakage.  


- Citation:
Pacheco, Andre G. C.; Lima, Gustavo R.; Salomão, Amanda S.; Krohling, Breno; Biral, Igor P.; de Angelo, Gabriel G. ; Alves Jr, Fábio  C. R. ; Esgario, José G. M.; Simora, Alana C. ; Castro, Pedro B. C. ; Rodrigues, Felipe B.; Frasson, Patricia H. L. ; Krohling, Renato A.; Knidel, Helder ; Santos, Maria C. S. ; Espírito Santo, Rachel B.; Macedo, Telma L. S. G.; Canuto, Tania R. P. ; de Barros, Luíz F. S. (2020), “PAD-UFES-20: a skin lesion dataset composed of patient data and clinical images collected from smartphones”, Mendeley Data, V1, doi: 10.17632/zr7vgbcyr2.1 


# Data preparation & leakage prevention

- A patient could have multiple rows/records, that's why I used patient-level stratified splitting to ensure that a patient doesn't get mixed between partitions e.g. a patient with all his/her records must be in training partition not in validation or testing and another patient must only be in validation set, not in training or testing sets. 
- Splitting before preprocessing as I do stratification which preserves approximately the same class proportions among training, validation and testing set.
- fitting transformation on training data only
- Separated the preprocessing of each of the feature categories: numerical, categorical, binary, high-cardinality, and ordinal features. Each in its own preprocessing pipeline as shown:

| Feature group | Preprocessing |
| :--- | ---: |
| Categorical | One-hot encoding |
| Numerical | Median imputation, missing indicators & scaling | 
| Binary | Most-frequent imputation & missing indicators | 
| Ordinal | Most-frequent imputation & missing indicators with original ordering preserved | 




# Technologies

- Python
- Numpy
- Pandas
- Scikit-Learn




# Installation & usage
| Step | Instruction |
| :--- | ---: |
| 1 | Download the dataset | 
| 2 | Place metadata.csv inside the project folder | 
| 3 | Install dependencies using pip install numpy pandas scikit-learn Pillow Scikit-image joblib | 
| 4 | Execute the script using Python model.py



# Reproducibility
rnadom_state=42 was implemented across training, validation, and testing splitting. It's also implemented in all models training, hyperparameter tuning and stratification, and permutation importance.



# Machine Learning methodology

- Preprocessing techniques including imputing, scaling and one-hot encoding
- Models: DummyClassifier, Logistic regression, Decision tree, Random forest, and Gradient boosting
- Pipelines and Columntransformers
- Metrics including precision, recall, f1 score, ROC-AUC, and Average precision
- Confusion Matrix
- Classification Report
- Multi-class classification with 6 classes
- Cross validation
- Hyperparamter tuning
- Permutation importance
- Logistic regression coefficients
- Decision tree and Random forests feature importances



# Results Interpretation

## Experiment 1:

- I prioritzed macro F1 for both experiments because I need a stronger accuracy among positive cases and stronger recall
- The best models that combine highest recall, precision, f1, ROC-AUC, AP, and Brier are:


| Model | Prc | Rec | F1 | ROC-AUC | AvgPrc | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| logr | 0.576 | 0.542 | 0.554 | 0.909 | 0.652 | 0.198 |
| rf_b | 0.585 | 0.672 | 0.567 | 0.892 | 0.635 | 0.280 |
| hgb | 0.625 | 0.546 | 0.567 | 0.920 | 0.670 | 0.198 |
| hgb_b | 0.611 | 0.663 | 0.627 | 0.910 | 0.669 | 0.212 |


### The choice here is difficult because there are many good models with tempting high metrics combinations especially for precision but generally the balanced hgb is the most promising, at 0.611 precision, 0.663 recall, 0.627 F1, 0.910 ROC-AUC, 0.669 Average precision, and 0.212 Brier score. 
### It displays the highest F1 score, among all competitor models shown. It's the model of choice as it balances all metrics perfectly.


### Dummy classifier was outperformed by all our models. 

## Confusion matrix for hgb_b:

Rows represent actual diagnoses and columns represent predicted diagnoses.
Bold values indicate correctly classified observations.

| Actual / Predicted | ACK | BCC | MEL | NEV | SCC | SEK |
|--------------------|----:|----:|----:|----:|----:|----:|
| **ACK** | **81** | 11 | 1 | 3 | 9 | 5 |
| **BCC** | 7 | **95** | 6 | 2 | 17 | 0 |
| **MEL** | 2 | 0 | **5** | 0 | 1 | 0 |
| **NEV** | 0 | 1 | 0 | **29** | 0 | 6 |
| **SCC** | 4 | 11 | 3 | 0 | **11** | 0 |
| **SEK** | 5 | 1 | 1 | 4 | 0 | **24** |


## Classification report for hgb_b:


| Diagnosis | Precision | Recall | F1-score | Support |
|-----------|----------:|-------:|---------:|--------:|
| ACK | 0.818 | 0.736 | 0.775 | 110 |
| BCC | 0.798 | 0.748 | 0.772 | 127 |
| MEL | 0.312 | 0.625 | 0.417 | 8 |
| NEV | 0.763 | 0.806 | 0.784 | 36 |
| SCC | 0.289 | 0.379 | 0.328 | 29 |
| SEK | 0.686 | 0.686 | 0.686 | 35 |
| **Accuracy** | — | — | **0.710** | **345** |
| **Macro Average** | **0.611** | **0.663** | **0.627** | **345** |
| **Weighted Average** | **0.736** | **0.710** | **0.720** | **345** |



## Experiment 2:

- Best models are:

| Model | Prc | Rec | F1 | ROC-AUC | AvgPrc | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| logr_b | 0.559 | 0.564 | 0.551 | 0.914 | 0.641 | 0.223 |
| rf_b | 0.590 | 0.663 | 0.582 | 0.897 | 0.627 | 0.265 |
| hgb | 0.636 | 0.485 | 0.499 | 0.909 | 0.644 | 0.235 |
| hgb_b | 0.707 | 0.610 | 0.634 | 0.910 | 0.669 | 0.209 |

- The choice for experiment 2 will also be hgb_b as it displays the best performance combination of metrics. 




# Class balancing Interpretation
- Class balance gives more attention & weight contribution to minority positive class and they generally have higher recall & precision, balanced models tend to perform pretty similar to original models in our project.





# Clinical deployment
Choosing the best model depends on clinical engineering judgement and requirements like:
- External validation using patients from other hospitals.
- Clinical deployment also relies on data quality and representativeness, security & trustworthy ML, hospital requirements and more validation procedures.



# Hyperparamter Tuning
- refit="f1" is selected for refitting.  
- The parameters of our top models that provided best scores are:
- hgb: 'model__max_leaf_nodes': 10, 'model__max_iter': 100, 'model__learning_rate': 0.05. indicating that the lowest balance is the best balance in gradient boosting for our 10 iterations in RandomizedSearchCV.
- rf models all achieved best results at: 'model__n_estimators': 150, 'model__min_samples_leaf': 10, 'model__max_depth': 15. All these represent the middle values.
  
- Most dt models all achieved best results at: 'model__max_depth': 10, 'model__min_samples_leaf': 20. This is the lowest depth and highest samples per leaf in all decision tree models for both metrics indicating that as we go with with high depth, overfitting could happen. Also, preferring mixing low depth with highest samples per leaf to learn more about the data.
  
- All logr models  achieved best results at: 'model__C': 1.0. This is the largest C value implemented and it indicates the lowest regularization implemented showing that all logistic regression models produce best results when regularized the least. But foe experiment 2, C value of 0.1 is the one the achieved best results indicating that highest regularization achieves best results experiment 2.



# logistic regression coef interpretation


### We can see that logistic regression relies on different features for each diagnosis for experiment 1. I will show top features relied on for each dianosis:
- ACK: tertiary__itch, categorical__background_father_UNK, categorical__region_HAND, categorical__region_FOREARM
- BCC: categorical__region_NOSE, tertiary__bleed, tertiary__elevation, categorical__region_FACE
- MEL: tertiary__changed, tertiary__grew, categorical__background_father_SPAIN
- NEV: tertiary__missingindicator_hurt, categorical__region_SCALP, categorical__region_BACK
- SCC: tertiary__itch, categorical__background_father_BRAZIL, binary__smoke
- SEK: binary__has_sewage_system, tertiary__elevation, numerical__age

#### We can see hand and forearm and itchy are more associated with ACK. Face, nose, and bleeding elevated lesions are more likely with BCC. Associated changes and growth are demonstrated with MEL. Scalp & back regions that hurt are NEV. Itchy skin lesion with smoking history is a SCC, and finally elevated lesion with sewage system is a SEK.



### Top 3 most prominent negative features for logr:
- ACK: missingindicator_changed, region_BACK, grew
- BCC: region_FOOT, background_mother_nan, region_THIGH
- MEL: elevation, bleed, itch
- NEV: age, itch, region_NOSE
- SCC: missingindicator_bleed, missingindicator_hurt, region_SCALP
- SEK: region_HAND, changed, background_father_ITALY

#### These are the features that are least associated with their respective diagnoses. 


#### Correlation score between logr and log_b for experiment 1: 
    ACK    0.974586
    BCC    0.969642
    MEL    0.954077
    NEV    0.965630
    SCC    0.964316
    SEK    0.978011

#### This indicates extremely strong correlation between both the original and the balanced version 



### For experiment 2, We can see that logistic regression relies on different features for each diagnosis. I will show top features relied on for each dianosis:

- ACK: tertiary__itch, categorical__region_FOREARM, categorical__region_HAND, categorical__background_father_UNK
- BCC: categorical__region_NOSE, tertiary__bleed, tertiary__elevation, numerical__green_std
- MEL: tertiary__changed, numerical__red_std, tertiary__grew, numerical__glcm_energy
- NEV: categorical__region_BACK, tertiary__missingindicator_hurt, numerical__green_mean, numerical__lbp_7
- SCC: tertiary__itch, categorical__background_father_BRAZIL, binary__smoke, categorical__region_THIGH
- SEK: numerical__age, tertiary__elevation, binary__has_sewage_system, categorical__region_FACE

#### Correlation scores for logr and logr_b are:
    ACK    0.952016
    BCC    0.946371
    MEL    0.982149
    NEV    0.969706
    SCC    0.963449
    SEK    0.973591

#### This also indicates the extreme correlation between them






# Decision trees and random forests feature importances

#### Original and balanced decision tree models are correlated in their choices of feature importance for purity and homogeneity and decreasing their impurity with correlation score of 0.887. They both use these same features set the most:

- `categorical__background_mother_nan`
- `numerical__age`
- `tertiary__itch`
- `tertiary__elevation`


#### Original and balanced random forest models correlation score is 0.820 and they use the following features:

- `tertiary__elevation`
- `numerical__age`
- `numerical__missingindicator_diameter_1`
- `tertiary__itch`

#### Age, itching and lesion elevation all appeared across the 5 most important features across all four models. Interestingly, class balancing substantially increased the importance of reported lesion changes in both decision trees (0.023 to 0.149) and random forests (0.007 to 0.085).



### For experiment 2, Original and balanced decision tree models demonstrate strong agreement in their impurity feature importances, with a correlation score of 0.883. Both models prioritize the following features:

- `categorical__background_mother_nan`
- `numerical__age`
- `tertiary__itch`
- `tertiary__elevation`
- `tertiary__bleed`

#### Original and balanced random forest models demonstrate a similar agreement, with an approximate correlation score of 0.856. Both models assign high importance to the following features:

- `numerical__age`
- `tertiary__elevation`
- `tertiary__itch`
- `categorical__background_mother_nan`
- `tertiary__bleed`

#### Unlike Experiment 1, random forest models also incorporate image-derived colour and texture features into their decision-making, particularly:

- `numerical__hue_std`
- `numerical__lbp_8`
- `numerical__glcm_energy`
- `numerical__red_std`

Clinical metadata remains dominant in both decision tree and random forest models, while image-derived features provide additional predictive information.







# Permutation importances

### F1 Macro is used to measure performance changes between original validation F1 and mean shuffled F1. All models logistic regression, decision trees, random forests, and gradient boosting originals and balanced rely on similar set of features for balancing precision & recall including:

- **Logistic Regression (r = 0.811):** `age`, `itch`, `region`, `elevation`.
- **Decision Tree (r = 0.830):** `background_mother`, `age`, `itch`, `bleed`.
- **Random Forest (r = 0.869):** `age`, `itch`, `region`, `bleed`.
- **Gradient Boosting (r = 0.803):** `age`, `elevation`, `background_mother`, `region`.

#### Age consistently ranked among the five most important features across all eight models. Random forests demonstrated the highest correlation between original and balanced feature importances.

#### For the selected balanced gradient boosting model, age produced the largest mean decrease in macro F1 (0.125), followed by elevation (0.103), maternal background (0.093), itching (0.087), and anatomical region (0.075).






### For experiment 2, Original and balanced models demonstrate varying degrees of agreement in their permutation importances, with the following shared important features:

- **Logistic Regression (r = 0.386):** `age`, `region`, `itch`.
- **Decision Tree (r = 0.912):** `background_mother`, `elevation`, `age`, `itch`, `bleed`.
- **Random Forest (r = 0.711):** `age`, `elevation`, `itch`, `region`.
- **Gradient Boosting (r = 0.643):** `age`, `background_mother`, `glcm_energy`, `diameter_1`, `itch`.

#### Age consistently ranked among the five most important features across all eight models. Decision trees demonstrated the highest correlation between original and balanced feature importances, while logistic regression demonstrated the lowest.

#### For the selected balanced gradient boosting model, age produced the largest mean decrease in macro F1 (0.115), followed by maternal background (0.112), itching (0.086), red channel standard deviation (0.074), and lesion elevation (0.073).

#### Image-derived features contributed to the predictive performance of balanced gradient boosting, particularly red channel standard deviation (0.074), GLCM energy (0.063), value standard deviation (0.054), hue standard deviation (0.043), and saturation standard deviation (0.043).







# Test set evaluation

### Our model of choice for both experiments: balanced gradient boosting.

#### Experiment 1:

| Metric | Validation | Test |
| :--- | :---: | ---: |
| Prc | 0.611 | 0.734 | 
| Rec | 0.663 | 0.761 | 
| F1 | 0.627 | 0.745 | 
| Roc | 0.910 | 0.937 | 
| AP | 0.669 | 0.791 | 
| Brier | 0.212 | 0.176 |


#### Experiment 2:

| Metric | Validation | Test |
| :--- | :---: | ---: |
| Prc | 0.707 | 0.732 | 
| Rec | 0.610 | 0.719 | 
| F1 | 0.634 | 0.722 | 
| Roc | 0.910 | 0.939 | 
| AP | 0.669 | 0.773 | 
| Brier | 0.209 | 0.173 |



- Based on the results shown, we can see that testing has improved substantially from validation and this reflects excellent generalization on unseen data within the same dataset. 
- Discrimination is also stronger, actually, average precision and ROC-AUC have increased in testing set and Brier decreased indicating better probability prediction quality.
- Both experiments are extremely close to each other. We can see that experiment 2 which includes images + metadata has given slightly lower F1 which is our main performance metric. This reflects that adding image features doesn't add performance benefit for our model. 
- External validation however is still required before considering clinical deployment.




# Project limitations
- A historical dataset: PAD-UFES-20: a skin lesion dataset composed of patient data and clinical images collected from smartphones
- Lack of external validation
- Some missingness in the data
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
| imp | tree importances |
| imp_m | mean permutation importance |
| imp_std | standard deviation permutation importance |

