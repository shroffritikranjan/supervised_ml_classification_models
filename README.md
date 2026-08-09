## Customer Churn Prediction: A Classification Approach

### Project Overview
This notebook focuses on building classification models to predict whether a customer will churn (exit) or stay (non-exited) from a bank. The goal is to identify factors contributing to customer churn and evaluate the performance of various machine learning models in predicting this outcome.

### Problem Description
The core problem is to predict customer churn based on various attributes such as age, account balance, credit score, gender, and geographical location. This is a binary classification task where the target variable `Exited` is 1 for churned customers and 0 for retained customers.

### Data Source
The dataset used for this analysis is `Churn_Modelling.csv`. It contains 10,000 customer records with 14 features.

### Exploratory Data Analysis (EDA) Summary
The EDA phase involved several steps to understand the data:

*   **Data Loading and Initial Inspection:** The dataset was loaded, and the first few rows were inspected using `df1.head()`.
*   **Categorical Feature Encoding:**
    *   `Geography` (France, Germany, Spain) and `Gender` (Male, Female) were mapped to numerical values.
*   **Missing Values:** Checked for missing values using `df1.isna().sum()`, and no missing values were found.
*   **Feature Engineering:** The `Surname` column was dropped as it's not relevant for prediction. A `CreditScoreGroup` feature was created by binning `CreditScore` into 'Low', 'Medium', and 'High' categories, then one-hot encoded.
*   **Target Variable Distribution:** The target variable `Exited` showed a significant class imbalance (approximately 80% retained, 20% churned).
*   **Visualizations:**
    *   Pie charts were used to visualize the distribution of churned vs. retained customers, both overall and specifically for active members.
    *   Box plots for numerical features (`Age`, `Tenure`, `EstimatedSalary`, `CreditScore`, `Balance`) were generated to observe their distributions and potential outliers.
    *   Count plots were used for categorical features (`Geography`, `Gender`, `HasCrCard`, `IsActiveMember`).
    *   Box plots comparing numerical features against the `Exited` variable were crucial for identifying potential predictors:
        *   `Age` and `Balance` showed noticeable differences between churned and non-churned groups.
        *   `CreditScore` and `EstimatedSalary` appeared less impactful.
        *   `Tenure` suggested shorter-tenured customers might be slightly more prone to churn.
*   **Correlation Analysis:** A correlation matrix was computed to understand the relationship between features and the target variable `Exited`. Features like `Age` and `Balance` showed a positive correlation with `Exited`, while `Gender` and `IsActiveMember` showed a negative correlation.

### Model Implementation

#### 1. Logistic Regression (Without SMOTE)
*   **Features:** `CreditScore`, `Gender`, `Age`, `Balance`, `IsActiveMember` were selected for the initial model.
*   **Data Splitting:** The dataset was split into training (80%) and testing (20%) sets.
*   **Model Training and Evaluation:** A Logistic Regression model was trained and evaluated using accuracy, confusion matrix, and classification report.
*   **Results:** The model achieved an accuracy of ~81.35%. However, due to class imbalance, the recall for the churned class (Class 1) was very low (17%), indicating that the model struggled to correctly identify churned customers.

#### 2. Logistic Regression (With SMOTE Sampling)
*   **Addressing Imbalance:** To mitigate the class imbalance, SMOTE (Synthetic Minority Over-sampling Technique) was applied to the training data.
*   **Data Splitting:** Data was split into training (70%) and testing (30%) sets.
*   **Model Training and Evaluation:** A Logistic Regression model was trained on the SMOTE-resampled training data and evaluated.
*   **Results:** The accuracy slightly decreased to ~71.7%. The recall for the churned class improved to 62%, but precision for this class remained low at 37%, leading to a higher number of false positives. This highlights the trade-off in balancing recall and precision when dealing with imbalanced datasets.

#### 3. Ensemble Models (Without SMOTE)
Several ensemble models were implemented to compare their performance:

*   **Models Trained:**
    *   Bagging Classifier
    *   XGBoost Classifier
    *   AdaBoost Classifier
    *   Random Forest Classifier
*   **Features:** Same features as the initial Logistic Regression model.
*   **Data Splitting:** Data split into training (80%) and testing (20%) sets.
*   **Evaluation:** Each model was evaluated using accuracy, confusion matrix, and classification report.

### Model Evaluation and Interpretation (Ensemble Models)

*   **Bagging Model:**
    *   Accuracy: 82%
    *   Recall (Class 1): 0.36
    *   Struggled with churn prediction (low recall and precision for Class 1).
*   **XGBoost Model:**
    *   Accuracy: 82%
    *   Recall (Class 1): 0.35
    *   Similar to Bagging, poor churn prediction.
*   **AdaBoost Model:**
    *   Accuracy: 83% (highest among ensembles)
    *   Recall (Class 1): 0.34
    *   Better precision (0.65) for churn, but recall remained low.
*   **Random Forest Model:**
    *   Accuracy: 82%
    *   Recall (Class 1): 0.35
    *   Similar performance to Bagging and XGBoost.

**Overall Conclusion for Ensemble Models:** All ensemble models, despite achieving reasonable overall accuracy (around 82-83%), continued to suffer from the class imbalance, exhibiting low recall for the churned customer class. AdaBoost showed slightly better precision for the minority class, but none of the models effectively captured the churn instances without generating a high number of false negatives.

### Business Implications
The models, especially the initial Logistic Regression and the ensemble models without specific handling for imbalance, are likely to miss many actual churn events. This could lead to:

*   **Lost Revenue:** Inability to proactively retain customers who are likely to churn.
*   **Customer Dissatisfaction:** Lack of targeted interventions for at-risk customers.

Even with SMOTE, while recall improved, the precision suffered, leading to more false positives, which could result in wasted retention efforts on customers who wouldn't have churned anyway.

### Improvement Recommendations

*   **Advanced Sampling Techniques:** Explore more sophisticated oversampling (e.g., Borderline-SMOTE, ADASYN) or undersampling techniques, or a combination of both.
*   **Hyperparameter Tuning:** Systematically tune the hyperparameters of each model (e.g., using GridSearchCV or RandomizedSearchCV) to optimize performance, especially for the minority class.
*   **Alternative Models:** Investigate other classification algorithms that might be more robust to class imbalance or perform better on this specific dataset (e.g., LightGBM, CatBoost).
*   **Feature Engineering:** Further feature engineering could be beneficial, such as creating interaction terms or polynomial features.
*   **Cost-Sensitive Learning:** Implement cost-sensitive learning, where misclassifying a churned customer is penalized more heavily than misclassifying a non-churned customer.

### Dependencies

*   `pandas`
*   `numpy`
*   `matplotlib`
*   `seaborn`
*   `scikit-learn`
*   `imblearn` (for SMOTE)