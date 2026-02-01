# Model Evaluation Lab 
A complete end‑to‑end machine learning project that loads, cleans, preprocesses, trains, and evaluates multiple ML models on the CICIDS2017 Intrusion Detection Dataset.

## Model‑Eval‑Lab
A unified machine learning pipeline to load, clean, preprocess, balance, train, and evaluate several ML models on the CICIDS2017 dataset—one of the most widely used intrusion‑detection benchmarks.
This repository includes:

* Data loading & preprocessing
* Handling missing values & infinite values
* Feature scaling
* One‑hot encoding
* SMOTE balancing
* Training & testing with multiple ML models
* Performance comparison (Accuracy, F1‑Score, Precision, Recall)
* Feature importance visualizations


## Dataset Used
CICIDS2017 – Intrusion Detection Dataset
Source: Canadian Institute for Cybersecurity
You imported the dataset from your Google Drive inside Google Colab.


## 1. Importing the CICIDS2017 Dataset 
This step loads the original cicids2017.csv file from Google Drive.
```python
df = pd.read_csv("/content/drive/MyDrive/cicids2017.csv")
df
```
* Dataset successfully loaded
* Ready for cleaning, preprocessing, and model training


## 2. Mounting Google Drive
Used in Google Colab to access external files:
```Python
from google.colab import drive
drive.mount('/content/drive')Show more lines
```


## 3. Data Cleaning & Preparation
### Identify Categorical Columns
```Python
categorical_columns = [col for col in df.columns if df[col].dtype == "O"]
df_Categorical = df[categorical_columns]
```

### Numerical Columns
```Python
df_Numerical = df.copy()
df_Numerical.drop([" Label"], axis=1, inplace=True)
```

### Removing NULL Values
Specifically detecting missing values in "Flow Bytes/s":
```Python
df_Numerical.dropna(inplace=True)
```

### Handling Infinite Values
Replace all inf values with NaN, then drop them:
```Pythondf_Numerical.replace([np.inf, -np.inf], np.nan, inplace=True)
df_Numerical.dropna(inplace=True)
```


### Scaling Numerical Features
```Python
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
df_Numerical_Scaled = pd.DataFrame(
scaler.fit_transform(df_Numerical),
columns=df_Numerical.columns,
index=df_Numerical.index)
```

### One‑Hot Encoding Labels
```Python
y = pd.get_dummies(df_Categorical[" Label"], drop_first=True).astype(int)
```
### Final Clean Dataset
```Python
cleaned_df = pd.concat([df_Numerical_Scaled, y], axis=1)
cleaned_df.to_csv("cleaned_cicids2017.csv", index=False)
```

## 4. Train/Test Split + Balancing
### Split Data
```Python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
```
### Balance Classes (SMOTE)
```Python
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)Show more lines
```

## 5. Training Models

Example (Random Forest):
```Python
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
```
## 6. Evaluating Models
Using Accuracy, F1, Precision, Recall, and Confusion Matrix:

![image alt](https://github.com/abdullacsg/Model-Eval-Lab/blob/0eacd6a821e930d41560446f26ecff699be03aa1/Evaluating_Models.png)

All results stored in:
```Python
results_df
```
## 7. Feature Importance Visualization
Top 15 features per model:

![image alt](https://github.com/abdullacsg/Model-Eval-Lab/blob/0eacd6a821e930d41560446f26ecff699be03aa1/Feature_Importance.png)


## 8. Model Comparison Chart
Grouped bar chart comparing:

![image alt](https://github.com/abdullacsg/Model-Eval-Lab/blob/0eacd6a821e930d41560446f26ecff699be03aa1/Comparison_Chart.png)



## 9. Best Performing Model
From your final results:

![image alt](https://github.com/abdullacsg/Model-Eval-Lab/blob/0eacd6a821e930d41560446f26ecff699be03aa1/Evaluation_results.png)


## Conclusion
These results indicate that Random Forest is the most suitable model for deployment in smart city cybersecurity systems, as it provides a reliable balance between detection accuracy and false alarm mitigation.
In this project, we examined the use of AI for threat detection in cybersecurity within smart city networks. Random Forest’s performance was unmatched after the evaluation of models which included Naive Bayes, Decision Tree, K-Nearest Neighbors, Logistic Regression. This was due to its ensemble method as well as its effectiveness in managing highly dimensional, skewed data.
The findings highlight the ability of AI solutions to considerably strengthen the cybersecurity framework of smart cities. Efforts might be directed towards these models for incorporation into dynamic, real-time monitoring systems, as well as studying their response to agile cyber threats.
