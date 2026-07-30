# Mini Crop Suitability Machine Learning Project

ဒီ Project က **Raw CSV Dataset အသေး ၄ ခု** ကို အသုံးပြုပြီး—

```text
Raw Data
   ↓
Data Cleaning
   ↓
Clean CSV Files
   ↓
Dataset Combination
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Model Saving
   ↓
Prediction
```

အထိ အဆင့်ဆင့် လက်တွေ့စမ်းသပ်လေ့ကျင့်နိုင်ရန် ပြုလုပ်ထားသော Beginner-friendly Machine Learning Project ဖြစ်ပါတယ်။

> မှတ်ချက် — ဒီ Dataset တွေက လေ့ကျင့်ရန်အတွက် ဖန်တီးထားသော **Synthetic Sample Data** ဖြစ်ပါတယ်။ တကယ့်စိုက်ပျိုးရေးဆုံးဖြတ်ချက်အတွက် မသုံးသင့်ပါ။

---

## 1. Project Objective

ဒီ Project မှာ အောက်ပါအရာတွေကို လက်တွေ့လေ့ကျင့်နိုင်ပါတယ်။

- Raw CSV Dataset ကို စစ်ဆေးခြင်း
- Missing Value ကို ဖြေရှင်းခြင်း
- Duplicate Row ဖယ်ရှားခြင်း
- Text Value များကို Standard Format ပြောင်းခြင်း
- Clean CSV File များကို ပေါင်းခြင်း
- Feature နှင့် Target ခွဲခြင်း
- Train/Test Split လုပ်ခြင်း
- Logistic Regression Train လုပ်ခြင်း
- Decision Tree Train လုပ်ခြင်း
- Random Forest Train လုပ်ခြင်း
- Accuracy နှင့် F1 Score နှိုင်းယှဉ်ခြင်း
- Train ပြီးသော Model ကို `.pkl` အဖြစ် Save လုပ်ခြင်း
- Model ကို Load ပြီး Data အသစ် Predict လုပ်ခြင်း

---

## 2. Project Structure

```text
mini_crop_ml/
│
├── data/
│   ├── raw/
│   │   ├── ayeyarwady_raw.csv
│   │   ├── bago_raw.csv
│   │   ├── magway_raw.csv
│   │   └── mandalay_raw.csv
│   │
│   └── cleaned/
│
├── models/
├── outputs/
│
├── 1_clean_raw.py
├── 2_combine_clean.py
├── 3_train_models.py
├── 4_predict.py
├── run_all.py
├── requirements.txt
└── README.md
```

---

## 3. Dataset Overview

Raw Dataset ၄ ခု ပါဝင်ပါတယ်။

```text
ayeyarwady_raw.csv
bago_raw.csv
magway_raw.csv
mandalay_raw.csv
```

Dataset တစ်ခုစီမှာ ဒေသအလိုက် ရာသီဥတုနဲ့ မြေဆီလွှာဆိုင်ရာ အချက်အလက်တွေ ပါဝင်ပါတယ်။

### Input Features

```text
temperature_c
rainfall_mm
soil_ph
humidity_pct
elevation_m
soil_type
region
```

### Target Column

```text
crop_suitable
```

Target Value အဓိပ္ပာယ်—

```text
0 = သီးနှံစိုက်ပျိုးရန် မသင့်တော်
1 = သီးနှံစိုက်ပျိုးရန် သင့်တော်
```

---

## 4. Raw Data ထဲမှာ ထည့်ထားသော ပြဿနာများ

Data Cleaning ကို လေ့ကျင့်နိုင်ရန် Raw CSV File များထဲမှာ အောက်ပါ ပြဿနာများကို ရည်ရွယ်ချက်ရှိရှိ ထည့်ထားပါတယ်။

- Missing rainfall
- Missing humidity
- `unknown` Soil pH
- `NA` Value
- Soil Type စာလုံးအကြီးအသေး မညီခြင်း
- Region နာမည်ရှေ့နောက် Space ပါခြင်း
- Duplicate Row
- Text Column များ မညီညွတ်ခြင်း

ဥပမာ—

```csv
temperature_c,rainfall_mm,soil_ph,humidity_pct,soil_type
30.5,,6.4,76.0,loam
31.2,180,unknown,80.0,CLAY
29.8,210,6.2,NA, silt
```

ဒီလို Raw Data ကို တိုက်ရိုက် Model Train မလုပ်သင့်ပါ။

---

# Setup Guide

## 5. Project Folder ကို VS Code ဖြင့်ဖွင့်ပါ

VS Code ကိုဖွင့်ပြီး—

```text
File
→ Open Folder
→ mini_crop_ml
```

ကိုရွေးပါ။

ပြီးရင် VS Code Terminal ကိုဖွင့်ပါ။

```text
Terminal
→ New Terminal
```

---

## 6. Virtual Environment ဖန်တီးပါ

macOS မှာ—

```bash
python3 -m venv .venv
```

Virtual Environment ကို Activate လုပ်ပါ။

```bash
source .venv/bin/activate
```

Activate ဖြစ်သွားရင် Terminal ရဲ့အရှေ့မှာ—

```text
(.venv)
```

ပေါ်လာပါမယ်။

ဥပမာ—

```text
(.venv) user@MacBook mini_crop_ml %
```

---

## 7. Required Libraries Install လုပ်ပါ

```bash
pip install -r requirements.txt
```

ဒီ Project မှာ အဓိက အသုံးပြုထားတဲ့ Libraries တွေက—

```text
pandas
scikit-learn
joblib
```

Install ဖြစ်မဖြစ် စစ်ရန်—

```bash
pip list
```

---

# Step-by-Step Practice

## Step 1 — Raw Dataset ကို ကြည့်ပါ

အရင်ဆုံး ဒီ Folder ကိုဖွင့်ပါ။

```text
data/raw/
```

ဥပမာ—

```text
data/raw/ayeyarwady_raw.csv
```

ကိုဖွင့်ပြီး အောက်ပါအချက်တွေကို ကိုယ်တိုင်ရှာကြည့်ပါ။

- Missing Value ဘယ် Column မှာရှိလဲ
- Duplicate Row ရှိလား
- `unknown` Value ရှိလား
- `NA` Value ရှိလား
- Soil Type စာလုံးအကြီးအသေး မတူတာရှိလား
- Region Name မှာ Space ပါနေလား

ဒီအဆင့်မှာ Code မ Run သေးဘဲ Raw Data ကို ကိုယ်တိုင်ကြည့်တာ အရေးကြီးပါတယ်။

---

## Step 2 — Raw Dataset Clean လုပ်ပါ

Run Command—

```bash
python3 1_clean_raw.py
```

ဒီ Script က အောက်ပါ Cleaning လုပ်ငန်းတွေကို လုပ်ပေးပါတယ်။

```text
Column names normalize
Text values trim
Text values lowercase
Invalid numeric text → missing value
Missing numeric values → median fill
Missing soil type → most frequent value
Duplicate rows remove
Invalid target rows remove
```

ဥပမာ Output—

```text
====================================================================
STEP 1: CLEAN RAW CSV FILES
====================================================================
ayeyarwady_raw.csv      raw= 29 rows -> clean= 28 rows
  saved: data/cleaned/ayeyarwady_clean.csv

bago_raw.csv            raw= 29 rows -> clean= 28 rows
  saved: data/cleaned/bago_clean.csv

magway_raw.csv          raw= 29 rows -> clean= 28 rows
  saved: data/cleaned/magway_clean.csv

mandalay_raw.csv        raw= 29 rows -> clean= 28 rows
  saved: data/cleaned/mandalay_clean.csv
```

Cleaning ပြီးရင်—

```text
data/cleaned/
```

အောက်မှာ Clean CSV File ၄ ခုရပါမယ်။

```text
ayeyarwady_clean.csv
bago_clean.csv
magway_clean.csv
mandalay_clean.csv
```

### စမ်းကြည့်ရန်

Raw File နဲ့ Clean File ကို နှိုင်းပါ။

```text
data/raw/ayeyarwady_raw.csv
data/cleaned/ayeyarwady_clean.csv
```

အောက်ပါ ပြောင်းလဲမှုတွေကို စစ်ပါ။

- Duplicate Row ပျောက်သွားလား
- Missing Value ဖြည့်ပြီးပြီလား
- `CLAY` က `clay` ဖြစ်သွားလား
- `unknown` က Number သို့မဟုတ် Median ဖြင့် ဖြည့်ထားလား
- Region Name Standard ဖြစ်သွားလား

---

## Step 3 — Clean CSV Files တွေကို Combine လုပ်ပါ

Run Command—

```bash
python3 2_combine_clean.py
```

ဒီ Script က Clean Dataset ၄ ခုကို `pandas.concat()` ဖြင့် Row-wise ပေါင်းပေးပါတယ်။

အဓိက Code—

```python
combined = pd.concat(
    frames,
    ignore_index=True,
    sort=False
)
```

ဥပမာ Flow—

```text
Ayeyarwady Clean Data
Bago Clean Data
Magway Clean Data
Mandalay Clean Data
          ↓
       pd.concat()
          ↓
combined_dataset.csv
```

ဥပမာ Output—

```text
====================================================================
STEP 2: COMBINE CLEAN CSV FILES
====================================================================
loaded ayeyarwady_clean.csv      rows=28
loaded bago_clean.csv            rows=28
loaded magway_clean.csv          rows=28
loaded mandalay_clean.csv        rows=28
--------------------------------------------------------------------
combined rows : 112
columns       : 10
saved         : combined_dataset.csv
```

Combine ပြီးရင် Project Root မှာ—

```text
combined_dataset.csv
```

ရပါမယ်။

### စမ်းကြည့်ရန်

`combined_dataset.csv` ကိုဖွင့်ပြီး—

- Region ၄ ခုလုံး ပါမပါ
- Total Row အရေအတွက်
- Column Name အားလုံးတူမတူ
- `crop_suitable` Target ပါမပါ
- Duplicate `sample_id` ရှိမရှိ

စစ်ပါ။

---

## Step 4 — Model ၃ ခု Train လုပ်ပါ

Run Command—

```bash
python3 3_train_models.py
```

ဒီ Script က အောက်ပါ Model ၃ ခုကို Train လုပ်ပါတယ်။

```text
1. Logistic Regression
2. Decision Tree
3. Random Forest
```

### Train/Test Split

Dataset ကို—

```text
Training Data = 75%
Testing Data  = 25%
```

အဖြစ်ခွဲထားပါတယ်။

အဓိက Code—

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)
```

### Model 1 — Logistic Regression

```python
LogisticRegression(
    max_iter=500,
    random_state=42
)
```

### Model 2 — Decision Tree

```python
DecisionTreeClassifier(
    max_depth=4,
    min_samples_leaf=3,
    random_state=42
)
```

### Model 3 — Random Forest

```python
RandomForestClassifier(
    n_estimators=60,
    max_depth=6,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=1
)
```

Laptop မပူစေရန်—

```text
n_estimators = 60
n_jobs = 1
max_depth = 6
```

သာ အသုံးပြုထားပါတယ်။

ဥပမာ Output—

```text
====================================================================
STEP 3: TRAIN THREE SMALL MODELS
====================================================================
total rows=112 | train=84 | test=28

logistic_regression    accuracy=0.8929 | weighted_f1=0.8933
decision_tree          accuracy=0.8571 | weighted_f1=0.8579
random_forest          accuracy=0.8929 | weighted_f1=0.8933
```

> Result က စက်တစ်လုံးနှင့်တစ်လုံး အများကြီး မကွာသင့်ပေမဲ့ Library Version နှင့် Dataset Update ပေါ်မူတည်ပြီး အနည်းငယ်ကွာနိုင်ပါတယ်။

---

## Step 5 — Model Result ကို စစ်ပါ

Train ပြီးရင်—

```text
outputs/
```

Folder အောက်မှာ အောက်ပါ Files တွေ ရပါမယ်။

```text
model_results.csv
training_report.txt
logistic_regression_confusion_matrix.csv
decision_tree_confusion_matrix.csv
random_forest_confusion_matrix.csv
```

### `model_results.csv`

Model တစ်ခုချင်းစီရဲ့—

```text
accuracy
weighted_f1
model_file
```

ကို ပြထားပါတယ်။

ဥပမာ—

```csv
model,accuracy,weighted_f1,model_file
logistic_regression,0.8929,0.8933,models/logistic_regression.pkl
random_forest,0.8929,0.8933,models/random_forest.pkl
decision_tree,0.8571,0.8579,models/decision_tree.pkl
```

### `training_report.txt`

Dataset Row အရေအတွက်၊ Train/Test Row အရေအတွက်နှင့် Best Model ကို ပြထားပါတယ်။

### Confusion Matrix Files

ဥပမာ—

```text
random_forest_confusion_matrix.csv
```

က Model မှန်၊ မှား ခန့်မှန်းထားပုံကို ပြပါတယ်။

```text
Actual 0 → Predicted 0
Actual 0 → Predicted 1
Actual 1 → Predicted 0
Actual 1 → Predicted 1
```

---

## Step 6 — Train ပြီးသော Model Files ကို စစ်ပါ

Train ပြီးရင်—

```text
models/
```

Folder အောက်မှာ—

```text
logistic_regression.pkl
decision_tree.pkl
random_forest.pkl
```

ရပါမယ်။

`.pkl` File က Train ပြီးသား Model ဖြစ်ပါတယ်။

ဒီ Model File ထဲမှာ—

```text
Preprocessing
Missing Value Handling
One-Hot Encoding
Trained Model
```

အားလုံးကို Pipeline တစ်ခုတည်းအဖြစ် Save လုပ်ထားပါတယ်။

---

## Step 7 — Data အသစ်ကို Predict လုပ်ပါ

Run Command—

```bash
python3 4_predict.py
```

Script ထဲမှာ စမ်းသပ်ထားတဲ့ Sample Data—

```python
new_sample = pd.DataFrame(
    [
        {
            "temperature_c": 30.5,
            "rainfall_mm": 185.0,
            "soil_ph": 6.4,
            "humidity_pct": 76.0,
            "elevation_m": 24.0,
            "soil_type": "loam",
            "region": "Ayeyarwady",
        }
    ]
)
```

ဥပမာ Output—

```text
Prediction: 1 (suitable)
Probability of suitable class: 1.000
```

အဓိပ္ပာယ်—

```text
Prediction 0 = သီးနှံစိုက်ပျိုးရန် မသင့်တော်
Prediction 1 = သီးနှံစိုက်ပျိုးရန် သင့်တော်
```

---

## Step 8 — Sample Data ကို ကိုယ်တိုင်ပြောင်းစမ်းပါ

`4_predict.py` ကိုဖွင့်ပြီး Values ပြောင်းပါ။

ဥပမာ မိုးနည်းပြီး အပူများသော Data—

```python
new_sample = pd.DataFrame(
    [
        {
            "temperature_c": 39.0,
            "rainfall_mm": 40.0,
            "soil_ph": 8.0,
            "humidity_pct": 40.0,
            "elevation_m": 150.0,
            "soil_type": "sandy",
            "region": "Magway",
        }
    ]
)
```

ပြီးရင် ပြန် Run ပါ။

```bash
python3 4_predict.py
```

Prediction ဘယ်လိုပြောင်းသွားလဲ စစ်ပါ။

---

# Run All at Once

အဆင့်အားလုံးကို တစ်ခါတည်း Run ချင်ရင်—

```bash
python3 run_all.py
```

ဒီ Command က—

```text
1_clean_raw.py
        ↓
2_combine_clean.py
        ↓
3_train_models.py
        ↓
4_predict.py
```

အလိုအလျောက် အစဉ်လိုက် Run ပေးပါမယ်။

သင်ယူနေတဲ့အချိန်မှာတော့ တစ်ဆင့်ချင်း Run တာ ပိုကောင်းပါတယ်။

```bash
python3 1_clean_raw.py
python3 2_combine_clean.py
python3 3_train_models.py
python3 4_predict.py
```

---

# Expected Final Project Structure

အဆင့်အားလုံး Run ပြီးရင်—

```text
mini_crop_ml/
│
├── data/
│   ├── raw/
│   │   ├── ayeyarwady_raw.csv
│   │   ├── bago_raw.csv
│   │   ├── magway_raw.csv
│   │   └── mandalay_raw.csv
│   │
│   └── cleaned/
│       ├── ayeyarwady_clean.csv
│       ├── bago_clean.csv
│       ├── magway_clean.csv
│       └── mandalay_clean.csv
│
├── models/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   └── random_forest.pkl
│
├── outputs/
│   ├── model_results.csv
│   ├── training_report.txt
│   ├── logistic_regression_confusion_matrix.csv
│   ├── decision_tree_confusion_matrix.csv
│   └── random_forest_confusion_matrix.csv
│
├── combined_dataset.csv
├── 1_clean_raw.py
├── 2_combine_clean.py
├── 3_train_models.py
├── 4_predict.py
├── run_all.py
├── requirements.txt
└── README.md
```

---

# Common Errors and Solutions

## Error 1 — `python3: command not found`

Python မရှိသေးတာ ဖြစ်နိုင်ပါတယ်။

စစ်ရန်—

```bash
python3 --version
```

---

## Error 2 — `ModuleNotFoundError`

ဥပမာ—

```text
ModuleNotFoundError: No module named 'pandas'
```

Virtual Environment Activate လုပ်ပြီး Library Install ပြန်လုပ်ပါ။

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Error 3 — `No raw CSV files found`

Raw Dataset တွေ ဒီနေရာမှာ ရှိမရှိ စစ်ပါ။

```text
data/raw/
```

File Names—

```text
ayeyarwady_raw.csv
bago_raw.csv
magway_raw.csv
mandalay_raw.csv
```

ဖြစ်ရပါမယ်။

---

## Error 4 — `combined_dataset.csv not found`

Cleaning နဲ့ Combining ကို အရင် Run ရပါမယ်။

```bash
python3 1_clean_raw.py
python3 2_combine_clean.py
python3 3_train_models.py
```

---

## Error 5 — Model File မတွေ့ပါ

Prediction မလုပ်မီ Model Train လုပ်ရပါမယ်။

```bash
python3 3_train_models.py
python3 4_predict.py
```

---

# Practice Tasks

## Practice 1 — Raw Data Inspection

Raw CSV တစ်ခုကိုဖွင့်ပြီး—

- Missing Value အရေအတွက်ရှာပါ
- Duplicate Row အရေအတွက်ရှာပါ
- Invalid Text Value ရှာပါ

---

## Practice 2 — Cleaning Result Compare

Raw နဲ့ Clean File ကို နှိုင်းပြီး—

- Row Count ဘာကြောင့်လျော့သွားလဲ
- Missing Value ဘယ်လိုဖြည့်ထားလဲ
- Soil Type ဘယ်လို Standardize လုပ်ထားလဲ

ရှင်းပြပါ။

---

## Practice 3 — Dataset Combine

`combined_dataset.csv` ထဲမှာ Region တစ်ခုချင်းစီ Row Count ကို စစ်ပါ။

```python
import pandas as pd

df = pd.read_csv("combined_dataset.csv")

print(df["region"].value_counts())
```

---

## Practice 4 — Target Distribution

```python
print(df["crop_suitable"].value_counts())
```

Result ကို ကြည့်ပြီး Class Balance ရှိမရှိ စစ်ပါ။

---

## Practice 5 — Model Comparison

`outputs/model_results.csv` ကိုဖွင့်ပြီး—

- Accuracy အမြင့်ဆုံး Model
- F1 Score အမြင့်ဆုံး Model
- Decision Tree နှင့် Random Forest ကွာခြားချက်

ကို မှတ်စုရေးပါ။

---

## Practice 6 — Prediction Values Change

`4_predict.py` မှာ—

- Rainfall ကို လျှော့ပါ
- Temperature ကို တိုးပါ
- Soil Type ကို `sandy` ပြောင်းပါ
- Region ကို `Magway` ပြောင်းပါ

Prediction ဘယ်လိုပြောင်းသွားလဲ စစ်ပါ။

---

# Learning Summary

ဒီ Project ပြီးသွားရင် အောက်ပါ Machine Learning Workflow ကို နားလည်သင့်ပါတယ်။

```text
Raw CSV
   ↓
Inspect Data
   ↓
Clean Data
   ↓
Save Clean CSV
   ↓
Combine Multiple CSV Files
   ↓
Select Features and Target
   ↓
Preprocess Numeric and Categorical Data
   ↓
Train/Test Split
   ↓
Train Multiple Models
   ↓
Evaluate Accuracy and F1
   ↓
Save Model as .pkl
   ↓
Load Model
   ↓
Predict New Data
```

ဒီ Project ရဲ့ အဓိကရည်ရွယ်ချက်က Accuracy အမြင့်ဆုံးရအောင်လုပ်တာမဟုတ်ဘဲ **Raw Data ကနေ Model Prediction အထိ Workflow တစ်ခုလုံးကို နားလည်အောင် လက်တွေ့စမ်းသပ်ခြင်း** ဖြစ်ပါတယ်။
