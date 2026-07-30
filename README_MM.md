# Mini Crop ML Practice Project

ဒီ Project က Machine Learning workflow ကို စမ်းသပ်လေ့ကျင့်ရန် ဖန်တီးထားသော
**synthetic sample data** ဖြစ်ပါတယ်။ စိုက်ပျိုးရေးဆိုင်ရာ တကယ့်ဆုံးဖြတ်ချက်များအတွက်
မသုံးသင့်ပါ။

## ပါဝင်သော Raw Dataset

- `data/raw/ayeyarwady_raw.csv`
- `data/raw/bago_raw.csv`
- `data/raw/magway_raw.csv`
- `data/raw/mandalay_raw.csv`

ဖိုင်တစ်ခုစီတွင် 29 rows ခန့်သာရှိပြီး စုစုပေါင်း 112 rows ခန့်ဖြစ်သည်။
Missing value, inconsistent text, invalid numeric text နှင့် duplicate row အနည်းငယ်ကို
ရည်ရွယ်ချက်ရှိရှိ ထည့်ထားသည်။

## Workflow

```text
4 Raw CSV files
        ↓
1_clean_raw.py
        ↓
4 Clean CSV files
        ↓
2_combine_clean.py
        ↓
combined_dataset.csv
        ↓
3_train_models.py
        ↓
Logistic Regression
Decision Tree
Random Forest
        ↓
.pkl models + reports
```

## Setup — macOS

```bash
cd mini_crop_ml

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## တစ်ဆင့်ချင်း Run မယ်

```bash
python3 1_clean_raw.py
python3 2_combine_clean.py
python3 3_train_models.py
python3 4_predict.py
```

## အားလုံးကို တစ်ခါတည်း Run မယ်

```bash
python3 run_all.py
```

## Output Files

```text
data/cleaned/
combined_dataset.csv
models/
outputs/model_results.csv
outputs/training_report.txt
outputs/*_confusion_matrix.csv
```

## Laptop မပူအောင် ထည့်ထားသည့် Settings

- Dataset row 120 အောက်
- Random Forest trees 60 ခုပဲ
- `n_jobs=1`
- Decision Tree `max_depth=4`
- Model သုံးခုပဲ train လုပ်သည်

## သင်ယူရန် အဓိကအချက်

1. Raw CSV ထဲက ပြဿနာတွေကို စစ်ပါ။
2. Cleaning မလုပ်မီ/လုပ်ပြီး row count နှိုင်းပါ။
3. Clean CSV လေးခုကို `pd.concat()` နဲ့ row-wise ပေါင်းပါ။
4. Feature (`X`) နဲ့ Target (`y`) ခွဲပါ။
5. Train/Test Split လုပ်ပါ။
6. Model သုံးခုရဲ့ Accuracy နဲ့ Weighted F1 ကို နှိုင်းပါ။
7. `.pkl` model ကို load ပြီး new sample predict လုပ်ပါ။
