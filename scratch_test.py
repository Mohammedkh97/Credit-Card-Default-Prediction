import pandas as pd
import joblib

rf_model = joblib.load('model/rf_model.pkl')
label_encoders = joblib.load('model/label_encoders.pkl')
expected_features = joblib.load('model/expected_features.pkl')

data = {
    "LIMIT_BAL": 200000, "SEX": "2", "EDUCATION": "1", "MARRIAGE": "1", "AGE": 35,
    "PAY_0": -1, "PAY_2": -1, "PAY_3": 1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
    "BILL_AMT1": 10000, "BILL_AMT2": 10000, "BILL_AMT3": 45000, "BILL_AMT4": 10000, "BILL_AMT5": 10000, "BILL_AMT6": 10000,
    "PAY_AMT1": 10000, "PAY_AMT2": 2000, "PAY_AMT3": 10000, "PAY_AMT4": 10000, "PAY_AMT5": 10000, "PAY_AMT6": 10000
}
df_input = pd.DataFrame([data])

sex_map = {"1": "male", "2": "female"}
edu_map = {"1": "graduate school", "2": "university", "3": "high school", "4": "others"}
mar_map = {"1": "married", "2": "single", "3": "others"}

df_input['SEX'] = df_input['SEX'].astype(str).map(sex_map).fillna('others')
df_input['EDUCATION'] = df_input['EDUCATION'].astype(str).map(edu_map).fillna('others')
df_input['MARRIAGE'] = df_input['MARRIAGE'].astype(str).map(mar_map).fillna('others')

for col in ['SEX', 'EDUCATION', 'MARRIAGE']:
    val = str(df_input.at[0, col])
    le = label_encoders[col]
    df_input[col] = le.transform([val])[0]

pay_cols  = ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
bill_cols = ['BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6']
pamt_cols = ['PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']

df_input['Utilization_Ratio'] = df_input[bill_cols].mean(axis=1) / (df_input['LIMIT_BAL'] + 1)
df_input['Late_Count'] = (df_input[pay_cols] > 0).sum(axis=1)
df_input['Max_Delay'] = df_input[pay_cols].max(axis=1)
df_input['Pay_Trend'] = df_input['PAY_AMT1'] - df_input['PAY_AMT6']
df_input['Avg_Pay_Amt'] = df_input[pamt_cols].mean(axis=1)
df_input['Bill_Change'] = df_input['BILL_AMT1'] - df_input['BILL_AMT6']
df_input['Total_Bill'] = df_input[bill_cols].sum(axis=1)
df_input['Total_Pay'] = df_input[pamt_cols].sum(axis=1)
df_input['Payment_Ratio'] = df_input['Total_Pay'] / (df_input['Total_Bill'] + 1)

proba = rf_model.predict_proba(df_input[expected_features])[0][1]
print(f"Probability: {proba * 100}%")
