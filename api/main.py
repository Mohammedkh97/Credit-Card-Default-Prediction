from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
import os

app = FastAPI(title="Credit Default Prediction API")

# Setup CORS to allow React Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Models
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model")
try:
    rf_model = joblib.load(os.path.join(MODEL_PATH, "rf_model.pkl"))
    label_encoders = joblib.load(os.path.join(MODEL_PATH, "label_encoders.pkl"))
    expected_features = joblib.load(os.path.join(MODEL_PATH, "expected_features.pkl"))
except Exception as e:
    print(f"Error loading model artifacts: {e}")
    rf_model, label_encoders, expected_features = None, None, None

class ClientData(BaseModel):
    LIMIT_BAL: float
    SEX: str
    EDUCATION: str
    MARRIAGE: str
    AGE: int
    PAY_0: int
    PAY_2: int
    PAY_3: int
    PAY_4: int
    PAY_5: int
    PAY_6: int
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float
    PAY_AMT2: float
    PAY_AMT3: float
    PAY_AMT4: float
    PAY_AMT5: float
    PAY_AMT6: float

@app.get("/health")
def health_check():
    if rf_model is not None:
        return {"status": "healthy", "model": "loaded"}
    return {"status": "unhealthy", "model": "missing"}

@app.post("/predict")
def predict_default(data: ClientData):
    if not rf_model:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
        
    try:
        # Convert incoming data to DataFrame row
        df_input = pd.DataFrame([data.dict()])
        
        # 1. Map Categoricals from UI to Model Strings
        sex_map = {"1": "male", "2": "female"}
        edu_map = {"1": "graduate school", "2": "university", "3": "high school", "4": "others"}
        mar_map = {"1": "married", "2": "single", "3": "others"}
        
        df_input['SEX'] = df_input['SEX'].astype(str).map(sex_map).fillna('others')
        df_input['EDUCATION'] = df_input['EDUCATION'].astype(str).map(edu_map).fillna('others')
        df_input['MARRIAGE'] = df_input['MARRIAGE'].astype(str).map(mar_map).fillna('others')

        # 2. Label Encode Categoricals
        for col in ['SEX', 'EDUCATION', 'MARRIAGE']:
            if col in label_encoders:
                le = label_encoders[col]
                val = str(df_input.at[0, col])
                if val not in le.classes_:
                    val = le.classes_[0] # fallback
                df_input[col] = le.transform([val])[0]
        
        # 2. Feature Engineering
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
        
        # 3. Ensure column order matches training data exactly
        X_test = df_input[expected_features]
        
        # 4. Predict
        prediction = rf_model.predict(X_test)[0]
        probability = rf_model.predict_proba(X_test)[0][1]
        
        return {
            "prediction": int(prediction),
            "probability": float(probability),
            "risk_level": "High" if probability > 0.5 else "Low"
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
