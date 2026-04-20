# 💳 Credit Card Default Prediction System
### Predicting Financial Risk with Machine Learning — Full Stack Containerized App

---

## 📌 Project Overview

Banks and financial institutions face a persistent challenge: **how do you know, in advance, whether a credit card customer will fail to repay their balance?** A missed prediction in either direction carries a real cost — approving a high-risk customer leads to loan losses, while flagging a reliable customer damages relationships and revenue.

This project delivers an end-to-end machine learning pipeline wrapped in a **production-ready full-stack application**. Using six months of real behavioral and demographic data from Taiwanese cardholders, it uncovers financial behaviors that signal risk.

The system is split into three core layers:
1. **Machine Learning Pipeline**: Data preprocessing, feature engineering, and a Random Forest Classifier to detect default risk.
2. **FastAPI Backend**: A highly performant REST API serving the serialized predictive model.
3. **React Frontend**: A premium, "glassmorphism" styled UI built with Vite to seamlessly capture inputs and display risk assessments.

All components are fully containerized using **Docker Compose** for a one-click deployment.

---

## 🏗️ System Architecture & Stack

- **Machine Learning**: `scikit-learn`, `pandas`, `joblib`
- **Backend API**: `FastAPI`, `Uvicorn`, `Python 3.10`
- **Frontend UI**: `React`, `Vite`, `Vanilla CSS (Modern Dark Theme)`
- **DevOps/Orchestration**: `Docker`, `Docker Compose`, `Nginx` (for frontend hosting)

---

## 🚀 Getting Started

The entire application runs inside Docker. You do not need Python or Node.js installed locally.

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (must be running)

### Running the Application

1. Open your terminal in the project directory.
2. Build and start the containerized services:
   ```bash
   docker compose up -d --build
   ```
3. **Access the Frontend**: Open your browser and go to `http://localhost:80`
4. **Access the API Docs**: Open your browser and go to `http://localhost:8000/docs` to interact with the backend using Swagger UI.

To stop the application, run:
```bash
docker compose down
```

---

## 🗂️ Dataset & ML Methodology

**Source:** UCI Machine Learning Repository — *Default of Credit Card Clients Dataset*  
**Period:** April 2005 – September 2005  
**Size:** 30,000 customers × 25 variables  

### Feature Engineering
Nine new features were derived from the raw data to capture higher-level behavioral signals:
- `Utilization_Ratio`: How much of the credit limit is being used
- `Late_Count`: Total months with delayed payment (highly predictive)
- `Max_Delay`: Worst single delay event
- `Payment_Ratio`: Fraction of billed charges actually paid off
- *...and others capturing payment trends and exposure.*

### The Model
The system uses a **Random Forest Classifier** trained using **SMOTE** to handle extreme class imbalances. 
- **ROC-AUC**: ~0.76
- **Recall (Default)**: 0.53

*Note: Demographics (Age, Sex, Education) rank extremely low in predictive power compared to raw payment behavior.*

---

## 🗃️ Project Structure

```text
credit-card-default/
│
├── credit_default_ml.py          # Standalone ML pipeline & training script
├── default of credit card clients.xls # Source dataset
├── docker-compose.yml            # Defines the API and Frontend containers
│
├── api/                          # FastAPI Backend
│   ├── main.py                   # Prediction endpoints & data validation
│   ├── Dockerfile                # API Image build configuration
│   └── requirements.txt          # Python dependencies
│
├── frontend/                     # React User Interface
│   ├── src/
│   │   ├── App.jsx               # Risk assessment dashboard & form
│   │   └── index.css             # Premium glassmorphism styling
│   ├── package.json              # Node dependencies
│   ├── vite.config.js            # Vite build configuration
│   └── Dockerfile                # Multi-stage frontend Image (Nginx)
│
└── model/                        # Serialized ML artifacts
    ├── rf_model.pkl              # Trained Random Forest model
    ├── label_encoders.pkl        # Categorical variable encoders
    └── expected_features.pkl     # Correct input sequence arrays
```

---

## 💡 Key Takeaways & Developer Notes

- **Payment behavior dominates demographics.** How a customer pays — not who they are — is what predicts default. The most recent payment status (`PAY_0`) is consistently the strongest single signal.
- **Dynamic Feature Pipeline**: The FastAPI backend is designed to accept raw frontend user entries and dynamically apply the exact same mathematical feature engineering steps (like `Utilization_Ratio`) that the model was originally trained on, guaranteeing zero data drift at inference time.

---

*Dataset source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) | Lichman, M. (2013)*
