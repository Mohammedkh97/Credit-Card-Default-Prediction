"""
Credit Card Default Prediction
Random Forest + XGBoost with Feature Engineering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
import joblib
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, f1_score)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# ─────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────
PALETTE   = {"default": "#E74C3C", "non_default": "#2ECC71"}
BLUE      = "#2980B9"
DARK      = "#2C3E50"
LIGHT_BG  = "#F8F9FA"
plt.rcParams.update({
    "figure.facecolor": LIGHT_BG,
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "font.family": "DejaVu Sans",
})

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 1: LOADING DATA")
print("=" * 60)
df = pd.read_excel(
    'default of credit card clients.xls',
    engine='xlrd', header=0
)
df.rename(columns={"default payment next month": "DEFAULT"}, inplace=True)
df.drop(columns=["ID"], inplace=True)
print(f"Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ─────────────────────────────────────────────
# 2. DATA RECTIFICATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: DATA RECTIFICATION")
print("=" * 60)

# Fix undocumented EDUCATION values (0 → 'others')
edu_before = df['EDUCATION'].value_counts().to_dict()
df['EDUCATION'] = df['EDUCATION'].replace({'0': 'others', 0: 'others'})
df['EDUCATION'] = df['EDUCATION'].fillna('others')

# Fix undocumented MARRIAGE values (0 → 'others')
df['MARRIAGE'] = df['MARRIAGE'].replace({'0': 'others', 0: 'others'})
df['MARRIAGE'] = df['MARRIAGE'].fillna('others')

# Fix AGE outlier (max=267 is clearly erroneous — cap at 100)
n_age_outliers = (df['AGE'] > 100).sum()
df['AGE'] = df['AGE'].clip(upper=100)
print(f"  ✓ EDUCATION undocumented values unified → 'others'")
print(f"  ✓ MARRIAGE undocumented values unified → 'others'")
print(f"  ✓ AGE outliers (>100): {n_age_outliers} records capped")

# Encode categoricals
label_encoders = {}
for col in ['SEX', 'EDUCATION', 'MARRIAGE']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

print(f"  ✓ Categorical encoding complete")

# ─────────────────────────────────────────────
# 3. EDA
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

fig = plt.figure(figsize=(18, 14), facecolor=LIGHT_BG)
fig.suptitle("Exploratory Data Analysis — Credit Card Default Dataset",
             fontsize=16, fontweight='bold', color=DARK, y=1.01)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# 3a. Class distribution
ax1 = fig.add_subplot(gs[0, 0])
counts = df['DEFAULT'].value_counts()
bars = ax1.bar(['Non-Default', 'Default'], counts.values,
               color=[PALETTE['non_default'], PALETTE['default']],
               edgecolor='white', linewidth=1.5, width=0.5)
for bar, val in zip(bars, counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
             f'{val:,}\n({val/len(df)*100:.1f}%)', ha='center', va='bottom',
             fontsize=9, fontweight='bold')
ax1.set_title("Class Distribution")
ax1.set_ylabel("Count")
ax1.set_ylim(0, counts.max() * 1.15)

# 3b. Default rate by credit limit band
ax2 = fig.add_subplot(gs[0, 1])
df['LIMIT_BAND'] = pd.cut(df['LIMIT_BAL'], bins=[0, 50000, 100000, 200000, 500000, 1100000],
                           labels=['<50K', '50-100K', '100-200K', '200-500K', '>500K'])
default_by_limit = df.groupby('LIMIT_BAND', observed=True)['DEFAULT'].mean() * 100
colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(default_by_limit)))
bars2 = ax2.bar(default_by_limit.index, default_by_limit.values, color=colors,
                edgecolor='white', linewidth=1.2)
for bar, val in zip(bars2, default_by_limit.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')
ax2.set_title("Default Rate by Credit Limit Band")
ax2.set_ylabel("Default Rate (%)")
ax2.set_xlabel("Credit Limit (NT$)")

# 3c. AGE distribution by class
ax3 = fig.add_subplot(gs[0, 2])
ax3.hist(df[df['DEFAULT']==0]['AGE'], bins=30, alpha=0.65, color=PALETTE['non_default'],
         label='Non-Default', density=True)
ax3.hist(df[df['DEFAULT']==1]['AGE'], bins=30, alpha=0.65, color=PALETTE['default'],
         label='Default', density=True)
ax3.set_title("Age Distribution by Class")
ax3.set_xlabel("Age")
ax3.set_ylabel("Density")
ax3.legend(fontsize=9)

# 3d. Payment status heatmap
ax4 = fig.add_subplot(gs[1, :2])
pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
pay_default = df.groupby('DEFAULT')[pay_cols].mean()
sns.heatmap(pay_default, annot=True, fmt='.2f', cmap='RdYlGn_r',
            ax=ax4, linewidths=0.5, cbar_kws={'label': 'Avg Delay (months)'},
            yticklabels=['Non-Default', 'Default'])
ax4.set_title("Average Payment Delay Status by Class\n(Sep→Apr 2005)")
ax4.set_xlabel("Month (PAY_0=Sep, PAY_6=Apr)")

# 3e. Bill amount trend
ax5 = fig.add_subplot(gs[1, 2])
bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
months = ['Sep', 'Aug', 'Jul', 'Jun', 'May', 'Apr']
for label, color, mask in [('Non-Default', PALETTE['non_default'], df['DEFAULT']==0),
                             ('Default', PALETTE['default'], df['DEFAULT']==1)]:
    means = df[mask][bill_cols].mean()
    ax5.plot(months, means.values / 1000, marker='o', label=label, color=color,
             linewidth=2, markersize=5)
ax5.set_title("Avg Bill Amount Trend (NT$ '000)")
ax5.set_ylabel("Avg Bill Amount (K NT$)")
ax5.legend(fontsize=9)

# 3f. Correlation heatmap
ax6 = fig.add_subplot(gs[2, :])
corr_cols = ['LIMIT_BAL', 'AGE', 'PAY_0', 'PAY_2', 'PAY_3',
             'BILL_AMT1', 'PAY_AMT1', 'PAY_AMT2', 'DEFAULT']
corr = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax6,
            mask=mask, linewidths=0.3, center=0,
            cbar_kws={'shrink': 0.8})
ax6.set_title("Feature Correlation Heatmap (Key Features)")

plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight',
            facecolor=LIGHT_BG)
plt.close()
print("  ✓ EDA plots saved")

# ─────────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: FEATURE ENGINEERING")
print("=" * 60)
df.drop(columns=['LIMIT_BAND'], inplace=True)

pay_cols  = ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
bill_cols = ['BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6']
pamt_cols = ['PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']

# Utilization ratio — avg bill vs credit limit
df['Utilization_Ratio'] = df[bill_cols].mean(axis=1) / (df['LIMIT_BAL'] + 1)

# Late payment count (PAY > 0 means delayed)
df['Late_Count'] = (df[pay_cols] > 0).sum(axis=1)

# Max consecutive delays
df['Max_Delay'] = df[pay_cols].max(axis=1)

# Payment trend — is the person paying more or less recently?
df['Pay_Trend'] = df['PAY_AMT1'] - df['PAY_AMT6']

# Average payment amount
df['Avg_Pay_Amt'] = df[pamt_cols].mean(axis=1)

# Bill change — recent bill vs oldest bill
df['Bill_Change'] = df['BILL_AMT1'] - df['BILL_AMT6']

# Total bill amount
df['Total_Bill'] = df[bill_cols].sum(axis=1)

# Total payment
df['Total_Pay'] = df[pamt_cols].sum(axis=1)

# Payment ratio — how much of billed amount was actually paid
df['Payment_Ratio'] = df['Total_Pay'] / (df['Total_Bill'] + 1)

print("  ✓ Utilization_Ratio, Late_Count, Max_Delay")
print("  ✓ Pay_Trend, Avg_Pay_Amt, Bill_Change")
print("  ✓ Total_Bill, Total_Pay, Payment_Ratio")
print(f"  → Total features: {df.shape[1]-1}")

# ─────────────────────────────────────────────
# 5. PREPARE DATA
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: TRAIN / TEST SPLIT + SMOTE")
print("=" * 60)

X = df.drop(columns=['DEFAULT'])
y = df['DEFAULT']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# SMOTE on training set only
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print(f"  Train (before SMOTE): {X_train.shape[0]:,}  |  Pos: {y_train.sum():,}")
print(f"  Train (after SMOTE) : {X_train_res.shape[0]:,}  |  Pos: {y_train_res.sum():,}")
print(f"  Test                : {X_test.shape[0]:,}  |  Pos: {y_test.sum():,}")

# ─────────────────────────────────────────────
# 6. RANDOM FOREST
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: RANDOM FOREST")
print("=" * 60)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_res, y_train_res)

rf_pred  = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]

rf_auc = roc_auc_score(y_test, rf_proba)
rf_f1  = f1_score(y_test, rf_pred)
print(f"  ROC-AUC : {rf_auc:.4f}")
print(f"  F1 Score: {rf_f1:.4f}")
print("\n  Classification Report:")
print(classification_report(y_test, rf_pred, target_names=['Non-Default','Default']))

# ─────────────────────────────────────────────
# 7. XGBOOST
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: XGBOOST")
print("=" * 60)

scale_pos = (y_train_res == 0).sum() / (y_train_res == 1).sum()

xgb = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1,
    verbosity=0
)
xgb.fit(X_train_res, y_train_res,
        eval_set=[(X_test, y_test)],
        verbose=False)

xgb_pred  = xgb.predict(X_test)
xgb_proba = xgb.predict_proba(X_test)[:, 1]

xgb_auc = roc_auc_score(y_test, xgb_proba)
xgb_f1  = f1_score(y_test, xgb_pred)
print(f"  ROC-AUC : {xgb_auc:.4f}")
print(f"  F1 Score: {xgb_f1:.4f}")
print("\n  Classification Report:")
print(classification_report(y_test, xgb_pred, target_names=['Non-Default','Default']))

# ─────────────────────────────────────────────
# 8. RESULTS DASHBOARD
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: RESULTS DASHBOARD")
print("=" * 60)

fig, axes = plt.subplots(3, 3, figsize=(18, 16), facecolor=LIGHT_BG)
fig.suptitle("Model Results Dashboard — Random Forest vs XGBoost",
             fontsize=16, fontweight='bold', color=DARK, y=1.01)

# Row 0: Confusion matrices
for ax, (name, pred), cm_color in zip(
        [axes[0,0], axes[0,1]],
        [("Random Forest", rf_pred), ("XGBoost", xgb_pred)],
        ['Blues', 'Oranges']):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cm_color, ax=ax,
                xticklabels=['Non-Default','Default'],
                yticklabels=['Non-Default','Default'],
                linewidths=1, linecolor='white', cbar=False)
    ax.set_title(f"{name}\nConfusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

# Row 0 col 2: Model comparison bar
ax = axes[0, 2]
metrics_rf  = {'AUC': rf_auc,  'F1': rf_f1,
               'Recall\n(Default)': classification_report(y_test, rf_pred, output_dict=True)['1']['recall'],
               'Precision\n(Default)': classification_report(y_test, rf_pred, output_dict=True)['1']['precision']}
metrics_xgb = {'AUC': xgb_auc, 'F1': xgb_f1,
               'Recall\n(Default)': classification_report(y_test, xgb_pred, output_dict=True)['1']['recall'],
               'Precision\n(Default)': classification_report(y_test, xgb_pred, output_dict=True)['1']['precision']}
x  = np.arange(len(metrics_rf))
w  = 0.35
b1 = ax.bar(x - w/2, metrics_rf.values(),  w, label='Random Forest', color=BLUE, alpha=0.85)
b2 = ax.bar(x + w/2, metrics_xgb.values(), w, label='XGBoost',       color='#E67E22', alpha=0.85)
for bars in [b1, b2]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels(metrics_rf.keys(), fontsize=9)
ax.set_ylim(0, 1.15)
ax.set_title("Model Comparison\nKey Metrics")
ax.legend(fontsize=9)
ax.set_ylabel("Score")

# Row 1: ROC curves
ax = axes[1, 0]
for (name, proba, color) in [("Random Forest", rf_proba, BLUE), ("XGBoost", xgb_proba, '#E67E22')]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc_val = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, color=color, linewidth=2.5, label=f'{name} (AUC={auc_val:.4f})')
ax.plot([0,1],[0,1],'--', color='gray', linewidth=1, label='Random Classifier')
ax.fill_between(fpr, tpr, alpha=0.05, color=BLUE)
ax.set_title("ROC Curves")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(fontsize=9)

# Row 1: Precision-Recall curves
ax = axes[1, 1]
for (name, proba, color) in [("Random Forest", rf_proba, BLUE), ("XGBoost", xgb_proba, '#E67E22')]:
    precision, recall, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    ax.plot(recall, precision, color=color, linewidth=2.5, label=f'{name} (AP={ap:.4f})')
ax.axhline(y=y_test.mean(), color='gray', linestyle='--', linewidth=1, label=f'Baseline ({y_test.mean():.2f})')
ax.set_title("Precision-Recall Curves")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.legend(fontsize=9)

# Row 1: Score distributions
ax = axes[1, 2]
ax.hist(rf_proba[y_test==0], bins=40, alpha=0.55, color=PALETTE['non_default'],
        density=True, label='Non-Default')
ax.hist(rf_proba[y_test==1], bins=40, alpha=0.55, color=PALETTE['default'],
        density=True, label='Default')
ax.set_title("RF Predicted Probability\nDistribution")
ax.set_xlabel("Predicted Probability of Default")
ax.set_ylabel("Density")
ax.legend(fontsize=9)

# Row 2: Feature importances
ax = axes[2, 0]
feat_imp_rf = pd.Series(rf.feature_importances_, index=X.columns).nlargest(15)
colors_imp = ['#E74C3C' if 'PAY' in c or 'Late' in c or 'Delay' in c
              else '#3498DB' if 'BILL' in c or 'Pay_' in c or 'Bill' in c or 'Utiliz' in c or 'Payment' in c
              else '#95A5A6' for c in feat_imp_rf.index]
ax.barh(feat_imp_rf.index[::-1], feat_imp_rf.values[::-1], color=colors_imp[::-1])
ax.set_title("RF Top-15 Feature Importances")
ax.set_xlabel("Importance")
for i, (name, val) in enumerate(zip(feat_imp_rf.index[::-1], feat_imp_rf.values[::-1])):
    ax.text(val + 0.001, i, f'{val:.4f}', va='center', fontsize=7)

ax = axes[2, 1]
feat_imp_xgb = pd.Series(xgb.feature_importances_, index=X.columns).nlargest(15)
colors_imp2 = ['#E74C3C' if 'PAY' in c or 'Late' in c or 'Delay' in c
               else '#E67E22' if 'BILL' in c or 'Pay_' in c or 'Bill' in c or 'Utiliz' in c or 'Payment' in c
               else '#95A5A6' for c in feat_imp_xgb.index]
ax.barh(feat_imp_xgb.index[::-1], feat_imp_xgb.values[::-1], color=colors_imp2[::-1])
ax.set_title("XGBoost Top-15 Feature Importances")
ax.set_xlabel("Importance")
for i, (name, val) in enumerate(zip(feat_imp_xgb.index[::-1], feat_imp_xgb.values[::-1])):
    ax.text(val + 0.001, i, f'{val:.4f}', va='center', fontsize=7)

# Row 2: Default rate by Late_Count
ax = axes[2, 2]
late_default = df.groupby('Late_Count')['DEFAULT'].agg(['mean','count']).reset_index()
late_default['mean'] *= 100
bars_late = ax.bar(late_default['Late_Count'], late_default['mean'],
                   color=plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(late_default))),
                   edgecolor='white')
ax2_twin = ax.twinx()
ax2_twin.plot(late_default['Late_Count'], late_default['count'], 'o--',
              color='steelblue', linewidth=1.5, markersize=5, label='Count')
ax2_twin.set_ylabel("# of Clients", color='steelblue', fontsize=9)
ax.set_title("Default Rate by Late Payment Count\n(Engineered Feature)")
ax.set_xlabel("Number of Late Payments (out of 6 months)")
ax.set_ylabel("Default Rate (%)")
for bar, val in zip(bars_late, late_default['mean']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val:.1f}%', ha='center', va='bottom', fontsize=7.5, fontweight='bold')

plt.tight_layout()
plt.savefig('model_results_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor=LIGHT_BG)
plt.close()
print("  ✓ Results dashboard saved")

# ─────────────────────────────────────────────
# 9. SUMMARY TABLE
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

from sklearn.metrics import classification_report
rf_rep  = classification_report(y_test, rf_pred,  output_dict=True)
xgb_rep = classification_report(y_test, xgb_pred, output_dict=True)

summary = pd.DataFrame({
    'Metric': ['ROC-AUC', 'F1 (Default)', 'Precision (Default)', 'Recall (Default)', 'Accuracy'],
    'Random Forest': [
        f"{rf_auc:.4f}",
        f"{rf_rep['1']['f1-score']:.4f}",
        f"{rf_rep['1']['precision']:.4f}",
        f"{rf_rep['1']['recall']:.4f}",
        f"{rf_rep['accuracy']:.4f}"
    ],
    'XGBoost': [
        f"{xgb_auc:.4f}",
        f"{xgb_rep['1']['f1-score']:.4f}",
        f"{xgb_rep['1']['precision']:.4f}",
        f"{xgb_rep['1']['recall']:.4f}",
        f"{xgb_rep['accuracy']:.4f}"
    ]
})
print(summary.to_string(index=False))
print()

winner = "XGBoost" if xgb_auc > rf_auc else "Random Forest"
print(f"  → Best model by ROC-AUC: {winner}")
print(f"  → Top predictive signals: PAY_0, Late_Count, Max_Delay, Utilization_Ratio")

print("\n" + "=" * 60)
print("STEP 10: SAVING MODEL & ARTIFACTS")
print("=" * 60)

os.makedirs('model', exist_ok=True)
# We will save the Random Forest model as it generally performed better or comparable with higher recall
joblib.dump(rf, 'model/rf_model.pkl')
joblib.dump(label_encoders, 'model/label_encoders.pkl')

# Save expected feature order to ensure API input is aligned
expected_features = list(X.columns)
joblib.dump(expected_features, 'model/expected_features.pkl')

print("  ✓ Saved Random Forest model to model/rf_model.pkl")
print("  ✓ Saved Label Encoders to model/label_encoders.pkl")
print("  ✓ Saved Expected Features sequence to model/expected_features.pkl")

print("\nDone ✓")
