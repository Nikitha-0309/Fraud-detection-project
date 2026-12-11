import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, precision_recall_curve, auc
from preprocessing import load_and_preprocess_data

def evaluate_model(model, X_test, y_test, model_name="Model"):
    y_pred = model.predict(X_test)
    y_scores = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
    
    precision, recall, _ = precision_recall_curve(y_test, y_scores)
    pr_auc = auc(recall, precision)
    
    print(f"=== {model_name} Performance ===")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(classification_report(y_test, y_pred))
    print("-" * 50)

def main():
    # Load data using your specific file path
    X_train, X_test, y_train, y_test = load_and_preprocess_data("Data/PS_20174392719_1491204439457_log.csv")
    
    # 1. Logistic Regression Baseline
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    evaluate_model(lr, X_test, y_test, "Logistic Regression")
    
    # 2. Random Forest Classifier
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    evaluate_model(rf, X_test, y_test, "Random Forest")
    
    # 3. XGBoost Classifier (handling class imbalance via scale_pos_weight)
    print("Training XGBoost...")
    pos_count = sum(y_train)
    scale_pos_weight = (len(y_train) - pos_count) / pos_count if pos_count > 0 else 1
    xgb = XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=42, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    evaluate_model(xgb, X_test, y_test, "XGBoost")

if __name__ == "__main__":
    main()