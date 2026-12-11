import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(file_path):
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    
    # Drop non-predictive string columns (account names) and redundant flags
    cols_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud']
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')
    
    # One-hot encode the categorical 'type' column (e.g., CASH-OUT, TRANSFER)
    if 'type' in df.columns:
        df = pd.get_dummies(df, columns=['type'], drop_first=True)
        
    # Drop missing values if any exist
    df = df.dropna()
    
    # Separate features (X) and target label (isFraud)
    target_column = 'isFraud' if 'isFraud' in df.columns else df.columns[-1]
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Scale all continuous numerical columns
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Stratified Train-Test Split (maintains class imbalance ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    print(f"Fraud cases in test set: {y_test.sum()}")
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    load_and_preprocess_data("Data/PS_20174392719_1491204439457_log.csv")