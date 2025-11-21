import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path
import numpy as np

MODEL_PATH = Path("app/fraud_model.joblib")
DATA_PATH = Path("data/fraud_oracle.csv")

def train_and_save_model():
    # Load dataset
    fraud_df = pd.read_csv(DATA_PATH)
    print(f"Dataset loaded: {fraud_df.shape}")
    
    # Drop identifier columns
    fraud_df = fraud_df.drop(['PolicyNumber', 'RepNumber'], axis=1, errors='ignore')
    
    # Handle missing values
    fraud_df = fraud_df.dropna()
    
    # Separate features and target
    X = fraud_df.drop('FraudFound_P', axis=1)
    y = fraud_df['FraudFound_P']
    
    # Convert ALL categorical columns to numeric using LabelEncoder
    label_encoders = {}
    X_encoded = X.copy()
    
    for column in X_encoded.columns:
        if X_encoded[column].dtype == 'object':
            le = LabelEncoder()
            X_encoded[column] = le.fit_transform(X_encoded[column].astype(str))
            label_encoders[column] = le
            print(f"Encoded {column}: {len(le.classes_)} categories")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Calculate accuracy
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"Train accuracy: {train_score:.4f}")
    print(f"Test accuracy: {test_score:.4f}")
    
    # Save model and encoders
    model_data = {
        'model': model,
        'label_encoders': label_encoders,
        'feature_columns': list(X.columns)
    }
    
    joblib.dump(model_data, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    
    return model_data

def load_model():
    if not MODEL_PATH.exists():
        print("Training new model...")
        return train_and_save_model()
    
    model_data = joblib.load(MODEL_PATH)
    print("Model loaded successfully")
    return model_data

if __name__ == "__main__":
    load_model()
#TRYEXCEPT