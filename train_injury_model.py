import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import pickle

def train_injury_model():
    """Train injury risk prediction model"""
    
    print("=" * 60)
    print("TRAINING INJURY RISK MODEL")
    print("=" * 60)
    
    print("\nLoading player features...")
    df = pd.read_csv('player_features_engineered.csv')
    
    # Select features
    feature_cols = ['MIN_L5', 'PTS_L5', 'FGA_L5', 'GAMES_L10', 'CAREER_MIN', 'BACK_TO_BACK']
    
    # Clean data
    df_clean = df[feature_cols + ['INJURY_RISK']].dropna()
    
    X = df_clean[feature_cols]
    y = df_clean['INJURY_RISK']
    
    print(f"\nTraining data: {X.shape[0]} samples")
    print(f"Injury rate: {y.mean()*100:.2f}%")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    print("\n🤖 Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    print(f"\n✓ MODEL PERFORMANCE:")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    print(f"  PR-AUC: {pr_auc:.4f}")
    
    # Feature importance
    print(f"\n📊 TOP FEATURES:")
    for feat, imp in sorted(zip(feature_cols, model.feature_importances_), key=lambda x: x[1], reverse=True):
        print(f"  {feat}: {imp:.4f}")
    
    # Save model
    with open('injury_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('injury_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n✓ Model saved: injury_model.pkl")
    print(f"✓ Scaler saved: injury_scaler.pkl")
    
    return model, scaler

if __name__ == '__main__':
    train_injury_model()