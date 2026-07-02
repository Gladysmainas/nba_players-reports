import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import pickle

def train_winprob_model():
    """Train win probability prediction model"""
    
    print("=" * 60)
    print("TRAINING WIN PROBABILITY MODEL")
    print("=" * 60)
    
    print("\nLoading game features...")
    df = pd.read_csv('game_features_engineered.csv')
    
    # Select features
    feature_cols = ['FG_PCT', 'FT_PCT', 'THREES_MADE', 'DEF_EFF', 'BENCH_PTS', 'TO_RATE', 'REB_RATE', 'IS_HOME']
    
    # Clean data
    df_clean = df[feature_cols + ['WIN']].dropna()
    
    X = df_clean[feature_cols]
    y = df_clean['WIN']
    
    print(f"\nTraining data: {X.shape[0]} samples")
    print(f"Win rate: {y.mean()*100:.2f}%")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Gradient Boosting
    print("\n🤖 Training Gradient Boosting model...")
    model = GradientBoostingClassifier(
        n_estimators=100, 
        max_depth=5, 
        learning_rate=0.1, 
        random_state=42
    )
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
    with open('winprob_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('winprob_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n✓ Model saved: winprob_model.pkl")
    print(f"✓ Scaler saved: winprob_scaler.pkl")
    
    return model, scaler

if __name__ == '__main__':
    train_winprob_model()