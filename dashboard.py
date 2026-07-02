import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

# Page config
st.set_page_config(
    page_title="Smart Substitution Advisor",
    page_icon="🏀",
    layout="wide"
)

# Load models
@st.cache_resource
def load_models():
    with open('injury_model.pkl', 'rb') as f:
        injury_model = pickle.load(f)
    with open('injury_scaler.pkl', 'rb') as f:
        injury_scaler = pickle.load(f)
    
    with open('winprob_model.pkl', 'rb') as f:
        winprob_model = pickle.load(f)
    with open('winprob_scaler.pkl', 'rb') as f:
        winprob_scaler = pickle.load(f)
    
    return injury_model, injury_scaler, winprob_model, winprob_scaler

# Load data
@st.cache_data
def load_data():
    player_features = pd.read_csv('player_features_engineered.csv')
    game_features = pd.read_csv('game_features_engineered.csv')
    return player_features, game_features

# Title and header
st.title("🏀 Smart Substitution Advisor")
st.markdown("**AQX Sports Analytics Data Bowl #2**")
st.markdown("AI-powered injury risk & win probability predictions for NBA teams")
st.markdown("---")

# Load models and data
injury_model, injury_scaler, winprob_model, winprob_scaler = load_models()
player_features, game_features = load_data()

# Sidebar: Player Selection
st.sidebar.markdown("## 🎯 Player Selection")
players = sorted(player_features['PLAYER_NAME'].unique())
selected_player = st.sidebar.selectbox("Select a Player:", players)

# Get latest player data
player_data = player_features[player_features['PLAYER_NAME'] == selected_player].iloc[-1]

# Main dashboard
col1, col2 = st.columns(2)

# ===== COLUMN 1: INJURY RISK =====
with col1:
    st.markdown("### 🚨 Injury Risk Assessment")
    
    # Prepare injury features
    injury_features = np.array([
        player_data['MIN_L5'],
        player_data['PTS_L5'],
        player_data['FGA_L5'],
        player_data['GAMES_L10'],
        player_data['CAREER_MIN'],
        player_data['BACK_TO_BACK']
    ]).reshape(1, -1)
    
    # Scale and predict
    injury_features_scaled = injury_scaler.transform(injury_features)
    injury_risk = injury_model.predict_proba(injury_features_scaled)[0][1]
    
    # Color coding
    if injury_risk < 0.25:
        risk_level = "🟢 LOW"
        color = "green"
    elif injury_risk < 0.5:
        risk_level = "🟡 MODERATE"
        color = "orange"
    else:
        risk_level = "🔴 HIGH"
        color = "red"
    
    # Display metric
    st.metric(
        label="Injury Risk Probability",
        value=f"{injury_risk*100:.1f}%",
        delta=risk_level
    )
    
    # Stats breakdown
    st.markdown("#### 📊 Recent Performance (Last 5 Games)")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Avg Minutes", f"{player_data['MIN_L5']:.1f}")
        st.metric("Back-to-Back", "Yes" if player_data['BACK_TO_BACK'] else "No")
    with col_b:
        st.metric("Avg Points", f"{player_data['PTS_L5']:.1f}")
        st.metric("Career Minutes", f"{player_data['CAREER_MIN']:.0f}")
    
    # Recommendation
    st.markdown("#### 💡 Recommendation")
    if injury_risk > 0.5:
        st.error("⚠️ **REST RECOMMENDED** - High injury risk detected. Consider reducing minutes or sitting out the next game.")
    elif injury_risk > 0.25:
        st.warning("⚠️ **MONITOR CLOSELY** - Moderate risk. Watch for fatigue and performance decline.")
    else:
        st.success("✅ **AVAILABLE** - Low injury risk. Player is fit for full minutes.")

# ===== COLUMN 2: WIN PROBABILITY =====
with col2:
    st.markdown("### 📊 Win Probability Impact")
    
    # Get latest game features
    game_sample = game_features.iloc[-1]
    
    game_feature_cols = ['FG_PCT', 'FT_PCT', 'THREES_MADE', 'DEF_EFF', 'BENCH_PTS', 'TO_RATE', 'REB_RATE', 'IS_HOME']
    game_data = game_sample[game_feature_cols].values.reshape(1, -1)
    
    # Scale and predict
    game_scaled = winprob_scaler.transform(game_data)
    win_prob = winprob_model.predict_proba(game_scaled)[0][1]
    
    # Display metric
    st.metric(
        label="Current Win Probability",
        value=f"{win_prob*100:.1f}%"
    )
    
    # Impact analysis
    st.markdown("#### 🎯 Substitution Impact")
    impact_reduction = 0.15  # 15% impact if player out
    prob_with_sub = win_prob * (1 - impact_reduction)
    
    col_c, col_d = st.columns(2)
    with col_c:
        st.metric("With Player", f"{win_prob*100:.1f}%")
    with col_d:
        st.metric("With Substitute", f"{prob_with_sub*100:.1f}%")
    
    # Decision matrix
    st.markdown("#### 🔄 Substitution Strategy")
    
    if injury_risk > 0.5 and win_prob > 0.65:
        st.warning("⚠️ **TOUGH CALL** - High injury risk BUT critical for wins (>65%). Consider strategic 4-minute rest periods instead of benching.")
        recommendation = "Strategic Rest Periods"
    elif injury_risk > 0.5 and win_prob <= 0.65:
        st.success("✅ **EASY DECISION** - Rest the player. Team can still win with substitute.")
        recommendation = "Rest This Player"
    elif injury_risk <= 0.25 and win_prob > 0.65:
        st.success("✅ **KEEP PLAYING** - Low injury risk + high win impact. Play full minutes.")
        recommendation = "Play Full Minutes"
    else:
        st.info("ℹ️ **BALANCED APPROACH** - Moderate risk & moderate win impact. Play with caution, monitor closely.")
        recommendation = "Monitor & Play"
    
    st.markdown(f"**Decision: {recommendation}**")

# Footer
st.markdown("---")
st.markdown("""
### 📋 About This Tool

**AQX Sports Analytics Data Bowl #2**

This dashboard combines two machine learning models:
1. **Injury Risk Model** - Predicts player injury probability based on workload
2. **Win Probability Model** - Estimates team win chances based on game stats

**Use Cases:**
- 🩺 Reduce player injuries through smart rest management
- 🏆 Maximize wins by optimizing substitution timing
- 📊 Data-driven coaching decisions

**Data:** NBA 2023-24 Season Statistics
""")