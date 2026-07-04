import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="Smart Substitution Advisor",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Basketball court background
st.markdown("""
<style>
    /* Basketball court background */
    .stApp {
        background: linear-gradient(135deg, rgba(0, 0, 0, 0.65) 0%, rgba(0, 0, 0, 0.65) 100%),
                    url('https://images.unsplash.com/photo-1546519638-68711109d298?w=1500&h=800&fit=crop') center/cover fixed;
        background-attachment: fixed;
    }
    
    /* Welcome card */
    .welcome-card {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(20px);
        border: 2px solid rgba(251, 191, 36, 0.3);
        border-radius: 20px;
        padding: 60px 40px;
        text-align: center;
        max-width: 600px;
        margin: 50px auto;
    }
    
    .welcome-title {
        font-size: 3.5rem;
        font-weight: 900;
        background: linear-gradient(120deg, #fbbf24 0%, #f59e0b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 20px;
    }
    
    .welcome-subtitle {
        font-size: 1.3rem;
        color: #cbd5e1;
        margin-bottom: 30px;
        line-height: 1.6;
    }
    
    .analysis-container {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(15px);
        border: 1px solid rgba(251, 191, 36, 0.2);
        border-radius: 15px;
        padding: 40px;
        margin: 20px 0;
    }
    
    .step-header {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(120deg, #fbbf24 0%, #f59e0b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 25px;
    }
    
    .metric-box {
        background: rgba(251, 191, 36, 0.1);
        border-left: 4px solid #fbbf24;
        padding: 20px;
        border-radius: 8px;
        margin: 15px 0;
        color: #cbd5e1;
    }
    
    .decision-good {
        background: rgba(34, 197, 94, 0.1);
        border-left: 4px solid #22c55e;
        padding: 20px;
        border-radius: 8px;
        color: #cbd5e1;
    }
    
    .decision-warning {
        background: rgba(245, 158, 11, 0.1);
        border-left: 4px solid #f59e0b;
        padding: 20px;
        border-radius: 8px;
        color: #cbd5e1;
    }
    
    .decision-alert {
        background: rgba(239, 68, 68, 0.1);
        border-left: 4px solid #ef4444;
        padding: 20px;
        border-radius: 8px;
        color: #cbd5e1;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'page' not in st.session_state:
    st.session_state.page = 'welcome'
if 'selected_player' not in st.session_state:
    st.session_state.selected_player = None
if 'step' not in st.session_state:
    st.session_state.step = 1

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

# Load and optimize data
@st.cache_data
def load_data():
    player_df = pd.read_csv('player_features_engineered.csv')
    game_df = pd.read_csv('game_features_engineered.csv')
    
    # Keep only latest entry per player to speed up
    player_df = player_df.sort_values('GAME_DATE').drop_duplicates('PLAYER_NAME', keep='last')
    
    return player_df, game_df

# Load everything once
injury_model, injury_scaler, winprob_model, winprob_scaler = load_models()
player_features, game_features = load_data()

# ===== WELCOME PAGE =====
if st.session_state.page == 'welcome':
    st.markdown("""
    <div class="welcome-card">
        <div class="welcome-title">🏀 Smart Advisor</div>
        <div class="welcome-subtitle">
            Make intelligent decisions about your players.<br>
            <br>
            Reduce injuries. Maximize wins. Coach smarter.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("▶️ START ANALYSIS", use_container_width=True, key="start_btn"):
            st.session_state.page = 'player_select'
            st.rerun()

# ===== PLAYER SELECTION PAGE =====
elif st.session_state.page == 'player_select':
    st.markdown('<h1 style="text-align: center; color: #fbbf24; margin-bottom: 40px;">👇 Select A Player</h1>', unsafe_allow_html=True)
    
    players = sorted(player_features['PLAYER_NAME'].unique())
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        selected_player = st.selectbox("Choose a player:", players, label_visibility="collapsed")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔍 ANALYZE PLAYER", use_container_width=True, key="analyze_btn"):
            st.session_state.selected_player = selected_player
            st.session_state.page = 'analysis'
            st.session_state.step = 1
            st.rerun()

# ===== ANALYSIS PAGE =====
elif st.session_state.page == 'analysis':
    selected_player = st.session_state.selected_player
    step = st.session_state.step
    
    # Get player data (fast - already loaded)
    player_data = player_features[player_features['PLAYER_NAME'] == selected_player].iloc[0]
    
    # Calculate predictions
    injury_features = np.array([
        player_data['MIN_L5'], player_data['PTS_L5'], player_data['FGA_L5'],
        player_data['GAMES_L10'], player_data['CAREER_MIN'], player_data['BACK_TO_BACK']
    ]).reshape(1, -1)
    
    injury_features_scaled = injury_scaler.transform(injury_features)
    injury_risk = injury_model.predict_proba(injury_features_scaled)[0][1]
    
    game_sample = game_features.iloc[0]
    game_feature_cols = ['FG_PCT', 'FT_PCT', 'THREES_MADE', 'DEF_EFF', 'BENCH_PTS', 'TO_RATE', 'REB_RATE', 'IS_HOME']
    game_data = game_sample[game_feature_cols].values.reshape(1, -1)
    game_scaled = winprob_scaler.transform(game_data)
    win_prob = winprob_model.predict_proba(game_scaled)[0][1]
    
    # Determine decision
    if injury_risk > 0.5 and win_prob > 0.65:
        decision = "Rest Strategically"
        decision_color = "warning"
    elif injury_risk > 0.5:
        decision = "Rest Player"
        decision_color = "alert"
    elif win_prob > 0.65:
        decision = "Play Full Minutes"
        decision_color = "good"
    else:
        decision = "Monitor & Play"
        decision_color = "warning"
    
    # Step 1: Injury Risk
    if step == 1:
        st.markdown(f'<h2 class="step-header">Step 1: Injury Risk Assessment</h2>', unsafe_allow_html=True)
        st.markdown(f'<p style="color: #cbd5e1; font-size: 1.1rem;">Analyzing {selected_player}...</p>', unsafe_allow_html=True)
        
        st.markdown('<div class="analysis-container">', unsafe_allow_html=True)
        
        # Risk gauge
        fig_risk = go.Figure(data=[
            go.Indicator(
                mode="gauge+number",
                value=injury_risk*100,
                title={'text': "Injury Risk %"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkred"},
                    'steps': [
                        {'range': [0, 25], 'color': "#22c55e"},
                        {'range': [25, 50], 'color': "#f59e0b"},
                        {'range': [50, 100], 'color': "#ef4444"}
                    ]
                }
            )
        ])
        fig_risk.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#cbd5e1'))
        st.plotly_chart(fig_risk, use_container_width=True)
        
        # Risk details
        st.markdown(f"""
        <div class="metric-box">
            <h3 style="color: #fbbf24; margin-top: 0;">📊 Performance Metrics</h3>
            <p><b>Average Minutes (Last 5 Games):</b> {player_data['MIN_L5']:.1f}</p>
            <p><b>Average Points (Last 5 Games):</b> {player_data['PTS_L5']:.1f}</p>
            <p><b>Back-to-Back Games:</b> {'Yes ⚠️' if player_data['BACK_TO_BACK'] else 'No ✓'}</p>
            <p><b>Career Minutes:</b> {player_data['CAREER_MIN']:.0f}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("▶️ NEXT: Win Probability", use_container_width=True, key="next_1"):
                st.session_state.step = 2
                st.rerun()
        
        if st.button("↩️ Back", key="back_1"):
            st.session_state.page = 'player_select'
            st.rerun()
    
    # Step 2: Win Probability
    elif step == 2:
        st.markdown(f'<h2 class="step-header">Step 2: Win Probability Impact</h2>', unsafe_allow_html=True)
        st.markdown(f'<p style="color: #cbd5e1; font-size: 1.1rem;">How {selected_player} affects team wins...</p>', unsafe_allow_html=True)
        
        st.markdown('<div class="analysis-container">', unsafe_allow_html=True)
        
        # Win probability gauge
        fig_win = go.Figure(data=[
            go.Indicator(
                mode="gauge+number",
                value=win_prob*100,
                title={'text': "Win Probability %"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkgreen"},
                    'steps': [
                        {'range': [0, 50], 'color': "#ef4444"},
                        {'range': [50, 65], 'color': "#f59e0b"},
                        {'range': [65, 100], 'color': "#22c55e"}
                    ]
                }
            )
        ])
        fig_win.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#cbd5e1'))
        st.plotly_chart(fig_win, use_container_width=True)
        
        # Impact analysis
        impact_reduction = 0.15
        prob_with_sub = win_prob * (1 - impact_reduction)
        
        st.markdown(f"""
        <div class="metric-box">
            <h3 style="color: #fbbf24; margin-top: 0;">⚡ Substitution Impact</h3>
            <p><b>With {selected_player}:</b> {win_prob*100:.1f}% win probability</p>
            <p><b>With Substitute:</b> {prob_with_sub*100:.1f}% win probability</p>
            <p><b>Impact Loss:</b> {(win_prob - prob_with_sub)*100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("▶️ NEXT: Final Decision", use_container_width=True, key="next_2"):
                st.session_state.step = 3
                st.rerun()
        
        if st.button("↩️ Back", key="back_2"):
            st.session_state.step = 1
            st.rerun()
    
    # Step 3: Final Decision & Chart
    elif step == 3:
        st.markdown(f'<h2 class="step-header">Step 3: Coaching Decision</h2>', unsafe_allow_html=True)
        
        st.markdown('<div class="analysis-container">', unsafe_allow_html=True)
        
        # Decision box
        if decision_color == "good":
            decision_html = f"""
            <div class="decision-good">
                <h3 style="color: #22c55e; margin-top: 0;">✅ {decision}</h3>
                <p>This player is healthy and critical for wins. Play full minutes.</p>
            </div>
            """
        elif decision_color == "alert":
            decision_html = f"""
            <div class="decision-alert">
                <h3 style="color: #ef4444; margin-top: 0;">🛏️ {decision}</h3>
                <p>High injury risk. Preserve this player's health for playoff games.</p>
            </div>
            """
        else:
            decision_html = f"""
            <div class="decision-warning">
                <h3 style="color: #f59e0b; margin-top: 0;">⏱️ {decision}</h3>
                <p>Balance risk and reward with strategic rotation.</p>
            </div>
            """
        
        st.markdown(decision_html, unsafe_allow_html=True)
        
        # Playing time chart
        st.markdown(f"<h4 style='color: #fbbf24; margin-top: 30px;'>📊 Recommended Playing Time</h4>", unsafe_allow_html=True)
        
        if decision == "Play Full Minutes":
            minutes_allocation = [35, 8, 5]
            labels = ['Main Rotation', 'Bench Time', 'Rest']
            colors = ['#22c55e', '#f59e0b', '#ef4444']
        elif decision == "Rest Player":
            minutes_allocation = [0, 15, 33]
            labels = ['Playing', 'Bench (Backup)', 'Full Rest']
            colors = ['#ef4444', '#f59e0b', '#22c55e']
        else:
            minutes_allocation = [20, 12, 16]
            labels = ['Rotation', 'Strategic Rest', 'Bench']
            colors = ['#fbbf24', '#f59e0b', '#ef4444']
        
        # Bar chart
        fig_time = go.Figure(data=[
            go.Bar(x=labels, y=minutes_allocation, marker=dict(color=colors), text=minutes_allocation, textposition='auto')
        ])
        
        fig_time.update_layout(
            title=f"Recommended Game Minutes for {selected_player}",
            xaxis_title="Game Phase",
            yaxis_title="Minutes",
            height=400,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0.1)',
            font=dict(color='#cbd5e1'),
            showlegend=False
        )
        
        st.plotly_chart(fig_time, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Navigation
        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            if st.button("↩️ Back", use_container_width=True, key="back_3"):
                st.session_state.step = 2
                st.rerun()
        with col2:
            if st.button("🏀 New Player", use_container_width=True, key="new_player"):
                st.session_state.page = 'player_select'
                st.session_state.step = 1
                st.rerun()
        with col3:
            if st.button("🏠 Home", use_container_width=True, key="home"):
                st.session_state.page = 'welcome'
                st.session_state.step = 1
                st.rerun()