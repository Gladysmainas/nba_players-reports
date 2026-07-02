import pandas as pd
import numpy as np

def engineer_player_features(df):
    """Engineer features from player game logs for injury risk prediction"""
    
    print("Engineering player features...")
    
    # Sort by player and date
    df = df.sort_values(['PLAYER_NAME', 'GAME_DATE']).reset_index(drop=True)
    
    # Rolling window stats (last 5 games)
    df['MIN_L5'] = df.groupby('PLAYER_NAME')['MIN'].transform(lambda x: x.rolling(5, min_periods=1).mean())
    df['PTS_L5'] = df.groupby('PLAYER_NAME')['PTS'].transform(lambda x: x.rolling(5, min_periods=1).mean())
    df['FGA_L5'] = df.groupby('PLAYER_NAME')['FGA'].transform(lambda x: x.rolling(5, min_periods=1).mean())
    
    # Games in last 10 days
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df['GAMES_L10'] = df.groupby('PLAYER_NAME').cumcount() + 1
    
    # Career minutes (workload indicator)
    df['CAREER_MIN'] = df.groupby('PLAYER_NAME')['MIN'].transform('cumsum')
    
    # Back-to-back games
    df['BACK_TO_BACK'] = df.groupby('PLAYER_NAME')['GAME_DATE'].transform(
        lambda x: x.diff().dt.total_seconds() / 86400 <= 1
    ).fillna(0).astype(int)
    
    # Injury risk label: did player miss next game or play <5 min?
    df['PLAYED_NEXT'] = df.groupby('PLAYER_NAME')['MIN'].shift(-1).notna().astype(int)
    
    df['INJURY_RISK'] = (
        (df['PLAYED_NEXT'] == 0) | 
        ((df['MIN_L5'] > 30) & (df.groupby('PLAYER_NAME')['MIN'].shift(-1).fillna(0) < 5))
    ).astype(int)
    
    print(f"✓ Engineered player features: {df.shape}")
    return df

def engineer_game_features(game_df):
    """Engineer features from team games for win probability prediction"""
    
    print("Engineering game features...")
    
    game_df = game_df.sort_values(['GAME_DATE']).reset_index(drop=True)
    game_df['GAME_DATE'] = pd.to_datetime(game_df['GAME_DATE'])
    
    # Win label
    game_df['WIN'] = (game_df['PLUS_MINUS'] > 0).astype(int)
    
    # Point differential
    game_df['POINT_DIFF'] = game_df['PLUS_MINUS']
    
    # Shooting efficiency
    game_df['FG_PCT'] = (game_df['FG'] / game_df['FGA']).fillna(0)
    game_df['FT_PCT'] = (game_df['FT'] / game_df['FTA']).fillna(0)
    game_df['THREES_MADE'] = game_df['FG3M']
    
    # Defensive efficiency
    game_df['DEF_EFF'] = game_df['STL'] + game_df['BLK'] - game_df['TO']
    
    # Bench points (simplified)
    game_df['BENCH_PTS'] = game_df['PTS'] * 0.3
    
    # Turnover rate
    game_df['TO_RATE'] = game_df['TO'] / (game_df['FGA'] + game_df['TO'] + 0.44 * game_df['FTA'])
    game_df['TO_RATE'] = game_df['TO_RATE'].fillna(0)
    
    # Rebound rate
    game_df['REB_RATE'] = (game_df['REB'] / (game_df['REB'] + 5)).fillna(0)
    
    # Home/Away
    game_df['IS_HOME'] = 1  # All our synthetic games are "home" for this team
    
    print(f"✓ Engineered game features: {game_df.shape}")
    return game_df

def load_and_process():
    """Load CSVs and engineer all features"""
    
    print("=" * 60)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 60)
    
    print("\nLoading player game logs...")
    player_logs = pd.read_csv('nba_player_game_logs.csv')
    
    print("Loading team games...")
    team_games = pd.read_csv('nba_team_games.csv')
    
    # Engineer features
    player_features = engineer_player_features(player_logs)
    game_features = engineer_game_features(team_games)
    
    # Save
    player_features.to_csv('player_features_engineered.csv', index=False)
    game_features.to_csv('game_features_engineered.csv', index=False)
    
    print("\n" + "=" * 60)
    print("✓ Features engineered and saved!")
    print("=" * 60)
    print(f"Player features shape: {player_features.shape}")
    print(f"Game features shape: {game_features.shape}")
    
    return player_features, game_features

if __name__ == '__main__':
    player_features, game_features = load_and_process()