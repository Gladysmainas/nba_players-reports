import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

def generate_synthetic_player_data():
    """Generate realistic synthetic NBA player game logs"""
    
    print("Generating synthetic player data...")
    
    # NBA players (top 100)
    players = [
        'LeBron James', 'Luka Doncic', 'Kevin Durant', 'Stephen Curry', 'Giannis Antetokounmpo',
        'Jayson Tatum', 'Joel Embiid', 'Shai Gilgeous-Alexander', 'Nikola Jokic', 'Damian Lillard',
        'Kawhi Leonard', 'Anthony Davis', 'Tyrese Haliburton', 'Donovan Mitchell', 'Devin Booker',
        'Kyrie Irving', 'Jimmy Butler', 'Bam Adebayo', 'Kristaps Porzingis', 'Derrick Jones Jr',
        'Alperen Sengun', 'Paolo Banchero', 'Scottie Barnes', 'Jamal Murray', 'Chris Paul',
        'Deray DeRozan', 'Zach LaVine', 'Lauri Markkanen', 'Brandon Ingram', 'CJ McCollum',
        'Damian Jones', 'Kel Murray', 'Marcus Smart', 'Jrue Holiday', 'Patrick Beverley',
        'Austin Reaves', 'Rui Hachimura', 'JG Green', 'Jarace Walker', 'Tyrese Martin',
        'Dyson Daniels', 'Ron Holland', 'Matas Buzelis', 'Donovan Clingan', 'Tidjane Salaun',
        'Matas Vipers', 'Nikola Topicic', 'Javon Bennett', 'Bobi Kleber', 'Daniel Gafford',
        'Jock Landale', 'Derrick Lively', 'Onyeka Okongwu', 'Caleb Martin', 'Grant Williams',
        'Cole Anthony', 'Vit Krejci', 'Tony Bradley', 'Jeremiah Martin', 'Tyler Smith',
        'Terance Mann', 'Kenrich Williams', 'Nassir Little', 'Trey Lyles', 'Saddiq Bey',
        'Gary Harris', 'Bruce Brown', 'Nic Claxton', 'Nicolas Batum', 'Jaylen Brown',
        'Derrick White', 'Al Horford', 'Cristaps Porzingis', 'Malik Monk', 'Ben Simmons',
        'Mikal Bridges', 'Lonzo Ball', 'Ayo Dosunmu', 'Nikola Vucevic', 'Jonas Valanciunas',
        'Hassan Whiteside', 'Robert Williams', 'JJJ Jackson', 'Jarrett Allen', 'Brook Lopez'
    ]
    
    # Create game logs
    all_logs = []
    start_date = datetime(2023, 10, 1)
    
    for player_id, player_name in enumerate(players[:50], start=1):  # 50 players
        # Each player plays ~70 games in season
        games_played = np.random.randint(60, 82)
        
        for game_num in range(games_played):
            game_date = start_date + timedelta(days=game_num)
            
            # Realistic stats
            minutes = np.random.normal(32, 8)  # avg 32 min, std 8
            minutes = np.clip(minutes, 5, 48)  # 5-48 min range
            
            points = np.random.normal(20, 8)  # avg 20 pts
            points = np.clip(points, 0, 60)
            
            fga = np.random.normal(15, 5)  # field goal attempts
            fga = np.clip(fga, 0, 40)
            
            fgm = fga * np.random.uniform(0.35, 0.50)  # 35-50% FG%
            
            reb = np.random.normal(6, 3)
            ast = np.random.normal(4, 2)
            stl = np.random.normal(1.5, 1)
            blk = np.random.normal(1, 1)
            to = np.random.poisson(2)
            
            log_entry = {
                'GAME_DATE': game_date.strftime('%Y-%m-%d'),
                'PLAYER_ID': player_id,
                'PLAYER_NAME': player_name,
                'MIN': round(minutes, 1),
                'PTS': round(points, 0),
                'FGM': round(fgm, 0),
                'FGA': round(fga, 0),
                'FG3M': round(fgm * 0.3, 0),  # 30% of FGM are 3s
                'FT': round(np.random.normal(4, 2), 0),
                'FTA': round(np.random.normal(5, 2), 0),
                'REB': round(reb, 0),
                'AST': round(ast, 0),
                'STL': round(stl, 0),
                'BLK': round(blk, 0),
                'TO': to
            }
            all_logs.append(log_entry)
    
    df = pd.DataFrame(all_logs)
    df.to_csv('nba_player_game_logs.csv', index=False)
    print(f"✓ Generated {len(df)} player game records")
    
    return df

def generate_synthetic_team_data():
    """Generate realistic synthetic NBA team game stats"""
    
    print("Generating synthetic team data...")
    
    teams = ['LAL', 'LAC', 'GSW', 'DEN', 'PHX', 'BOS', 'MIA', 'MIL', 'NYK', 'PHI',
             'ATL', 'CHI', 'DAL', 'HOU', 'MEM', 'OKC', 'POR', 'SAC', 'SAS', 'TOR',
             'CLE', 'DET', 'IND', 'NOP', 'ORL', 'WAS', 'CHA', 'BRK', 'TOR', 'UTA']
    
    all_games = []
    start_date = datetime(2023, 10, 1)
    game_id = 1
    
    # Generate ~1200 games (30 teams * 82 games / 2)
    for day_offset in range(200):
        game_date = start_date + timedelta(days=day_offset)
        
        # Random games each day
        num_games_today = np.random.randint(2, 6)
        
        for _ in range(num_games_today):
            home_team = np.random.choice(teams)
            away_team = np.random.choice([t for t in teams if t != home_team])
            
            # Realistic scoring
            home_pts = np.random.normal(110, 12)
            away_pts = np.random.normal(107, 12)
            
            home_win = home_pts > away_pts
            
            game_entry = {
                'GAME_ID': game_id,
                'GAME_DATE': game_date.strftime('%Y-%m-%d'),
                'HOME_TEAM_ID': teams.index(home_team),
                'AWAY_TEAM_ID': teams.index(away_team),
                'TEAM_NAME': home_team,
                'TEAM_ID': teams.index(home_team),
                'PTS': round(home_pts, 0),
                'FG': round(home_pts / 2.5, 0),  # rough conversion
                'FGA': round(home_pts / 2.2, 0),
                'FG3M': round(np.random.normal(12, 4), 0),
                'FT': round(np.random.normal(16, 5), 0),
                'FTA': round(np.random.normal(20, 6), 0),
                'REB': round(np.random.normal(45, 5), 0),
                'AST': round(np.random.normal(26, 4), 0),
                'STL': round(np.random.normal(8, 2), 0),
                'BLK': round(np.random.normal(6, 2), 0),
                'TO': np.random.poisson(15),
                'PLUS_MINUS': round(home_pts - away_pts, 0),
                'WL': 'W' if home_win else 'L'
            }
            all_games.append(game_entry)
            game_id += 1
    
    df = pd.DataFrame(all_games)
    df.to_csv('nba_team_games.csv', index=False)
    print(f"✓ Generated {len(df)} team game records")
    
    return df

if __name__ == '__main__':
    print("=" * 60)
    print("AQX SPORTS ANALYTICS: Synthetic NBA Data Generator")
    print("=" * 60)
    
    player_data = generate_synthetic_player_data()
    team_data = generate_synthetic_team_data()
    
    print("\n" + "=" * 60)
    print("✓ Synthetic data generation complete!")
    print("=" * 60)