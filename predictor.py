import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(layout="wide")
st.title("⚽ Football AI Betting System - COMPLETE PRO")

# ==============================
# LOAD DATA
# ==============================

league = st.selectbox("Select League", ["Premier League", "Liga MX"])
file_path = "data/premier_league.csv" if league == "Premier League" else "data/liga_mx.csv"

try:
    df = pd.read_csv(file_path)
except:
    st.warning("CSV not found. Using demo data.")
    df = pd.DataFrame({
        "HomeTeam": ["A","C","A","B"],
        "AwayTeam": ["B","D","D","C"],
        "FTHG": [2,1,3,0],
        "FTAG": [1,1,1,2],
        "HC": [6,4,7,3],
        "AC": [3,5,2,6],
        "HY": [2,3,1,4],
        "AY": [3,2,2,3],
        "HST": [5,4,6,2],
        "AST": [3,2,3,5]
    })

# ==============================
# TEAM SELECTION
# ==============================

teams = sorted(set(df["HomeTeam"]))
home_team = st.selectbox("Home Team", teams)
away_team = st.selectbox("Away Team", teams)

bankroll = st.number_input("Bankroll", value=1000.0)
odds_home = st.number_input("Odds Home Win", value=2.0)
use_kelly = st.checkbox("Use Half Kelly")

# ==============================
# ELO CALCULATION
# ==============================

elo_dict = {team: 1500 for team in teams}
K = 20

for _, row in df.iterrows():
    home = row["HomeTeam"]
    away = row["AwayTeam"]
    result = 1 if row["FTHG"] > row["FTAG"] else 0 if row["FTHG"] < row["FTAG"] else 0.5

    expected = 1 / (1 + 10 ** ((elo_dict[away] - elo_dict[home]) / 400))
    elo_dict[home] += K * (result - expected)
    elo_dict[away] += K * ((1 - result) - (1 - expected))

elo_home = elo_dict[home_team]
elo_away = elo_dict[away_team]
elo_factor = 1 + ((elo_home - elo_away) / 4000)

# ==============================
# TEAM AVERAGES
# ==============================

home_stats = df[df["HomeTeam"] == home_team]
away_stats = df[df["AwayTeam"] == away_team]

home_attack = home_stats["FTHG"].mean()
home_defense = home_stats["FTAG"].mean()
away_attack = away_stats["FTAG"].mean()
away_defense = away_stats["FTHG"].mean()

lambda_home = home_attack * away_defense * elo_factor
lambda_away = away_attack * home_defense / elo_factor

# ==============================
# SCORE MATRIX
# ==============================

max_goals = 6
matrix = np.zeros((max_goals, max_goals))

for i in range(max_goals):
    for j in range(max_goals):
        matrix[i,j] = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)

prob_home = np.sum(np.tril(matrix,-1))
prob_draw = np.sum(np.diag(matrix))
prob_away = np.sum(np.triu(matrix,1))

# ==============================
# SPECIAL MARKETS
# ==============================

over25 = sum(matrix[i,j] for i in range(max_goals) for j in range(max_goals) if i+j > 2)
btts = sum(matrix[i,j] for i in range(1,max_goals) for j in range(1,max_goals))

# Exact Score Top 5
flat_scores = [(f"{i}-{j}", matrix[i,j]) for i in range(max_goals) for j in range(max_goals)]
top5 = sorted(flat_scores, key=lambda x: x[1], reverse=True)[:5]

# Half-Time
lambda_home_ht = lambda_home * 0.45
lambda_away_ht = lambda_away * 0.45

matrix_ht = np.zeros((max_goals, max_goals))
for i in range(max_goals):
    for j in range(max_goals):
        matrix_ht[i,j] = poisson.pmf(i, lambda_home_ht) * poisson.pmf(j, lambda_away_ht)

prob_home_ht = np.sum(np.tril(matrix_ht,-1))
prob_draw_ht = np.sum(np.diag(matrix_ht))
prob_away_ht = np.sum(np.triu(matrix_ht,1))

# HT/FT example (Home/Home)
ht_ft_home_home = prob_home_ht * prob_home

# ==============================
# EVENTS
# ==============================

home_corners = home_stats["HC"].mean()
away_corners = away_stats["AC"].mean()
lambda_corners = home_corners + away_corners

home_cards = home_stats["HY"].mean()
away_cards = away_stats["AY"].mean()
lambda_cards = home_cards + away_cards

home_shots = home_stats["HST"].mean()
away_shots = away_stats["AST"].mean()
lambda_shots = home_shots + away_shots

# More corners probability
prob_home_more_corners = 1 / (1 + np.exp(-(home_corners - away_corners)))

# ==============================
# VALUE & STAKE
# ==============================

implied = 1 / odds_home
ev = (prob_home * odds_home) - 1

if use_kelly:
    kelly = ((odds_home - 1) * prob_home - (1 - prob_home)) / (odds_home - 1)
    stake = max(0, bankroll * kelly * 0.5)
else:
    stake = bankroll * 0.03 if ev > 0 else 0

decision = "🟢 BET" if ev > 0 else "🔴 NO BET"

# ==============================
# DISPLAY
# ==============================

st.subheader("📊 1X2")
col1,col2,col3 = st.columns(3)
col1.metric("Home", f"{prob_home:.2%}")
col2.metric("Draw", f"{prob_draw:.2%}")
col3.metric("Away", f"{prob_away:.2%}")

st.subheader("⚽ Totals & Specials")
st.metric("Over 2.5", f"{over25:.2%}")
st.metric("BTTS", f"{btts:.2%}")

st.subheader("🎯 Exact Score Top 5")
for score, prob in top5:
    st.write(f"{score} → {prob:.2%}")

st.subheader("⏱ Half Time")
col1,col2,col3 = st.columns(3)
col1.metric("HT Home", f"{prob_home_ht:.2%}")
col2.metric("HT Draw", f"{prob_draw_ht:.2%}")
col3.metric("HT Away", f"{prob_away_ht:.2%}")
st.metric("HT/FT Home/Home", f"{ht_ft_home_home:.2%}")

st.subheader("📈 Events")
col1,col2,col3 = st.columns(3)
col1.metric("Total Corners Exp", f"{lambda_corners:.2f}")
col2.metric("Total Cards Exp", f"{lambda_cards:.2f}")
col3.metric("Shots on Target Exp", f"{lambda_shots:.2f}")
st.metric("Home More Corners Prob", f"{prob_home_more_corners:.2%}")

st.subheader("💰 Value")
st.metric("EV", f"{ev:.3f}")
st.markdown(f"### Decision: {decision}")
st.markdown(f"Recommended Stake: {stake:.2f}")

st.subheader("🔥 Score Heatmap")
fig, ax = plt.subplots()
sns.heatmap(matrix, cmap="magma")
st.pyplot(fig)