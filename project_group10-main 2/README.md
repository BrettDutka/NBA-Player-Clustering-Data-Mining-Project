# NBA Player Clustering Analysis (Project Group 10)

CSCI-B365 Course Project

## Group Members
- Brett Dutka
- Yisakor Melke
- Nathan Fikes

## Project Overview
This project uses **K-means clustering** to group NBA players based on their stats across multiple seasons. 

The script loads cleaned data and all of the NBA player data and finds clusters based on their stats using the **Elbow Method** and **Silhouette Analysis**. It trains a final K-means mode, evaluates all of the clusters, and puts that information into visualizations which are saved in outputs folder.

## Main Script
pip install pandas numpy matplotlib seaborn scikit-learn

python clean_data.py

python nba_clustering.py
