import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import os
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

# Create output directory
os.makedirs('results', exist_ok=True)
print("Results will be saved to: results/ folder")

# Load the dataset
print("Loading dataset...")
try:
    # This assumes you have downloaded the US-Accidents dataset from Kaggle
    df = pd.read_csv('US_Accidents_Dec21_updated.csv')
    print(f"Dataset shape: {df.shape}")
except FileNotFoundError:
    print("Dataset not found. Please download US_Accidents_Dec21_updated.csv from Kaggle")
    print("Link: https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents")
    exit()

# Display basic information
print("\nDataset Info:")
print(df.head())
print("\nColumn names and types:")
print(df.dtypes)
print(f"\nMissing values:\n{df.isnull().sum()}")

# ============================================================
# 1. DATA PREPROCESSING
# ============================================================
print("\n" + "="*60)
print("DATA PREPROCESSING")
print("="*60)

# Convert datetime columns
df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')
df = df.dropna(subset=['Start_Time'])

# Extract time-based features
df['Hour'] = df['Start_Time'].dt.hour
df['Day_of_Week'] = df['Start_Time'].dt.day_name()
df['Month'] = df['Start_Time'].dt.month
df['Month_Name'] = df['Start_Time'].dt.month_name()
df['Year'] = df['Start_Time'].dt.year
df['Time_of_Day'] = pd.cut(df['Hour'], 
                            bins=[0, 6, 12, 18, 24], 
                            labels=['Night (0-6)', 'Morning (6-12)', 'Afternoon (12-18)', 'Evening (18-24)'],
                            right=False)

# Handle missing values
print(f"\nHandling missing values...")
weather_cols = ['Weather_Condition', 'Temperature(F)', 'Humidity(%)', 'Pressure(in)', 'Wind_Speed(mph)']
for col in weather_cols:
    if col in df.columns:
        if col == 'Weather_Condition':
            df[col].fillna('Unknown', inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

# Fill road-related columns
road_cols = ['Street', 'City', 'County', 'State']
for col in road_cols:
    if col in df.columns:
        df[col].fillna('Unknown', inplace=True)

# ============================================================
# 2. ANALYSIS BY WEATHER CONDITIONS
# ============================================================
print("\n" + "="*60)
print("ANALYSIS BY WEATHER CONDITIONS")
print("="*60)

weather_analysis = df['Weather_Condition'].value_counts().head(10)
print("\nTop 10 Weather Conditions during accidents:")
print(weather_analysis)

# ============================================================
# 3. ANALYSIS BY ROAD CONDITIONS
# ============================================================
print("\n" + "="*60)
print("ANALYSIS BY ROAD CONDITIONS")
print("="*60)

road_condition_cols = ['Bump', 'Crossing', 'Give_Way', 'Junction', 'No_Exit', 'Railway', 
                       'Roundabout', 'Station', 'Stop', 'Traffic_Calming', 'Traffic_Signal']

road_conditions_impact = {}
for col in road_condition_cols:
    if col in df.columns:
        road_conditions_impact[col] = df[col].sum()

road_conditions_df = pd.DataFrame(list(road_conditions_impact.items()), 
                                  columns=['Road_Feature', 'Accident_Count'])
road_conditions_df = road_conditions_df.sort_values('Accident_Count', ascending=False)
print("\nAccidents by Road Features Present:")
print(road_conditions_df)

# ============================================================
# 4. ANALYSIS BY TIME OF DAY
# ============================================================
print("\n" + "="*60)
print("ANALYSIS BY TIME OF DAY")
print("="*60)

time_analysis = df['Time_of_Day'].value_counts().sort_index()
print("\nAccidents by Time of Day:")
print(time_analysis)

hourly_analysis = df['Hour'].value_counts().sort_index()
print("\nAccidents by Hour of Day:")
print(hourly_analysis.head(10))

# ============================================================
# 5. ACCIDENT SEVERITY ANALYSIS
# ============================================================
print("\n" + "="*60)
print("ACCIDENT SEVERITY ANALYSIS")
print("="*60)

if 'Severity' in df.columns:
    severity_analysis = df['Severity'].value_counts()
    print("\nAccidents by Severity Level:")
    print(severity_analysis)
    
    # Severity by weather
    print("\nAverage Severity by Weather Condition:")
    severity_weather = df.groupby('Weather_Condition')['Severity'].mean().sort_values(ascending=False).head(10)
    print(severity_weather)
    
    # Severity by time of day
    print("\nAccidents by Time of Day and Severity:")
    print(pd.crosstab(df['Time_of_Day'], df['Severity']))

# ============================================================
# 6. GEOGRAPHIC ANALYSIS (HOTSPOTS)
# ============================================================
print("\n" + "="*60)
print("GEOGRAPHIC ANALYSIS - ACCIDENT HOTSPOTS")
print("="*60)

# Top cities
top_cities = df['City'].value_counts().head(10)
print("\nTop 10 Cities with Most Accidents:")
print(top_cities)

# Top states
top_states = df['State'].value_counts().head(10)
print("\nTop 10 States with Most Accidents:")
print(top_states)

# Geographic heatmap data (Latitude, Longitude)
if 'Start_Lat' in df.columns and 'Start_Lng' in df.columns:
    location_data = df[['Start_Lat', 'Start_Lng']].dropna()
    print(f"\nGeo-coordinates available: {len(location_data)} records")

# ============================================================
# 7. VISUALIZATIONS
# ============================================================
print("\n" + "="*60)
print("GENERATING VISUALIZATIONS")
print("="*60)

# 1. Accidents by Time of Day
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Accidents by Time of Day
time_counts = df['Time_of_Day'].value_counts().sort_index()
axes[0, 0].bar(range(len(time_counts)), time_counts.values, color='steelblue', edgecolor='black')
axes[0, 0].set_xticks(range(len(time_counts)))
axes[0, 0].set_xticklabels(time_counts.index, rotation=45)
axes[0, 0].set_ylabel('Number of Accidents', fontsize=12)
axes[0, 0].set_title('Accidents by Time of Day', fontsize=14, fontweight='bold')
axes[0, 0].grid(axis='y', alpha=0.3)

# Plot 2: Hourly Distribution
hourly = df['Hour'].value_counts().sort_index()
axes[0, 1].plot(hourly.index, hourly.values, marker='o', linewidth=2, markersize=6, color='darkred')
axes[0, 1].fill_between(hourly.index, hourly.values, alpha=0.3, color='red')
axes[0, 1].set_xlabel('Hour of Day', fontsize=12)
axes[0, 1].set_ylabel('Number of Accidents', fontsize=12)
axes[0, 1].set_title('Hourly Distribution of Accidents', fontsize=14, fontweight='bold')
axes[0, 1].set_xticks(range(0, 24, 2))
axes[0, 1].grid(alpha=0.3)

# Plot 3: Top 10 Weather Conditions
weather_top = df['Weather_Condition'].value_counts().head(10)
axes[1, 0].barh(range(len(weather_top)), weather_top.values, color='teal', edgecolor='black')
axes[1, 0].set_yticks(range(len(weather_top)))
axes[1, 0].set_yticklabels(weather_top.index, fontsize=10)
axes[1, 0].set_xlabel('Number of Accidents', fontsize=12)
axes[1, 0].set_title('Top 10 Weather Conditions During Accidents', fontsize=14, fontweight='bold')
axes[1, 0].grid(axis='x', alpha=0.3)

# Plot 4: Top 10 Cities
cities_top = df['City'].value_counts().head(10)
axes[1, 1].barh(range(len(cities_top)), cities_top.values, color='orange', edgecolor='black')
axes[1, 1].set_yticks(range(len(cities_top)))
axes[1, 1].set_yticklabels(cities_top.index, fontsize=10)
axes[1, 1].set_xlabel('Number of Accidents', fontsize=12)
axes[1, 1].set_title('Top 10 Accident Hotspot Cities', fontsize=14, fontweight='bold')
axes[1, 1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('results/traffic_analysis_1.png', dpi=300, bbox_inches='tight')
print("Saved: results/traffic_analysis_1.png")
plt.show()

# 2. Road Features Impact
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Road features bar chart
road_features = road_conditions_df.head(8)
axes[0].barh(range(len(road_features)), road_features['Accident_Count'].values, 
             color='crimson', edgecolor='black')
axes[0].set_yticks(range(len(road_features)))
axes[0].set_yticklabels(road_features['Road_Feature'].values)
axes[0].set_xlabel('Number of Accidents', fontsize=12)
axes[0].set_title('Impact of Road Features on Accidents', fontsize=14, fontweight='bold')
axes[0].grid(axis='x', alpha=0.3)

# Day of Week analysis
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_counts = df['Day_of_Week'].value_counts().reindex(day_order)
colors_day = ['steelblue' if day not in ['Saturday', 'Sunday'] else 'darkorange' for day in day_order]
axes[1].bar(range(len(day_counts)), day_counts.values, color=colors_day, edgecolor='black')
axes[1].set_xticks(range(len(day_counts)))
axes[1].set_xticklabels(day_order, rotation=45)
axes[1].set_ylabel('Number of Accidents', fontsize=12)
axes[1].set_title('Accidents by Day of Week', fontsize=14, fontweight='bold')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('results/traffic_analysis_2.png', dpi=300, bbox_inches='tight')
print("Saved: results/traffic_analysis_2.png")
plt.show()

# 3. Weather Impact on Severity
if 'Severity' in df.columns:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Severity distribution
    severity_counts = df['Severity'].value_counts().sort_index()
    colors_severity = ['green', 'yellow', 'orange', 'red']
    axes[0].bar(severity_counts.index, severity_counts.values, 
                color=colors_severity[:len(severity_counts)], edgecolor='black')
    axes[0].set_ylabel('Number of Accidents', fontsize=12)
    axes[0].set_xlabel('Severity Level', fontsize=12)
    axes[0].set_title('Distribution of Accident Severity', fontsize=14, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Weather vs Severity
    severity_by_weather = df.groupby('Weather_Condition')['Severity'].mean().sort_values(ascending=False).head(10)
    axes[1].barh(range(len(severity_by_weather)), severity_by_weather.values, 
                 color='purple', edgecolor='black')
    axes[1].set_yticks(range(len(severity_by_weather)))
    axes[1].set_yticklabels(severity_by_weather.index, fontsize=10)
    axes[1].set_xlabel('Average Severity', fontsize=12)
    axes[1].set_title('Weather Conditions Associated with High Severity', fontsize=14, fontweight='bold')
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/traffic_analysis_3.png', dpi=300, bbox_inches='tight')
    print("Saved: results/traffic_analysis_3.png")
    plt.show()

# 4. Heatmap: Hour vs Day of Week
fig, ax = plt.subplots(figsize=(14, 8))

heatmap_data = pd.crosstab(df['Hour'], df['Day_of_Week'])
heatmap_data = heatmap_data[day_order]
sns.heatmap(heatmap_data, cmap='YlOrRd', cbar_kws={'label': 'Number of Accidents'}, 
            ax=ax, linewidths=0.5)
ax.set_title('Accident Heatmap: Hour of Day vs Day of Week', fontsize=14, fontweight='bold')
ax.set_xlabel('Day of Week', fontsize=12)
ax.set_ylabel('Hour of Day', fontsize=12)
plt.tight_layout()
plt.savefig('results/traffic_analysis_heatmap.png', dpi=300, bbox_inches='tight')
print("Saved: results/traffic_analysis_heatmap.png")
plt.show()

# 5. Geographic Hotspot Map
if 'Start_Lat' in df.columns and 'Start_Lng' in df.columns:
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Sample data to avoid overcrowding
    sample_size = min(10000, len(df))
    sample_df = df.sample(n=sample_size, random_state=42)
    
    scatter = ax.scatter(sample_df['Start_Lng'], sample_df['Start_Lat'], 
                        alpha=0.3, s=10, c=sample_df['Hour'], cmap='twilight')
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('Geographic Hotspots of Accidents (Sample)', fontsize=14, fontweight='bold')
    cbar = plt.colorbar(scatter, ax=ax, label='Hour of Day')
    plt.tight_layout()
    plt.savefig('results/traffic_analysis_hotspots.png', dpi=300, bbox_inches='tight')
    print("Saved: results/traffic_analysis_hotspots.png")
    plt.show()

# ============================================================
# 7.5 SAVE ANALYSIS RESULTS TO CSV FILES
# ============================================================
print("\n" + "="*60)
print("SAVING ANALYSIS RESULTS TO CSV FILES")
print("="*60)

# Save weather analysis
weather_analysis_df = pd.DataFrame(df['Weather_Condition'].value_counts()).reset_index()
weather_analysis_df.columns = ['Weather_Condition', 'Accident_Count']
weather_analysis_df.to_csv('results/weather_analysis.csv', index=False)
print("Saved: results/weather_analysis.csv")

# Save road conditions analysis
road_conditions_df.to_csv('results/road_conditions_analysis.csv', index=False)
print("Saved: results/road_conditions_analysis.csv")

# Save time of day analysis
time_analysis_df = pd.DataFrame(df['Time_of_Day'].value_counts()).reset_index()
time_analysis_df.columns = ['Time_of_Day', 'Accident_Count']
time_analysis_df.to_csv('results/time_of_day_analysis.csv', index=False)
print("Saved: results/time_of_day_analysis.csv")

# Save hourly analysis
hourly_analysis_df = pd.DataFrame(df['Hour'].value_counts().sort_index()).reset_index()
hourly_analysis_df.columns = ['Hour', 'Accident_Count']
hourly_analysis_df.to_csv('results/hourly_analysis.csv', index=False)
print("Saved: results/hourly_analysis.csv")

# Save day of week analysis
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_analysis_df = pd.DataFrame(df['Day_of_Week'].value_counts().reindex(day_order)).reset_index()
day_analysis_df.columns = ['Day_of_Week', 'Accident_Count']
day_analysis_df.to_csv('results/day_of_week_analysis.csv', index=False)
print("Saved: results/day_of_week_analysis.csv")

# Save city analysis
cities_analysis_df = pd.DataFrame(df['City'].value_counts().head(20)).reset_index()
cities_analysis_df.columns = ['City', 'Accident_Count']
cities_analysis_df.to_csv('results/top_cities_analysis.csv', index=False)
print("Saved: results/top_cities_analysis.csv")

# Save state analysis
states_analysis_df = pd.DataFrame(df['State'].value_counts()).reset_index()
states_analysis_df.columns = ['State', 'Accident_Count']
states_analysis_df.to_csv('results/state_analysis.csv', index=False)
print("Saved: results/state_analysis.csv")

# Save severity analysis if available
if 'Severity' in df.columns:
    severity_analysis_df = pd.DataFrame(df['Severity'].value_counts()).reset_index()
    severity_analysis_df.columns = ['Severity', 'Accident_Count']
    severity_analysis_df['Percentage'] = (severity_analysis_df['Accident_Count'] / severity_analysis_df['Accident_Count'].sum() * 100).round(2)
    severity_analysis_df.to_csv('results/severity_analysis.csv', index=False)
    print("Saved: results/severity_analysis.csv")

# ============================================================
# 8. KEY INSIGHTS AND STATISTICS
# ============================================================
print("\n" + "="*60)
print("KEY INSIGHTS AND STATISTICS")
print("="*60)

print(f"\nTotal Accidents: {len(df):,.0f}")
print(f"Date Range: {df['Start_Time'].min()} to {df['Start_Time'].max()}")
print(f"States Covered: {df['State'].nunique()}")
print(f"Cities Covered: {df['City'].nunique()}")

# Peak time
peak_hour = df['Hour'].value_counts().idxmax()
peak_time = time_counts.idxmax()
print(f"\nPeak Hour: {peak_hour}:00")
print(f"Peak Time Period: {peak_time}")

# Worst weather condition
worst_weather = df['Weather_Condition'].value_counts().idxmax()
print(f"Most Common Weather during accidents: {worst_weather}")

# Most dangerous city
dangerous_city = df['City'].value_counts().idxmax()
print(f"Most Dangerous City: {dangerous_city}")

# Temperature analysis
if 'Temperature(F)' in df.columns:
    avg_temp = df['Temperature(F)'].mean()
    print(f"Average Temperature during accidents: {avg_temp:.1f}°F")

# Humidity analysis
if 'Humidity(%)' in df.columns:
    avg_humidity = df['Humidity(%)'].mean()
    print(f"Average Humidity during accidents: {avg_humidity:.1f}%")

# Wind speed analysis
if 'Wind_Speed(mph)' in df.columns:
    avg_wind = df['Wind_Speed(mph)'].mean()
    print(f"Average Wind Speed during accidents: {avg_wind:.1f} mph")

if 'Severity' in df.columns:
    severity_dist = df['Severity'].value_counts()
    print(f"\nSeverity Distribution:")
    for sev, count in severity_dist.items():
        print(f"  Level {sev}: {count:,.0f} ({count/len(df)*100:.1f}%)")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
print("\nGenerated visualizations:")
print("  1. results/traffic_analysis_1.png - Time and Weather Analysis")
print("  2. results/traffic_analysis_2.png - Road Features and Day Analysis")
print("  3. results/traffic_analysis_3.png - Severity Analysis")
print("  4. results/traffic_analysis_heatmap.png - Hour vs Day Heatmap")
print("  5. results/traffic_analysis_hotspots.png - Geographic Hotspots")

print("\nGenerated CSV Reports:")
print("  - results/weather_analysis.csv")
print("  - results/road_conditions_analysis.csv")
print("  - results/time_of_day_analysis.csv")
print("  - results/hourly_analysis.csv")
print("  - results/day_of_week_analysis.csv")
print("  - results/top_cities_analysis.csv")
print("  - results/state_analysis.csv")
print("  - results/severity_analysis.csv (if available)")
print("  - results/summary_report.txt")

# ============================================================
# 9. SAVE SUMMARY REPORT TO TEXT FILE
# ============================================================
summary_report = f"""
{'='*60}
TRAFFIC ACCIDENT ANALYSIS - SUMMARY REPORT
{'='*60}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

{'='*60}
DATASET OVERVIEW
{'='*60}
Total Accidents: {len(df):,.0f}
Date Range: {df['Start_Time'].min()} to {df['Start_Time'].max()}
States Covered: {df['State'].nunique()}
Cities Covered: {df['City'].nunique()}

{'='*60}
TEMPORAL PATTERNS
{'='*60}
Peak Hour of Day: {df['Hour'].value_counts().idxmax()}:00
Peak Time Period: {time_counts.idxmax() if 'time_counts' in dir() else 'N/A'}
Most Common Day: {df['Day_of_Week'].value_counts().idxmax()}

{'='*60}
WEATHER CONDITIONS
{'='*60}
Most Common Weather: {df['Weather_Condition'].value_counts().idxmax() if 'Weather_Condition' in df.columns else 'N/A'}
Average Temperature: {df['Temperature(F)'].mean():.1f}°F
Average Humidity: {df['Humidity(%)'].mean():.1f}%
Average Wind Speed: {df['Wind_Speed(mph)'].mean():.1f} mph

{'='*60}
GEOGRAPHIC HOTSPOTS
{'='*60}
Most Dangerous City: {df['City'].value_counts().idxmax()}
Most Dangerous State: {df['State'].value_counts().idxmax()}

Top 5 Cities:
"""

for i, (city, count) in enumerate(df['City'].value_counts().head(5).items(), 1):
    summary_report += f"\n  {i}. {city}: {count:,.0f} accidents"

summary_report += f"""

{'='*60}
SEVERITY BREAKDOWN
{'='*60}
"""

if 'Severity' in df.columns:
    for sev, count in df['Severity'].value_counts().sort_index().items():
        pct = (count/len(df)*100)
        summary_report += f"Level {sev}: {count:,.0f} ({pct:.1f}%)\n"

summary_report += f"""

{'='*60}
ROAD FEATURES ANALYSIS
{'='*60}
Most Common Road Feature: {road_conditions_df.iloc[0]['Road_Feature'] if len(road_conditions_df) > 0 else 'N/A'}

Top 5 Road Features:
"""

for i, row in road_conditions_df.head(5).iterrows():
    summary_report += f"\n  {row['Road_Feature']}: {row['Accident_Count']:,.0f}"

summary_report += f"""

{'='*60}
KEY INSIGHTS
{'='*60}
1. Peak accident hours indicate when extra traffic enforcement is needed
2. Weather conditions significantly impact accident severity
3. Road infrastructure features are present in majority of accidents
4. Geographic concentration suggests major traffic corridors
5. Time patterns show weekday vs weekend variations

{'='*60}
OUTPUT FILES GENERATED
{'='*60}
Visualizations (PNG):
  - traffic_analysis_1.png: Time and Weather Analysis
  - traffic_analysis_2.png: Road Features and Day Analysis
  - traffic_analysis_3.png: Severity Analysis
  - traffic_analysis_heatmap.png: Hour vs Day Heatmap
  - traffic_analysis_hotspots.png: Geographic Hotspots

Data Reports (CSV):
  - weather_analysis.csv
  - road_conditions_analysis.csv
  - time_of_day_analysis.csv
  - hourly_analysis.csv
  - day_of_week_analysis.csv
  - top_cities_analysis.csv
  - state_analysis.csv
  - severity_analysis.csv

{'='*60}
END OF REPORT
{'='*60}
"""

# Save summary report
with open('results/summary_report.txt', 'w') as f:
    f.write(summary_report)

print("\nSaved: results/summary_report.txt")
print("\n✓ All results saved to 'results' folder!")
