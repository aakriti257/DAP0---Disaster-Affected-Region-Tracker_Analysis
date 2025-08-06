import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging

# Logging configuration
logging.basicConfig(
    filename="disaster_analysis.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def load_data(file_path):
    if not os.path.exists(file_path):
        logging.error(f"File not found: {file_path}")
        exit()

    df = pd.read_csv(file_path)

    # Fix parsing dates
    for col in ['start_date', 'end_date']:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

    return df


# ANALYSIS FUNCTIONS

def analyze_by_disaster_type(df):
    print("\nDisaster Count by Type:\n")
    count = df['disaster_type'].value_counts()
    print(count)
    count.plot(kind='bar', title='Disaster Count by Type')
    plt.tight_layout()
    plt.show()
    logging.info("Disaster type analysis completed.")

def analyze_by_country(df):
    print("\nDisaster Count by Country:\n")
    country = df['country'].value_counts().head(10)
    print(country)
    country.plot(kind='bar', title='Top 10 Disaster-Affected Countries')
    plt.tight_layout()
    plt.show()
    logging.info("Country-wise analysis completed.")

def analyze_yearly_trend(df):
    print("\nDisaster Trend Over Years:\n")
    df['year'] = df['start_date'].dt.year
    trend = df['year'].value_counts().sort_index()
    print(trend)
    trend.plot(title='Yearly Disaster Trend')
    plt.tight_layout()
    plt.show()
    logging.info("Yearly trend analysis completed.")

def analyze_economic_loss(df):
    if 'economic_loss' not in df.columns:
        print("Column 'economic_loss' not found in the dataset.")
        logging.warning("'economic_loss' column missing.")
        return
    print("\nAverage Economic Loss by Disaster Type:\n")
    df['economic_loss'] = pd.to_numeric(df['economic_loss'], errors='coerce')
    loss = df.groupby('disaster_type')['economic_loss'].mean().sort_values(ascending=False)
    print(loss)
    loss.plot(kind='bar', title='Average Economic Loss by Disaster Type')
    plt.tight_layout()
    plt.show()
    logging.info("Economic loss analysis completed.")

def analyze_population_impact(df):
    if 'total_affected' not in df.columns:
        print("Column 'total_affected' not found in the dataset.")
        logging.warning("'total_affected' column missing.")
        return
    print("\nTotal Affected People by Disaster Type:\n")
    df['total_affected'] = pd.to_numeric(df['total_affected'], errors='coerce')
    impact = df.groupby('disaster_type')['total_affected'].sum().sort_values(ascending=False)
    print(impact)
    impact.plot(kind='bar', title='Total Population Affected by Disaster Type')
    plt.tight_layout()
    plt.show()
    logging.info("Population impact analysis completed.")

def analyze_fatalities(df):
    if 'deaths' not in df.columns:
        print("Column 'deaths' not found in the dataset.")
        logging.warning("'deaths' column missing.")
        return
    print("\nFatalities by Disaster Type:\n")
    df['deaths'] = pd.to_numeric(df['deaths'], errors='coerce')
    fatal = df.groupby('disaster_type')['deaths'].sum().sort_values(ascending=False)
    print(fatal)
    fatal.plot(kind='bar', title='Fatalities by Disaster Type')
    plt.tight_layout()
    plt.show()
    logging.info("Fatality analysis completed.")

def analyze_disaster_duration(df):
    logging.info("Performing: Analyze Disaster Duration")

    if "start_date" not in df.columns or "end_date" not in df.columns:
        print("Required columns 'start_date' or 'end_date' are missing.")
        logging.error("Missing 'start_date' or 'end_date' columns.")
        return

    # Convert to datetime (if not already)
    df["start_date"] = pd.to_datetime(df["start_date"], errors='coerce')
    df["end_date"] = pd.to_datetime(df["end_date"], errors='coerce')

    # Drop rows with invalid or missing dates
    df = df.dropna(subset=["start_date", "end_date"])

    # Calculate duration safely
    df["duration_days"] = (df["end_date"] - df["start_date"]).dt.days

    # Handle negative durations (data errors)
    df = df[df["duration_days"] >= 0]

    avg_duration = df.groupby("disaster_type")["duration_days"].mean().sort_values(ascending=False)

    print("\n📊 Average Duration (in days) by Disaster Type:")
    print(avg_duration.to_string())

    # Visualization
    avg_duration.plot(kind="bar", figsize=(10, 6), color="orange")
    plt.title("Average Duration of Disasters by Type")
    plt.xlabel("Disaster Type")
    plt.ylabel("Average Duration (Days)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def analyze_monthly_trend(df):
    print("\nMonthly Disaster Trend:\n")
    df['month'] = df['start_date'].dt.month
    monthly = df['month'].value_counts().sort_index()
    print(monthly)
    monthly.plot(kind='bar', title='Monthly Distribution of Disasters')
    plt.tight_layout()
    plt.show()
    logging.info("Monthly trend analysis completed.")

def analyze_by_region(df):
    if 'region' not in df.columns:
        print("Column 'region' not found in the dataset.")
        logging.warning("'region' column missing.")
        return
    print("\nDisaster Count by Region:\n")
    region = df['region'].value_counts().head(10)
    print(region)
    region.plot(kind='bar', title='Top 10 Disaster-Affected Regions')
    plt.tight_layout()
    plt.show()
    logging.info("Region analysis completed.")

def analyze_heatmap(df):
    if 'id' not in df.columns:
        print("Column 'id' not found in the dataset.")
        logging.warning("'id' column missing.")
        return
    print("\nHeatmap of Disaster Type by Country:\n")
    pivot_table = pd.pivot_table(df, values='id', index='country', columns='disaster_type', aggfunc='count', fill_value=0)
    print(pivot_table)
    plt.figure(figsize=(12, 6))
    sns.heatmap(pivot_table, annot=True, fmt="d", cmap="YlGnBu")
    plt.title("Heatmap of Disaster Types by Country")
    plt.tight_layout()
    plt.show()
    logging.info("Heatmap analysis completed.")

# MAIN LOGIC

def main():
    df = load_data("dataset/disaster_data.csv")
    while True:
        print("\nSelect an analysis to perform:")
        print("1. Analyze by Disaster Type")
        print("2. Analyze by Country")
        print("3. Analyze Yearly Trend")
        print("4. Analyze Economic Loss")
        print("5. Analyze Population Impact")
        print("6. Analyze Fatalities")
        print("7. Analyze Disaster Duration")
        print("8. Analyze Monthly Trend")
        print("9. Analyze by Region")
        print("10. Heatmap of Disaster Type by Country")
        print("0. Exit")

        try:
            choice = int(input("\nEnter choice (0-10): "))
            if choice == 0:
                print("Exiting the program.")
                break
            elif choice == 1:
                analyze_by_disaster_type(df)
            elif choice == 2:
                analyze_by_country(df)
            elif choice == 3:
                analyze_yearly_trend(df)
            elif choice == 4:
                analyze_economic_loss(df)
            elif choice == 5:
                analyze_population_impact(df)
            elif choice == 6:
                analyze_fatalities(df)
            elif choice == 7:
                analyze_disaster_duration(df)
            elif choice == 8:
                analyze_monthly_trend(df)
            elif choice == 9:
                analyze_by_region(df)
            elif choice == 10:
                analyze_heatmap(df)
            else:
                print("Invalid choice. Please enter a number from 0 to 10.")
        except ValueError:
            print("Invalid input. Please enter a number.")

if __name__ == "__main__":
    main()

