import os
import urllib.request
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving files
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import pickle

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
IMAGES_DIR = os.path.join(STATIC_DIR, 'images')

# Create directories if they do not exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

DATASET_URL = "https://raw.githubusercontent.com/zackhamza01/Life-Expectancy/main/Life%20Expectancy%20Data.csv"
RAW_DATA_PATH = os.path.join(DATA_DIR, "hdi_data_raw.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "hdi_data_processed.csv")
MODEL_PATH = os.path.join(BASE_DIR, "hdi_model.pkl")

def download_dataset():
    print("Downloading dataset from source...")
    try:
        urllib.request.urlretrieve(DATASET_URL, RAW_DATA_PATH)
        print(f"Dataset downloaded successfully and saved to {RAW_DATA_PATH}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        # Fallback: Create a mock realistic dataset if download fails
        print("Creating a fallback realistic dataset...")
        create_fallback_dataset()

def create_fallback_dataset():
    # 200 mock countries with realistic distributions
    np.random.seed(42)
    n_samples = 500
    life_exp = np.random.uniform(50, 85, n_samples)
    schooling = np.random.uniform(3, 16, n_samples)
    gni = np.random.uniform(500, 75000, n_samples)
    
    # Calculate realistic HDI score (geometric mean of indices)
    # Health Index = (LE - 20) / (85 - 20)
    # Education Index = Schooling / 15 (simplified)
    # Income Index = (ln(GNI) - ln(100)) / (ln(75000) - ln(100))
    health_idx = (life_exp - 20) / 65
    edu_idx = schooling / 15
    income_idx = (np.log(gni) - np.log(100)) / (np.log(75000) - np.log(100))
    
    # Add some noise
    hdi = (health_idx * edu_idx * income_idx) ** (1/3) + np.random.normal(0, 0.02, n_samples)
    hdi = np.clip(hdi, 0.3, 0.98)
    
    countries = ["Country_" + str(i) for i in range(1, n_samples + 1)]
    status = np.random.choice(["Developed", "Developing"], n_samples, p=[0.2, 0.8])
    
    df_mock = pd.DataFrame({
        "Country": countries,
        "Year": np.random.choice(range(2010, 2020), n_samples),
        "Status": status,
        "Life expectancy ": life_exp,
        "Schooling": schooling,
        "GDP": gni,
        "Income composition of resources": hdi
    })
    df_mock.to_csv(RAW_DATA_PATH, index=False)
    print("Fallback dataset created and saved.")

def load_and_preprocess():
    print("Loading and preprocessing dataset...")
    df = pd.read_csv(RAW_DATA_PATH)
    
    # Rename columns to clear and neat labels
    # Note: WHO dataset has trailing spaces in some column names like 'Life expectancy ' and 'Schooling'
    rename_dict = {
        'Country': 'Country Name',
        'Life expectancy ': 'Life Expectancy',
        'Schooling': 'Mean Years of Schooling',
        'GDP': 'GNI Per Capita',
        'Income composition of resources': 'HDI Score'
    }
    df = df.rename(columns=rename_dict)
    
    # Select columns of interest
    cols = ['Country Name', 'Status', 'Life Expectancy', 'Mean Years of Schooling', 'GNI Per Capita', 'HDI Score']
    df = df[cols]
    
    # Handle missing values: Fill null values using column means
    # First, print missing value count
    print("Missing values before cleaning:")
    print(df.isnull().sum())
    
    # Impute missing values with mean
    for col in ['Life Expectancy', 'Mean Years of Schooling', 'GNI Per Capita', 'HDI Score']:
        mean_val = df[col].mean()
        df[col] = df[col].fillna(mean_val)
        
    print("Missing values after cleaning:")
    print(df.isnull().sum())
    
    # Save processed data
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    return df

def generate_eda_visualizations(df):
    print("Generating EDA Visualizations...")
    sns.set_theme(style="darkgrid")
    
    # 1. Distribution Plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(df['Life Expectancy'], kde=True, color='skyblue', ax=axes[0, 0])
    axes[0, 0].set_title('Distribution of Life Expectancy')
    
    sns.histplot(df['Mean Years of Schooling'], kde=True, color='olive', ax=axes[0, 1])
    axes[0, 1].set_title('Distribution of Mean Years of Schooling')
    
    # Use log scale or raw for GNI
    sns.histplot(df['GNI Per Capita'], kde=True, color='gold', ax=axes[1, 0])
    axes[1, 0].set_title('Distribution of GNI Per Capita')
    
    sns.histplot(df['HDI Score'], kde=True, color='teal', ax=axes[1, 1])
    axes[1, 1].set_title('Distribution of HDI Score')
    
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'distributions.png'), dpi=150)
    plt.close()
    
    # 2. Correlation Matrix Heatmap
    plt.figure(figsize=(8, 6))
    corr_matrix = df[['Life Expectancy', 'Mean Years of Schooling', 'GNI Per Capita', 'HDI Score']].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".3f", linewidths=.5)
    plt.title('Correlation Matrix of HDI Features')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'correlation_matrix.png'), dpi=150)
    plt.close()
    
    # 3. Scatter Plots vs HDI
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.regplot(data=df, x='Life Expectancy', y='HDI Score', color='blue', scatter_kws={'alpha':0.3}, ax=axes[0])
    axes[0].set_title('Life Expectancy vs HDI Score')
    
    sns.regplot(data=df, x='Mean Years of Schooling', y='HDI Score', color='green', scatter_kws={'alpha':0.3}, ax=axes[1])
    axes[1].set_title('Schooling vs HDI Score')
    
    sns.regplot(data=df, x='GNI Per Capita', y='HDI Score', color='orange', scatter_kws={'alpha':0.3}, ax=axes[2])
    axes[2].set_title('GNI Per Capita vs HDI Score')
    
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'scatter_plots.png'), dpi=150)
    plt.close()
    
    # 4. Strip Plot (HDI by Developed / Developing status)
    plt.figure(figsize=(8, 6))
    sns.stripplot(data=df, x='Status', y='HDI Score', hue='Status', palette='Set2', jitter=0.2, size=4, alpha=0.7, legend=False)
    plt.title('HDI Score Distribution by Country Status')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'strip_plot.png'), dpi=150)
    plt.close()
    
    print("EDA Visualizations saved successfully.")

def train_and_save_model(df):
    print("Training Machine Learning Model...")
    # Features & Target
    X = df[['Life Expectancy', 'Mean Years of Schooling', 'GNI Per Capita']]
    y = df['HDI Score']
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Build Model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    r2 = metrics.r2_score(y_test, predictions)
    mae = metrics.mean_absolute_error(y_test, predictions)
    mse = metrics.mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    
    print("\n--- Model Performance Summary ---")
    print(f"R-Squared (R2) Score: {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print("---------------------------------\n")
    
    # Calculate limits for Flask slider inputs
    feature_limits = {
        'Life Expectancy': {
            'min': float(df['Life Expectancy'].min()),
            'max': float(df['Life Expectancy'].max()),
            'mean': float(df['Life Expectancy'].mean())
        },
        'Mean Years of Schooling': {
            'min': float(df['Mean Years of Schooling'].min()),
            'max': float(df['Mean Years of Schooling'].max()),
            'mean': float(df['Mean Years of Schooling'].mean())
        },
        'GNI Per Capita': {
            'min': float(df['GNI Per Capita'].min()),
            'max': float(df['GNI Per Capita'].max()),
            'mean': float(df['GNI Per Capita'].mean())
        }
    }
    
    # Package model and metadata
    payload = {
        'model': model,
        'feature_limits': feature_limits,
        'metrics': {
            'r2': r2,
            'mae': mae,
            'mse': mse,
            'rmse': rmse
        }
    }
    
    # Save model via Pickle
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(payload, f)
        
    print(f"Trained model and metadata serialized and saved to {MODEL_PATH}")

if __name__ == "__main__":
    download_dataset()
    df = load_and_preprocess()
    generate_eda_visualizations(df)
    train_and_save_model(df)
    print("Model training pipeline completed successfully!")
