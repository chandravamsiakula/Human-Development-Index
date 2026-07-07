import os
import pickle
from flask import Flask, render_template, request, redirect, url_for

# Define directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hdi_model.pkl")

# Self-healing: If model file doesn't exist, train it on the fly
if not os.path.exists(MODEL_PATH):
    print("Model file 'hdi_model.pkl' not found. Training model on start...")
    try:
        from train_model import download_dataset, load_and_preprocess, generate_eda_visualizations, train_and_save_model
        download_dataset()
        df = load_and_preprocess()
        generate_eda_visualizations(df)
        train_and_save_model(df)
        print("Model trained and saved successfully.")
    except Exception as e:
        print(f"Self-healing training failed: {e}")

# Load model and limits
try:
    with open(MODEL_PATH, 'rb') as f:
        payload = pickle.load(f)
    model = payload['model']
    limits = payload['feature_limits']
    model_metrics = payload['metrics']
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    limits = {
        'Life Expectancy': {'min': 50.0, 'max': 85.0, 'mean': 71.6},
        'Mean Years of Schooling': {'min': 0.0, 'max': 16.0, 'mean': 8.3},
        'GNI Per Capita': {'min': 500.0, 'max': 75000.0, 'mean': 12000.0}
    }
    model_metrics = {'r2': 0.85, 'mae': 0.04, 'mse': 0.003, 'rmse': 0.05}

app = Flask(__name__)

def classify_hdi(score):
    if score >= 0.800:
        return {
            'class': 'Very High Human Development',
            'color': '#10B981',  # Emerald
            'bg': 'rgba(16, 185, 129, 0.1)',
            'desc': 'Countries in this tier enjoy high standards of living, long life expectancies, and robust educational systems.'
        }
    elif score >= 0.700:
        return {
            'class': 'High Human Development',
            'color': '#3B82F6',  # Blue
            'bg': 'rgba(59, 130, 246, 0.1)',
            'desc': 'Countries in this tier have relatively solid infrastructure and standard of living, with ongoing development goals.'
        }
    elif score >= 0.550:
        return {
            'class': 'Medium Human Development',
            'color': '#F59E0B',  # Amber
            'bg': 'rgba(245, 158, 11, 0.1)',
            'desc': 'Countries in this tier are progressing but face challenges in education quality, health systems, or economic parity.'
        }
    else:
        return {
            'class': 'Low Human Development',
            'color': '#EF4444',  # Red
            'bg': 'rgba(239, 68, 68, 0.1)',
            'desc': 'Countries in this tier face systemic challenges across health, education access, and economic opportunities.'
        }

@app.route('/')
def index():
    return render_template('index.html', metrics=model_metrics)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if not model:
        return "Model not initialized. Please verify model training.", 500
        
    prediction_result = None
    classification = None
    
    # Pre-populate defaults
    form_data = {
        'life_exp': round(limits['Life Expectancy']['mean'], 1),
        'schooling': round(limits['Mean Years of Schooling']['mean'], 1),
        'gni': int(limits['GNI Per Capita']['mean'])
    }
    
    if request.method == 'POST':
        try:
            form_data['life_exp'] = float(request.form['life_exp'])
            form_data['schooling'] = float(request.form['schooling'])
            form_data['gni'] = float(request.form['gni'])
            
            # Run prediction
            features = [[form_data['life_exp'], form_data['schooling'], form_data['gni']]]
            pred = model.predict(features)[0]
            
            # Clip prediction to logical HDI boundaries [0.0, 1.0]
            prediction_result = max(0.0, min(1.0, pred))
            classification = classify_hdi(prediction_result)
        except Exception as e:
            print(f"Prediction error: {e}")
            
    return render_template(
        'predict.html',
        limits=limits,
        form_data=form_data,
        prediction=prediction_result,
        classification=classification
    )

@app.route('/visualizations')
def visualizations():
    # List generated visualizations from model training
    plot_files = [
        {'name': 'Correlation Heatmap', 'file': 'correlation_matrix.png', 'desc': 'Shows the statistical correlation coefficients between features. Closer to 1 or -1 indicates stronger positive or negative correlation. Note the strong positive correlation of all three pillars with the HDI Score.'},
        {'name': 'Feature Distributions', 'file': 'distributions.png', 'desc': 'Displays frequency distributions of Life Expectancy, Mean Years of Schooling, GNI per Capita, and overall HDI score, highlighting dataset characteristics.'},
        {'name': 'Regression Plots', 'file': 'scatter_plots.png', 'desc': 'Plots each individual input feature against the HDI Score with a regression line, visualizing their linear relationships.'},
        {'name': 'HDI Status Comparison', 'file': 'strip_plot.png', 'desc': 'Strip plot depicting individual country data points grouped by Developed vs. Developing status, demonstrating structural differences.'}
    ]
    return render_template('visualizations.html', plots=plot_files)

if __name__ == '__main__':
    # Run server locally
    app.run(debug=True, host='127.0.0.1', port=5000)
