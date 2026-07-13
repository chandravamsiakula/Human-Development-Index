# Human Development Index (HDI) Predictor

This project is a web application built with Python and Flask that predicts a country's Human Development Index (HDI) score using a Machine Learning (Linear Regression) model. The prediction is based on the three official pillars of human development:
1. **Health**: Measured by Life Expectancy at birth (years)....
2. **Education**: Measured by Mean Years of Schooling (years).
3. **Economics**: Measured by Gross National Income (GNI) per Capita (USD)..

The application also includes an Exploratory Data Analysis (EDA) dashboard displaying correlation matrices, feature distributions, and regression plots generated from the source dataset.

---

## Project Structure

* **app.py**: The main Flask application that runs the web server, handles user inputs, makes predictions using the saved model, and serves the HTML pages.
* **train_model.py**: The data pipeline script. It downloads the dataset, cleans missing data, generates EDA visualization charts, trains the Linear Regression model, and saves the trained model metadata to `hdi_model.pkl`.
* **requirements.txt**: Contains all the Python packages required to run the project.
* **templates/**: Contains the HTML templates for the user interface:
  * `base.html`: Common layout, navigation bar, and footer.
  * `index.html`: The home page explaining the three pillars and model performance.
  * `predict.html`: The interactive page with sliders to test custom predictions.
  * `visualizations.html`: The dashboard showing data insights and plots.
* **static/**: Contains the CSS stylesheets (`static/css/styles.css`) and holds the generated visualization images (`static/images/`).

---

## Installation & Setup

Follow these steps to set up the project on your machine:

### 1. (Optional) Create a Virtual Environment
Creating a virtual environment is highly recommended to isolate the project's dependencies:
```powershell
# Create virtual environment
python -m venv venv

# Activate the virtual environment on Windows
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
Install all required libraries using pip:
```powershell
pip install -r requirements.txt
```
*Note: If your system has multiple Python environments and python cannot find the packages, run the install command directly through your active Python executable instead:*
```powershell
python -m pip install -r requirements.txt
```

---

## Running the Project

### Start the Server
Start the Flask server by running the CLI tool:
```powershell
flask run
```
Alternatively, you can run the app directly using Python:
```powershell
python app.py
```
If you encounter environment issues where `python` defaults to a different version, run using the absolute path to your Python installation:
```powershell
& "C:\Program Files\Python313\python.exe" app.py
```

### Automatic Model Training
On its very first startup, the application checks if the trained model (`hdi_model.pkl`) exists. If it is missing, the app automatically:
1. Downloads the WHO development dataset.
2. Preprocesses the data.
3. Generates the analysis charts under `static/images/`.
4. Trains and saves the linear regression model.

### Open the Application
Once the server starts and displays `* Running on http://127.0.0.1:5000`, open your web browser and go to:
[http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## How It Works

* **Model Training**: A Linear Regression model is trained using scikit-learn on the dataset. It learns the relationship between Life Expectancy, Schooling, GNI, and the final HDI score..
* **Inputs & Preprocessing**: The application takes the raw values from the UI sliders, ensures they are within realistic limits, and passes them to the model.
* **Output Classification**: The predicted score (between 0.0 and 1.0) is classified into one of the four official UN human development tiers:
  * **Very High** (>= 0.800)
  * **High** (0.700 to 0.799)
  * **Medium** (0.550 to 0.699)
  * **Low** (< 0.550)
