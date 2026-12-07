# Heart Disease Prediction System

A machine learning project for predicting heart disease using clinical data.

## Project Overview

This project aims to predict the risk of heart disease based on various clinical and demographic factors. The system uses data preprocessing techniques to handle missing values and prepare the dataset for machine learning model training.

## Dataset

The dataset is located in `dataset/data.csv` and contains the following features:
- Demographic information (age, sex, education)
- Behavioral factors (smoking, cigarettes per day)
- Medical history (blood pressure medication, stroke, hypertension, diabetes)
- Clinical measurements (total cholesterol, BMI, heart rate, glucose)
- Target variable (heart disease risk)

## Data Preprocessing

The following preprocessing steps are performed:

1. **Remove irrelevant features**: The `education` column is dropped as it may not be relevant for heart disease prediction
2. **Handle missing values**:
   - Binary columns (`male`, `currentSmoker`, `prevalentStroke`, `prevalentHyp`, `diabetes`) are filled with the mode value
   - Numeric columns (`cigsPerDay`, `BPMeds`, `totChol`, `BMI`, `heartRate`, `glucose`) are filled with the median value
3. **Handle class imbalance**: The target variable `TenYearCHD` has imbalanced classes (3596 vs 644). Upsampling is performed on the minority class using `sklearn.utils.resample` to create a balanced dataset with equal samples for both classes

## Model Training

### Feature Engineering
- Split data into training and test sets (80-20 split)
- Scale features using `StandardScaler` for better model performance

### Model
- **Random Forest Classifier** is used for prediction
- Trained on the balanced dataset with scaled features

### Model Comparison

Trained and evaluated 8 different machine learning models:

| Model | Accuracy | Best For |
|-------|----------|----------|
| Random Forest | 97.15% | Overall performance |
| Decision Tree | 92.15% | Interpretability |
| XGBoost | 90.62% | Gradient boosting |
| KNeighbors | 78.74% | Simple nearest neighbor |
| SVC | 68.31% | Support vector margin |
| Gradient Boosting | 72.97% | Sequential boosting |
| Logistic Regression | 65.88% | Linear relationships |
| AdaBoost | 65.18% | Adaptive boosting |
| Gaussian Naive Bayes | 58.30% | Probabilistic approach |

### Best Model - Random Forest

**Selected Model**: Random Forest Classifier achieved the highest accuracy (97.15%)

**Performance Metrics**:
- **Accuracy**: 97.15%
- **Precision**: 0.95 (class 0), 0.99 (class 1)
- **Recall**: 0.99 (class 0), 0.95 (class 1)
- **F1-Score**: 0.97 for both classes

**Testing**: Single predictions tested on test samples with accurate results

### Model Saving & Deployment

The trained Random Forest model and scaler are saved using `pickle` for future use:
- `model/rf_classifier.pkl` - Saved Random Forest Classifier model
- `model/scaler.pkl` - Saved StandardScaler for feature normalization

### Prediction Function

A prediction function is provided to make predictions on new patient data:

```python
def predict(model, scaler, male, age, currentSmoker, cigsPerDay, BPMeds, 
            prevalentStroke, prevalentHyp, diabetes, totChol, sysBP, 
            diaBP, BMI, heartRate, glucose):
    # Encodes categorical variables and scales features
    # Returns prediction (0 = No Heart Disease, 1 = Heart Disease)
```

**Example Usage**:
```python
result = predict(rf_classifier, scaler,
                 male="female", age=56, currentSmoker="yes",
                 cigsPerDay=3, BPMeds="no", prevalentStroke="no",
                 prevalentHyp="yes", diabetes="no", totChol=285,
                 sysBP=145, diaBP=100, BMI=30.14, heartRate=80, glucose=86)
```

## Web Application

A Flask-based web application is provided for easy predictions through a user-friendly interface.

### Features
- Interactive web form for entering patient data
- Real-time prediction using the trained Random Forest model
- Bootstrap-styled responsive design
- Immediate feedback on heart disease risk

### Running the Web App

1. Ensure Flask is installed:
```bash
pip install flask
```

2. Run the Flask application:
```bash
python app.py
```

3. Open your browser and navigate to:
```
http://127.0.0.1:5000
```

### Web App Structure
- `app.py` - Flask application with prediction endpoint
- `templates/index.html` - HTML form with Bootstrap styling
- Uses saved model (`model/rf_classifier.pkl`) and scaler (`model/scaler.pkl`)

## Getting Started

### Prerequisites

- Python 3.x
- pandas
- scikit-learn
- xgboost
- Flask
- Jupyter Notebook

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Sobanamjad/heart-disease-prediction-system-machine-learning.git
```

2. Navigate to the project directory:
```bash
cd heart-disease-prediction-system
```

3. Create and activate virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Mac/Linux
# or
venv\Scripts\activate  # On Windows
```

4. Install required dependencies:
```bash
pip install pandas scikit-learn xgboost flask jupyter
```

5. (Optional) Save dependencies to requirements.txt:
```bash
pip freeze > requirements.txt
```

### Usage

**Option 1: Jupyter Notebook**
Open the Jupyter notebook to explore and run the analysis:

```bash
jupyter notebook heart-disease-prediction-system.ipynb
```

**Option 2: Web Application**
Run the Flask web application for interactive predictions:

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

## Project Structure

```
heart-disease-prediction-system/
├── dataset/
│   └── data.csv                    # Raw dataset
├── model/
│   ├── rf_classifier.pkl           # Saved Random Forest model
│   └── scaler.pkl                  # Saved StandardScaler
├── templates/
│   └── index.html                  # Web application form
├── heart-disease-prediction-system.ipynb  # Jupyter notebook with analysis
├── app.py                          # Flask web application
├── requirements.txt                # Python dependencies
├── venv/                           # Virtual environment (not committed)
├── .gitignore                      # Git ignore file
└── README.md                       # This file
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.
