# 🏠 House Price Prediction using Machine Learning & FastAPI

## 📌 Project Overview

This project predicts the selling price of a house using Machine Learning. A **Random Forest Regressor** is trained on the Kaggle **House Prices: Advanced Regression Techniques** dataset, and the trained model is deployed as a **FastAPI REST API**.

The API accepts house features as input and returns the predicted house price.

---

# 🚀 Features

* Data preprocessing
* Missing value handling
* One-Hot Encoding for categorical features
* Random Forest Regression model
* Model evaluation using RMSE and R² Score
* Model serialization using Pickle
* FastAPI REST API
* Interactive Swagger UI
* JSON-based predictions

---

# 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* FastAPI
* Uvicorn
* Pickle

---

# 📂 Project Structure

```text
House-Price-Prediction/
│
├── data/
│   └── train.csv
│
├── models/
│   ├── model.pkl
│   └── preprocess.pkl
│
├── train_model.py
├── main.py
├── test_api.py
├── requirements.txt
└── README.md
```

---

# 📊 Dataset

Dataset used:

**House Prices: Advanced Regression Techniques**

The dataset contains residential house information such as:

* Lot Area
* Overall Quality
* Year Built
* Living Area
* Garage Capacity
* Basement Area
* Neighborhood
* Kitchen Quality
* Bathrooms
* Sale Price (Target)

Target Column:

```text
SalePrice
```

---

# ⚙️ Data Preprocessing

The following preprocessing steps are performed:

* Removed unnecessary columns (Id)
* Missing numerical values filled using Median
* Missing categorical values filled using Most Frequent value
* One-Hot Encoding for categorical features
* Feature transformation using ColumnTransformer

---

# 🤖 Machine Learning Model

Algorithm:

```text
Random Forest Regressor
```

Reasons for choosing Random Forest:

* Handles non-linear relationships
* Works well with mixed feature types
* Reduces overfitting using multiple decision trees
* Provides strong prediction accuracy

---

# 📈 Model Evaluation

The model is evaluated using:

* Root Mean Squared Error (RMSE)
* R² Score

These metrics measure prediction error and model performance.

---

# 💾 Model Saving

After training, the following files are generated:

```text
models/model.pkl
models/preprocess.pkl
```

These files are loaded by the FastAPI application for inference.

---

# ▶️ Running the Project

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

```bash
python train_model.py
```

---

## Start FastAPI

```bash
uvicorn main:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

Swagger Documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Test the API

Run:

```bash
python test_api.py
```

Example Response:

```json
{
  "Predicted House Price": 208450.72
}
```

---

# 🌐 API Endpoints

## Home

```
GET /
```

Returns API status.

---

## Predict House Price

```
POST /predict
```

Accepts house feature values in JSON format and returns the predicted selling price.

---

# 📌 Workflow

```text
Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Feature Engineering
      │
      ▼
Train-Test Split
      │
      ▼
Random Forest Regressor
      │
      ▼
Model Evaluation
      │
      ▼
Save Model
      │
      ▼
FastAPI Deployment
      │
      ▼
Prediction API
```

---

# 📷 Example Output

```text
Status Code: 200

{
    "Predicted House Price": 208450.72
}
```

---

# 📚 Future Improvements

* Hyperparameter tuning
* Feature importance visualization
* Model comparison with XGBoost and Gradient Boosting
* Docker containerization
* Cloud deployment
* React frontend integration
* CI/CD pipeline

---

# 🎯 Learning Outcomes

Through this project, you will understand:

* Data preprocessing
* Feature engineering
* Regression algorithms
* Random Forest Regression
* Pipeline creation
* Model serialization
* REST API development with FastAPI
* Model deployment concepts

---

# 👨‍💻 Author

santhosh
