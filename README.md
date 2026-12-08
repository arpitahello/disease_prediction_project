# MediPredict – Multiple Disease Prediction System

MediPredict is a machine learning-based web application that predicts the possibility of three diseases: Diabetes, Heart Disease, and Parkinson's Disease. It provides a simple interface where users can enter relevant health parameters and receive prediction results.

## Features

- **Diabetes Prediction:** Predicts the possibility of diabetes based on user-provided health parameters.
- **Heart Disease Prediction:** Predicts the possibility of heart disease using relevant medical attributes.
- **Parkinson's Disease Prediction:** Predicts the possibility of Parkinson's disease based on input features.
- **User Authentication:** Provides user registration and login functionality.
- **Interactive Interface:** Built using Streamlit for easy interaction.
- **Database Integration:** Uses SQLite to manage user account information.

## Technologies Used

- Python
- Machine Learning
- Scikit-learn
- Streamlit
- Pandas
- NumPy
- SQLite

## Project Structure

```text
MediPredict/
│
├── app.py
├── requirements.txt
├── .gitignore
│
└── saved_models/
    ├── diabetes_model.sav
    ├── heart_disease_model.sav
    └── parkinsons_model.sav
```

**Note:** The `users.db` database file is generated automatically when the application runs.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YourUsername/Multiple-Disease-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Multiple-Disease-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## Machine Learning Models

The application uses three pre-trained machine learning models:

- Diabetes Prediction Model
- Heart Disease Prediction Model
- Parkinson's Disease Prediction Model

The trained models are stored in the `saved_models` directory and loaded by the application during execution.

## Disclaimer

This project is developed for educational and learning purposes. The predictions are not a substitute for professional medical advice, diagnosis, or treatment.

## Author

Developed as a Machine Learning project.
