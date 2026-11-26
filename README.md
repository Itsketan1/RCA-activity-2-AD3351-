# 🚀 OpsTriage – Intelligent IT Incident Classification & Routing System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-Logistic%20Regression-orange" alt="Machine Learning"/>
  <img src="https://img.shields.io/badge/NLP-TF--IDF-green" alt="NLP"/>
  <img src="https://img.shields.io/badge/Framework-Streamlit-red?logo=streamlit" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Status-Deployed-success" alt="Deployed"/>
</p>

## 🌐 Live Application

**Try OpsTriage here:**

### 👉 [Launch OpsTriage – Live Demo](https://opstriage-smnj4q67wxz5wfxg4ppzeq.streamlit.app/)

OpsTriage is a machine learning-based application that automatically classifies IT support tickets into relevant categories and suggests the appropriate support team.

---

## 📌 About the Project

OpsTriage is an Intelligent IT Incident Classification and Routing System developed using Natural Language Processing (NLP) and Machine Learning.

In many organizations, IT support teams receive large numbers of technical support tickets. Manually reading, categorizing, and assigning these tickets can consume time and delay issue resolution.

OpsTriage addresses this problem by analyzing ticket descriptions and automatically predicting their appropriate IT support category using a Logistic Regression model.

The system also maps predicted categories to relevant support teams, helping make the ticket-handling process more organized and efficient.

## 🎯 Project Objectives

- Automate the classification of IT support tickets.
- Apply NLP techniques to extract meaningful features from ticket descriptions.
- Build a text classification model using Logistic Regression.
- Predict the appropriate IT support category.
- Suggest the corresponding support team.
- Provide an interactive interface for individual and bulk ticket classification.

## 📂 Dataset Information

**Dataset:** Classification of IT Support Tickets

**Source:** [Zenodo – Classification of IT Support Tickets](https://zenodo.org/records/7648117)

The dataset contains 2,229 manually classified IT support tickets across seven categories.

The dataset is divided into training and testing files:

- Training samples: 1,572
- Testing samples: 657

The ticket text is used as the input feature, while the category label is used as the target variable.

## 🧠 Machine Learning Methodology

### 1. Text Preprocessing

The ticket descriptions are processed and prepared for machine learning.

### 2. Feature Extraction – TF-IDF

Term Frequency–Inverse Document Frequency (TF-IDF) converts text data into numerical feature vectors.

The model uses:

- Maximum features: 20,000
- N-gram range: (1, 2)
- Minimum document frequency: 2
- Sublinear term frequency: Enabled

### 3. Model Training – Logistic Regression

Logistic Regression is used as the primary classification algorithm.

The selected model configuration:

- Algorithm: Logistic Regression
- Solver: LBFGS
- Maximum iterations: 2,000
- Regularization parameter (C): 2.0
- Class weighting: Balanced

The model learns patterns from ticket descriptions and predicts one of seven IT support categories.

## 📊 Supported IT Support Categories

| Category | Suggested Support Team |
|---|---|
| Active Directory | Identity & Access Management |
| Computer-Services | Desktop / Endpoint Support |
| EOL | IT Lifecycle Support |
| Fileservice | File & Storage Support |
| O365 | Microsoft 365 Support |
| Software | Software Support |
| Support general | General IT Helpdesk |

## 📈 Model Performance

The final Logistic Regression model was evaluated on a held-out test dataset containing 657 tickets.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 75.95% |
| Macro F1-Score | 0.7328 |
| Weighted F1-Score | 0.7678 |

### Evaluation Techniques

The model was evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Confusion Matrix

These metrics help evaluate overall classification performance and how effectively the model handles different ticket categories.

## ⚙️ Application Features

### 1. Dashboard
Displays model performance metrics, supported categories, and an overview of the classification system.

### 2. Individual Ticket Classification
Users can enter an IT support ticket description and receive:
- Predicted ticket category
- Suggested support team
- Prediction confidence scores

### 3. Bulk Ticket Classification
Users can upload a CSV file containing multiple support tickets and classify them in one operation.

The application generates downloadable results containing predicted categories and suggested support teams.

### 4. Model Information
Provides an overview of the machine learning model, its methodology, and evaluation results.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Dataset manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Ticket classification |
| Joblib | Model serialization |
| Streamlit | Web application |
| Plotly | Interactive visualizations |
| Git & GitHub | Version control and hosting |
| Streamlit Community Cloud | Application deployment |

## 📁 Project Structure

```text
OpsTriage/
│
├── app.py
│
├── models/
│   └── opstriage_logreg_model.pkl
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

## 💻 Run the Project Locally

### Step 1: Clone the repository

```bash
git clone https://github.com/Itsketan1/OpsTriage.git
```

### Step 2: Navigate to the project directory

```bash
cd OpsTriage
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

For compatibility with the saved model, use scikit-learn 1.6.1:

```bash
pip install scikit-learn==1.6.1
```

### Step 6: Run the application

```bash
python -m streamlit run app.py
```

Open the application at:

`http://localhost:8501`

## 🔮 Future Improvements

- Add priority prediction for IT support tickets.
- Improve classification performance for underrepresented categories.
- Explore additional NLP models and feature extraction techniques.
- Add ticket history and database integration.
- Integrate automated notifications and advanced routing workflows.

## ⚠️ Limitations

- The current model predicts ticket categories, not ticket priority.
- Support team assignments are based on predefined category mappings.
- Prediction confidence scores should not be interpreted as calibrated probabilities.
- Model performance depends on the quality and distribution of the training data.

## 🔗 Important Links

- **Live Application:** [OpsTriage – Streamlit Demo](https://opstriage-smnj4q67wxz5wfxg4ppzeq.streamlit.app/)
- **GitHub Repository:** [Itsketan1/OpsTriage](https://github.com/Itsketan1/OpsTriage)
- **Dataset:** [Zenodo – IT Support Tickets](https://zenodo.org/records/7648117)
- **GitHub Profile:** [Itsketan1](https://github.com/Itsketan1)
- **Complexiota:** [Visit Complexiota](https://github.com/complexiota)

---

<p align="center">
  <b>Built with Python, NLP and Machine Learning ❤️</b>
  <br/>
  <i>OpsTriage – Making IT Support Ticket Classification Smarter.</i>
</p>
