# Support Ticket Classification & Prioritization

## Future Interns – Machine Learning Task 2 (2026)

## Project Overview

This project focuses on automatically classifying and prioritizing customer support tickets using Machine Learning and Natural Language Processing (NLP).

Customer support teams receive large numbers of tickets every day. Manually categorizing these tickets and identifying urgent issues can be time-consuming.

This project develops a Machine Learning system that:
- Automatically classifies customer support tickets into categories.
- Predicts ticket priority levels.
- Helps support teams organize and manage customer requests efficiently.

## Objectives

- Analyze customer support ticket data.
- Clean and preprocess ticket descriptions.
- Convert text data into numerical features using TF-IDF.
- Classify tickets into different categories.
- Predict ticket priority levels.
- Train and evaluate Machine Learning models.
- Generate predictions for new customer support messages.

## Dataset Information

**Dataset:** Customer Support Ticket Dataset

**Source:** Kaggle

[Customer Support Ticket Dataset – Kaggle](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset)

**Dataset Details:**
- Total records: 8,469 support tickets
- Original columns: 17
- Input features used: Ticket Subject and Ticket Description
- Category target: Ticket Type
- Priority target: Ticket Priority

### Ticket Categories

The dataset contains five ticket categories:

- Billing inquiry
- Cancellation request
- Product inquiry
- Refund request
- Technical issue

### Ticket Priority Levels

The original dataset contains four priority levels:
- Critical
- High
- Medium
- Low

For this project, Critical tickets are grouped with High priority to match the task requirement of three priority levels:

- High
- Medium
- Low

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn
- Jupyter Notebook
- Joblib

## Project Structure

```text
Support_Ticket_Classification/
│
├── Screenshots/
│   ├── improved_category_matrix.png
│   └── improved_priority_matrix.png
│
├── data/
│   └── customer_support_tickets.csv
│
├── notebook/
│   └── support_ticket_classification.ipynb
│
├── models/
│   ├── category_model.pkl
│   └── priority_model.pkl
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Project Workflow

### 1. Data Loading and Exploration

- Loaded the customer support ticket dataset using Pandas.
- Examined dataset dimensions and column names.
- Checked missing values.
- Analyzed ticket category and priority distributions.

### 2. Data Preprocessing

- Selected relevant ticket columns.
- Combined Ticket Subject and Ticket Description.
- Converted text to lowercase.
- Removed punctuation and unnecessary special characters.
- Removed extra spaces.
- Removed English stopwords using NLTK.
- Grouped Critical priority with High priority.

### 3. Feature Extraction

Used TF-IDF (Term Frequency-Inverse Document Frequency) to convert text descriptions into numerical features.

The improved TF-IDF configuration includes:
- Maximum features: 10,000
- N-gram range: (1, 2)
- Sublinear term frequency scaling

### 4. Model Training

Two Logistic Regression classification models were developed:

**Model 1: Ticket Category Classification**
- Predicts the type of customer support ticket.
- Categories include Billing inquiry, Cancellation request, Product inquiry, Refund request, and Technical issue.

**Model 2: Ticket Priority Classification**
- Predicts the urgency of customer support tickets.
- Priority levels include High, Medium, and Low.

The improved models use balanced class weights to help address differences in class performance.

### 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The dataset was split into:
- 80% Training data
- 20% Testing data

## Model Performance Results

Both original and improved models were evaluated to compare their performance.

### Original Models

| Model | Accuracy |
|---|---:|
| Ticket Category Classification | 21.19% |
| Ticket Priority Classification | 48.94% |

### Improved Models

| Model | Accuracy |
|---|---:|
| Ticket Category Classification | 21.07% |
| Ticket Priority Classification | 34.89% |

### Improved Model F1-Scores

| Model | Macro F1-score | Weighted F1-score |
|---|---:|---:|
| Category Classification | 0.21 | 0.21 |
| Priority Classification | 0.33 | 0.36 |

### Performance Analysis

The improved models were developed using combined ticket subjects and descriptions, TF-IDF feature extraction, and balanced class weights.

The results show:

- Category classification accuracy remained approximately the same.
- Priority classification accuracy decreased compared with the original model.
- The improved priority model achieved a higher macro F1-score, indicating better balance across priority classes.
- Further improvements are needed to achieve reliable ticket classification and prioritization.

The current models are experimental prototypes and should not be considered production-ready.

## Screenshots and Visualizations

### Improved Ticket Category Confusion Matrix

![Improved Ticket Category Confusion Matrix](Screenshots/improved_category_matrix.png)

### Improved Ticket Priority Confusion Matrix

![Improved Ticket Priority Confusion Matrix](Screenshots/improved_priority_matrix.png)

## Model Testing

The trained models were tested using sample customer support messages.

Example messages included:

1. I was charged twice for my recent purchase.
2. My laptop is not turning on.
3. I want to cancel my subscription.
4. I need information about your product.

The models generated predicted ticket categories and priority levels for these messages.

These predictions demonstrate the implementation of the classification pipeline but are not guaranteed to be correct.

## Saved Models

The trained models were saved using Joblib:

- `models/category_model.pkl`
- `models/priority_model.pkl`

These files contain the trained category and priority classification pipelines, including their TF-IDF vectorizers.

## How to Run the Project

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the project folder

```bash
cd Support_Ticket_Classification
```

### Step 3: Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Run the notebook

Open:

`notebook/support_ticket_classification.ipynb`

Run the notebook cells in order to perform data preprocessing, model training, evaluation, and prediction.

Make sure the dataset CSV is placed inside the `data` folder before running the notebook.

## Future Improvements

- Improve ticket category classification accuracy.
- Experiment with additional NLP techniques.
- Evaluate other classification algorithms.
- Improve priority prediction performance.
- Handle noisy and inconsistent ticket descriptions.
- Perform hyperparameter tuning.
- Develop a user-friendly interface for ticket classification.

## Conclusion

This project demonstrates the application of Natural Language Processing and Machine Learning to customer support ticket classification and prioritization.

It includes data preprocessing, TF-IDF feature extraction, Logistic Regression models, model evaluation, confusion matrices, and sample predictions.

The project provides a foundation for developing an automated support ticket management system, with further improvements needed to achieve reliable real-world performance.

## Internship

**Organization:** Future Interns

**Track:** Machine Learning

**Task:** Task 2 – Support Ticket Classification & Prioritization

**Tools:** Python, NLP, Scikit-learn and Jupyter Notebook