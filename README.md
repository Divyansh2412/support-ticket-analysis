# Support Ticket Analysis

## Project Overview
This project analyzes customer support tickets to extract insights such as ticket volume trends, common issues, and sentiment analysis. It also includes a machine learning model to classify tickets into categories based on their text content.

## Features
- Exploratory Data Analysis (EDA) of ticket volume over time.
- Sentiment analysis using NLTK’s VADER sentiment tool.
- Text classification model to automatically categorize tickets.
- Streamlit app for interactive visualization and predictions.

## Dataset
The dataset contains the following columns:
- `ticket_id`: Unique identifier for each support ticket.
- `created_at`: Timestamp when the ticket was created.
- `text`: The textual content of the ticket.
- `label` (optional): The category label for supervised learning.

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
````

### 2. Run Exploratory Data Analysis

```bash
python scripts/eda.py
```

### 3. Train the Classification Model

```bash
python scripts/train_model.py
```

### 4. Run Streamlit Web App (optional)

```bash
streamlit run streamlit_app.py
```

## Project Structure

```
support_ticket_analysis/
├── data/                    # Dataset CSV files
├── notebooks/               # Jupyter notebooks for exploration
├── scripts/                 # Python scripts (EDA, training, prediction)
├── streamlit_app.py         # Streamlit application
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## Technologies Used

* Python 3
* Pandas, NumPy for data manipulation
* Matplotlib, Seaborn for visualization
* Scikit-learn for machine learning
* NLTK for sentiment analysis
* Streamlit for the interactive web app

## Author

Divyansh Miyan Bazaz

## License

This project is licensed under the MIT License.

```
