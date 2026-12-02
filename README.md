# FinSight – Personal Finance Analytics & Expense Forecasting Platform

A Python-based personal finance management and analytics application built with Streamlit. FinSight helps users track income and expenses, analyze spending patterns, manage budgets, set financial goals, and forecast future expenses using Machine Learning.

## Overview

FinSight is designed to make personal financial management easier through interactive dashboards, data analytics, and expense forecasting.

Users can securely manage their financial transactions, monitor monthly spending, understand their financial habits, and generate reports.

## Features

### 1. User Authentication
- User registration and login.
- Secure password hashing using PBKDF2.
- User-specific financial data.
- Account-based data isolation.

### 2. Financial Dashboard
- Total income and expenses.
- Net savings overview.
- Monthly financial summaries.
- Interactive financial visualizations.

### 3. Transaction Management
- Add and manage income and expenses.
- Store transactions in an SQLite database.
- Import transaction data using CSV files.
- Export transaction data.

### 4. Advanced Financial Analytics
- Monthly income and expense analysis.
- Category-wise spending analysis.
- Spending trends and insights.
- Savings rate calculations.
- Date-filtered financial analysis.

### 5. Expense Forecasting
- Predict future expenses using Machine Learning.
- Compare multiple forecasting models.
- Linear Regression and Random Forest.
- Model evaluation using MAE, RMSE, and R².
- Historical expense analysis.

### 6. Budget Management
- Create and manage budgets.
- Monitor spending against budget limits.
- Track financial goals.
- View savings progress.

### 7. Financial Assistant
- Rule-based financial assistant.
- Answers questions about income and expenses.
- Provides spending and budget insights.
- Supports financial goal and forecast-related queries.

### 8. Reports & Export
- Generate PDF financial reports.
- Download filtered transaction data as CSV.
- Export monthly and custom date-range reports.
- Import transaction data through CSV.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| SQLite | Database management |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning and forecasting |
| Plotly | Interactive charts and visualizations |
| ReportLab | PDF report generation |
| HTML | UI content formatting |

## Development Tools

- Visual Studio Code
- Python Virtual Environment (`venv`)
- PowerShell
- Web Browser

## Machine Learning

FinSight uses historical monthly expense data to forecast future spending.

The forecasting module compares different approaches, including:

- Baseline forecasting
- Linear Regression
- Random Forest Regression

Models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The best-performing model is selected based on forecast error metrics when sufficient historical data is available.

## Installation & Setup

### Prerequisites

- Python 3.10 or later
- Visual Studio Code
- pip

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd FINSIGHT_2.0
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python -m streamlit run streamlit_app.py
```

The application will open in your default web browser.

## Database

FinSight uses SQLite for local data storage.

The database manages:
- User accounts
- Transactions
- Budgets
- Financial goals

The application uses user-specific data access to keep accounts separated.

## Project Testing

The project includes automated tests for major application components.

Test coverage includes:
- Authentication
- Database operations
- User data isolation
- Financial analytics
- Expense forecasting
- Financial assistant
- PDF and CSV reports
- Streamlit page rendering

Run tests using:

```bash
python -m pytest
```

## Security

- Passwords are stored as salted PBKDF2 hashes.
- User data is separated by account.
- User-provided content is escaped before HTML rendering.
- Destructive actions use confirmation steps.
- Local database files and backups should not be committed to public repositories.

## Project Status

**FinSight 2.0 – Development completed**

The major application upgrades and reported visual quality checks have been completed. GitHub publication and deployment are separate future steps.

## Future Enhancements

- Cloud database integration.
- Improved financial forecasting.
- More advanced financial insights.
- Additional financial visualization options.
- Deployment for public access.

## Developer

**Yashwanth M.**

B.Sc. Computer Science  
Aspiring Data Analyst

---

*FinSight – Making Personal Finance Smarter Through Data Analytics.*
