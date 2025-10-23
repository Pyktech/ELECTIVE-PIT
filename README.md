# Employment Status Predictor

A Streamlit-based web application that analyzes and predicts underemployment or unemployment status in the Philippines based on PSA (Philippine Statistics Authority) data.

## Project Overview
This application uses machine learning (Decision Tree Classifier) to predict employment status based on various factors such as hours worked, sector, age group, sex, and education level. The project is part of the PIT 2025 initiative.

## Features
- Interactive data visualization
- Machine learning model training and evaluation
- Real-time prediction of employment status
- Model performance metrics and analysis
- Responsive and user-friendly interface

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Pyktech/ELECTIVE-PIT.git
   cd ELECTIVE-PIT
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
1. Place your dataset in the `data/` directory
2. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```
3. Open your web browser and navigate to the provided local URL (usually http://localhost:8501)

## Project Structure
```
project_root/
├── app.py                     # Main Streamlit application
├── model_utils.py             # Data preprocessing and model training
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── data/                      # Directory for data files
│   └── TABLE 3 Underemployed Persons by Hours Worked and Sector, and Unemployed Persons by Age Group, Sex, and Highest Grade Completed_Jan25.xlsx
└── .gitignore                 # Git ignore file
```

## Team
- Asio
- Barillo
- Fernandez

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments
- Philippine Statistics Authority (PSA) for the dataset
- PIT 2025 for the project framework
