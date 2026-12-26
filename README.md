\# AERIS AI

\### Predictive Maintenance \& Equipment Health Intelligence



AERIS AI is a machine learning-based predictive maintenance platform designed to estimate equipment degradation, predict Remaining Useful Life (RUL), detect abnormal operating behaviour, and support proactive maintenance decisions.



\## Key Features



\- \*\*Remaining Useful Life Prediction:\*\* Estimates the number of operational cycles remaining before equipment failure.

\- \*\*Anomaly Detection:\*\* Identifies unusual sensor behaviour using an Isolation Forest model.

\- \*\*Maintenance Risk Analysis:\*\* Supports equipment health monitoring and maintenance prioritisation.

\- \*\*Interactive Dashboard:\*\* Presents predictions, anomaly insights, and visual reports through Streamlit.

\- \*\*REST API:\*\* Provides prediction functionality through a FastAPI backend.

\- \*\*Prediction History:\*\* Stores local prediction records using SQLite.



\## Machine Learning Models



| Component | Model |

|---|---|

| RUL Prediction | HistGradientBoosting Regressor |

| Anomaly Detection | Isolation Forest |



\### Model Evaluation



The capped Remaining Useful Life model was evaluated using the NASA C-MAPSS FD001 dataset.



| Metric | Result |

|---|---:|

| Mean Absolute Error (MAE) | 14.14 cycles |

| Root Mean Squared Error (RMSE) | 18.97 cycles |



\*These results are from the project's current evaluation. Performance may vary across datasets and operating conditions.\*



\## Technology Stack



\- Python

\- NumPy and Pandas

\- Scikit-learn

\- Matplotlib

\- Streamlit

\- FastAPI

\- SQLite

\- Joblib



\## Project Structure



```text

predictive-maintenance-ai/

├── api/

│   └── main.py

├── dashboard/

│   └── app.py

├── database/

│   └── history.py

├── models/

│   ├── anomaly\_model.joblib

│   ├── rul\_model.joblib

│   └── rul\_model\_capped\_125.joblib

├── reports/

│   └── Visualisation images

├── src/

│   ├── train\_model.py

│   ├── train\_baseline\_model.py

│   ├── anomaly\_detection.py

│   ├── prepare\_data.py

│   └── ...

├── requirements.txt

└── README.md

```



\## Installation



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd predictive-maintenance-ai

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



\### 3. Activate the environment



Windows PowerShell:



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



\### 4. Install dependencies



```bash

pip install -r requirements.txt

```



\## Running the Application



\### Streamlit Dashboard



```bash

streamlit run dashboard/app.py

```



\### FastAPI Backend



```bash

uvicorn api.main:app --reload

```



API documentation:



http://127.0.0.1:8000/docs



\## Dataset



This project uses the NASA C-MAPSS turbofan engine degradation simulation dataset.



The dataset is not included in this repository. Download the NASA C-MAPSS dataset separately and place the required files in the `data/raw/` directory.



\## Model Artifacts



Pre-trained model files are provided in the `models/` directory.



\## Disclaimer



AERIS AI is an experimental machine learning project developed for predictive maintenance research and portfolio demonstration. Its predictions should not be used as the sole basis for real-world industrial safety or maintenance decisions.



\## Author



Developed as an AI and Machine Learning portfolio project.

