# ⚡ AI Smart Load Forecasting System

A final year B.Tech Electrical Engineering project that uses **AI/ML** to forecast electricity demand for the next 5 hours and provide actionable suggestions.  
Built with **Python, Flask, scikit-learn, and Chart.js**.

---

## 📌 Project Overview
Electricity demand forecasting is critical for grid stability and efficient energy management.  
This project leverages **historical load data, weather conditions, and calendar features** to predict short-term demand and guide operators with smart suggestions.

- **Input:** Previous hour load (MW), optional weather features.  
- **Output:** Next 5-hour load forecast + actionable suggestions.  
- **Suggestions:**  
  - 🔴 High Load → Activate backup / demand response  
  - 🟡 Moderate Load → Shift non-critical loads  
  - 🟢 Normal Load → No action needed  

---

## 🛠️ Tech Stack
- **Backend:** Python, Flask  
- **ML Model:** RandomForestRegressor (scikit-learn)  
- **Frontend:** HTML, Bootstrap, Chart.js  
- **Data:** Delhi SLDC (5-min resolution, resampled hourly) + weather/holiday features  

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/deepanshu01-dev/smart-load-forecast.git
cd smart-load-forecast

2. Create virtual environment

python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

3. Install dependencies
pip install -r requirements.txt

4. Train the model
python train_model.py

This generates:
- smart_load_model.pkl → trained model
- model_features.pkl → feature list


5. Run Flask app
python app.py

Open browser at: http://127.0.0.1:5000 (127.0.0.1 in Bing)

📊 Demo
- Enter previous hour load (MW) in the input box.
- System predicts next 5 hours demand.
- Results are shown in a line chart with traffic-light style suggestions


🔮 Future Scope
- Integrate real-time weather API for automatic inputs.
- Deploy on cloud (Heroku/Azure/AWS) for live demo.
- Extend to multi-region forecasting using national datasets.
- Explore LSTM/GRU deep learning models for improved accuracy.


📝 License
This project is for academic/research purposes only.
Dataset sources: Delhi SLDC, weather archives.
License: CC BY-NC-SA 4.0
