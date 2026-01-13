# streamlit-diseases-prediction

A small Streamlit app that predicts diseases from selected symptoms using a Random Forest classifier.

## ✅ Features
- Interactive symptom selection and prediction
- BMI calculation with gauge visualization
- Top-5 disease probabilities shown with Plotly charts
- Trained model using `scikit-learn` and dataset `Training.csv`

## 💻 Installation
1. Create and activate a virtual environment (recommended)

   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the app:

   ```bash
   streamlit run main.py
   ```

## 🧭 Usage
- Select `Sex`, `Age`, `Height`, `Weight` and pick your symptoms.
- Click the **🔍 Predict** button to see BMI, top disease probabilities, and dataset statistics.

## 📁 Data
The project uses `Training.csv` (included in the repository) to train the model.

## ⚠️ Notes
- The app currently trains the model on startup; for production, consider saving/loading a pre-trained model to speed up startup.

## 🤝 Contributing
Contributions and improvements are welcome — open an issue or submit a pull request.

## 📄 License
Specify a license for your project (e.g., MIT) or remove this section if not applicable.
