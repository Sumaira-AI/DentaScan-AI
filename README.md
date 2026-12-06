# DentaScan AI (Streamlit edition)

Put your trained weights at `models/best.pt`, then:

```bash
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501. After the first install, only `venv\Scripts\activate` and `streamlit run app.py` are needed (or double-click `run.bat`).

AI decision-support tool, not a diagnosis. Findings must be confirmed by a licensed dentist.
