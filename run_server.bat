@echo off
echo Starting XPharma Pipeline API...
echo Open http://localhost:8000/docs in your browser
cd /d %~dp0
python -m uvicorn app:app --reload --host 0.0.0.0 --port 8000
python -m streamlit run streamlit_app.py 
pause
