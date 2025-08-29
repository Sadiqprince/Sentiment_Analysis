How to run
1) Install system deps for OCR (Tesseract):
- Windows: https://github.com/UB-Mannheim/tesseract/wiki (install it and note the path)
- macOS (Homebrew): brew install tesseract
- Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y tesseract-ocr


2) Create a venv (recommended) and install Python packages:
pip install -U streamlit pillow pytesseract transformers torch torchvision torchaudio
pip install -U wordcloud yake matplotlib pandas numpy


(Optional heavy but useful)
pip install -U spacy
python -m spacy download en_core_web_sm


3) Run the app:
streamlit run advanced_sentiment_app.py


Notes
- First run will download Hugging Face models (requires internet).
- If Tesseract isn't found on Windows, set pytesseract.pytesseract.tesseract_cmd to the installed exe path.
