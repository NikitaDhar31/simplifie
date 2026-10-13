# Learn in Minutes - AI PDF Learning Assistant

Upload a short (4-5 page) PDF lesson. The app extracts the text **on your computer**, sends only that text to
Claude Haiku (one API request), and shows a **Summary**, **Learn** (simple explanations + examples),
**Visualise** (clickable step-by-step diagram) and **Quiz** (5 multiple-choice questions with score and retry).

## Setup on Windows (PowerShell)

Run these in the project folder (`D:\AI Agents\Claude\PDF-FunLearning`).

```powershell
# 1. Create a virtual environment (a private folder of Python packages just for this project)
python -m venv .venv

# 2. Activate it (your prompt will start with "(.venv)"). If PowerShell blocks this, run once:
#    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\Activate.ps1

# 3. Install the libraries listed in requirements.txt
pip install -r requirements.txt

# 4. Create your private settings file from the template, then open it and paste your key
Copy-Item .env.example .env
notepad .env          # change ANTHROPIC_API_KEY=your-api-key-here to your real key, save, close

# 5. Start the app (it opens in your browser at http://localhost:8501)
streamlit run app.py

# 6. Run the tests (they use fake API responses: no credits are used)
pytest
```

Alternative to `.env`: create `.streamlit\secrets.toml` containing `ANTHROPIC_API_KEY = "sk-ant-..."`
(it is git-ignored too). Restart the app after changing the key.

**API key note:** a Claude Pro subscription does *not* pay for API calls. You need credits on
console.anthropic.com. Without a key you can still upload a PDF and preview its text.

## Keeping costs low

- PDF reading is local and free; only the extracted text is sent, never the PDF file.
- **One** request per lesson. Switching tabs, answering quiz questions and revisiting the lesson never call the API.
- Results are cached in `.cache/` by a hash of (text + model + token limit + effort + prompt version). Uploading the same PDF again costs nothing. Tick "Ignore saved result" only when you want a fresh one.
- Hard limits (change in `.env`): `LEARN_MAX_INPUT_CHARS` (default 24,000), `LEARN_MAX_OUTPUT_TOKENS` (default 8,000), `LEARN_EFFORT` (`low` = less "thinking" = cheaper).
- At most one automatic retry, and only for network hiccups. Errors (bad key, rate limit, low credit) are explained, not retried.
- After each generation the app shows the real input/output token counts. Multiply by the per-token prices on Anthropic's pricing page to see what a PDF actually cost. **Measure a few PDFs before assuming a per-PDF price.**
- In the Anthropic Console you can set a monthly spend limit - recommended.

## How it works (architecture)

```
PDF bytes ──► pdf_extractor.py ──► text ──► generator.py ──► Claude (1 request) ──► JSON
                (local, PyMuPDF)             │  cache.py: same text = no request     │
                                             ▼                                       ▼
                                      (cache hit: skip)                    lesson.py validates JSON
                                                                                    │
                                          app.py (Streamlit) ◄── Lesson object ◄────┘
                                          tabs: Summary | Learn | Visualise | Quiz (quiz.py = scoring)
```

| File | Job |
|---|---|
| `app.py` | The screen. Streamlit re-runs it on every click, so results live in `st.session_state`. |
| `config.py` | Settings + API-key lookup (env var / `.env` / Streamlit secrets). Never prints the key. |
| `pdf_extractor.py` | Validates the PDF (empty, corrupt, encrypted, too big, scanned/no text) and extracts text. |
| `generator.py` | Builds the prompt, calls Claude once, turns API errors into plain English, uses the cache. |
| `lesson.py` | The JSON schema we ask for and strict validation of the reply (untrusted input). |
| `cache.py` | Disk cache keyed by content hash. |
| `quiz.py` | Quiz state and scoring (no Streamlit, easy to test). |
| `tests/` | pytest suite with a fake Anthropic client. |

Honesty features: the prompt tells the model to stay faithful to the PDF; analogies and real-world
examples are labelled in the UI as illustrations, not claims from the PDF.

## Limitations (version 1)

- No OCR: scanned PDFs are detected and rejected with an explanation.
- Text longer than the input limit must be truncated (you are asked) or a shorter PDF used.
- Diagram quality depends on the lesson; if the model's diagram is malformed the rest of the lesson still works.
- Text-only extraction: tables and images in the PDF are not interpreted.
- The live Claude call has not been exercised by the author's tests (mocked only) - see handover notes.
