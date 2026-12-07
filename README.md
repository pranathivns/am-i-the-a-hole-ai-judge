# Am I the A-hole? — AI Argument Judge

A local MVP that turns a chat screenshot into an editable transcript, classifies potentially harmful wording, and gives a cautious, context-aware verdict.

## Run it

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000. PaddleOCR is loaded when the first image is uploaded. For a lighter install, replace PaddleOCR packages with `easyocr`. OCR model packages can be large and may download model weights on first use.

## Publish a public link

The included `render.yaml` is configured for Render. To share the app, put these project files (excluding `.venv`) in a GitHub repository, then create a Render account and choose **New → Blueprint**, and select that repository. Render will build and publish it at a public `onrender.com` URL. The free service sleeps after 15 minutes without visitors and can take about a minute to wake up. PaddleOCR can take time to install and initialize.

To enable LLM verdicts, set `OPENAI_API_KEY` (optionally `OPENAI_MODEL`) before starting the server. Without a key, a transparent rule-based verdict is returned. To add the optional Hugging Face `unitary/toxic-bert` classifier set `USE_HF_CLASSIFIER=1`; its first use downloads model weights.

## API

- `POST /extract` — multipart image field `file`; returns transcript, estimated speakers and OCR metadata.
- `POST /analyze` — JSON `{ "conversation": [{"speaker":"You","text":"..."}], "speakers":["You","Them"] }`.
- `GET /health` — local service status.

Speaker attribution is an estimate from message alignment. Review the extracted transcript and speaker labels before analysis. Screenshots are processed locally and temporary image files are deleted after OCR. The app does not persist uploads.

## Limits

The bundled text signals are a demo classifier, not a validated abuse detector. It can miss indirect or contextual behavior and can flag benign phrases. Verdict labels are shorthand for reflection, not objective findings; the application explicitly asks users to review context and opposing perspectives.
