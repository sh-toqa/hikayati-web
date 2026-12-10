# حِكَايَتِي بِصَوْتِي — Hikayati Bisawti (local website)

Pick a book, read each page aloud, and the model shows which words had a wrong vowel mark or a wrong letter sound.

```
app.py          FastAPI server: loads the model, serves the pages, /api/check
checker.py      compares the reading with the page text, word by word (+ hints in Arabic)
decoding.py     vocabulary + CTC decoding, copied from the training notebook
static/         index.html (library), read.html (reader), style.css
books/          one folder per book: book.json + images/
```

## Run it

**1. Install once** (Python 3.10–3.12 and **ffmpeg**)

* ffmpeg — Windows: `winget install ffmpeg` · Mac: `brew install ffmpeg` · Linux: `sudo apt install ffmpeg`
* then, in this folder:
```
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
hf auth login                    # paste a READ token (the model repo is private); older versions: huggingface-cli login
```

**2. Start** (put your own Hugging Face repo name)

Windows (PowerShell):
```
$env:MODEL_REPO="your-hf-username/hikayati-diactc"
uvicorn app:app --port 8000
```
Mac/Linux:
```
MODEL_REPO=your-hf-username/hikayati-diactc uvicorn app:app --port 8000
```
The first start downloads the model (1.17 GB) and keeps it cached. When you see `Uvicorn running on http://127.0.0.1:8000`,
open **http://localhost:8000** in Chrome, Edge or Firefox and allow the microphone.

`MODEL_REPO` can also be a local folder with the model files (e.g. `MODEL_REPO=model`).

**Work on the pages without the model:** `MOCK=1 uvicorn app:app --port 8000` (results are made up).

## How it works
1. `/read` shows the page picture full-screen with its text; arrows (or the ← → keys) turn pages.
2. «اقرأ الصفحة» starts recording; the panel shows the text, a live mic level and a timer.
3. «تحقّق» sends the recording to `POST /api/check` (`audio`, `book_id`, `page`).
   The server converts it with ffmpeg to 16 kHz, runs the model once and returns
   `{correct, total, words: [{expected, said, status, hint}]}` — status `ok` / `diacritic` / `letter` / `missed`.
4. The result appears on the page: stars, the wrong words underlined, tap one to see what you said and a hint.

The recording is processed in memory and never saved.

## Notes
* Expect a few seconds per check on a laptop CPU (it uses about 3–4 GB of RAM).
* «اسمع» uses the browser's own Arabic voice. If your computer has no Arabic voice installed, it may sound wrong or stay silent.
* Microphone access works on `localhost`. To open the site from your phone on the same Wi-Fi you would need HTTPS
  (e.g. a tunnel), because browsers only allow the mic on secure pages.
* Add a book: create `books/<book_id>/book.json` + `images/` (same format as the included book) and restart.

## Credits
Book: بُيُوتُ الْحَيَوَانَاتِ — translated by Dana Soleman, published by Education Above All (EAA), based on *Animal Homes*
written by Ashwitha Jayakumar, illustrated by Nafisa Nandini Crishna, published by Pratham Books, under CC BY 4.0 on StoryWeaver
(www.storyweaver.org.in). Full attribution in `books/storyweaver-226952/book.json`.
