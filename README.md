<div dir="rtl" align="center">

# حِكَايَتِي بِصَوْتِي

</div>

<p align="center"><b>Hikayati Bisawti — "my story, in my voice"</b><br>
A reading website for children learning Arabic: pick a storybook, read each page aloud,<br>
and a speech model shows which words were read with the wrong vowel marks (ḥarakāt).</p>

<p align="center">
  <img src="docs/demo.gif" alt="Reading a page and getting feedback" width="720"><br>
  <sub>🔊 <a href="docs/demo.mp4">Watch the full demo with sound</a> (2 min)</sub>
</p>

---

## Features

- **Library** of storybooks with level and page count, plus *continue reading* (remembered in the browser).
- **Full-screen reader**: each page's illustration fills the screen, with smooth transitions between pages.
- **Record a page**: a floating panel with the page text, a live microphone level and a timer.
- **Ask before checking**: after stopping, choose *check*, *record again* or *cancel*.
- **Feedback on the page**: stars, a score (*"you read 10 of 13 words correctly"*), the wrong words underlined;
  tap a word to see the correct reading, what was heard, and a hint
  (*«على حرف «ك»: المكتوب ضمة، وأنت قرأتها فتحة.»*).
- **Runs locally**: the model runs on your machine; recordings are processed in memory and never saved.

## How it works

```
browser (MediaRecorder)  ──audio──▶  FastAPI  ──▶  ffmpeg (16 kHz mono)  ──▶  wav2vec2 CTC model
                                                                                  │ log-probabilities
                       ◀──── per-word result ────  checker  ◀──────────────────────┘
```

**The model.** [`jonatasgrosman/wav2vec2-large-xlsr-53-arabic`](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-arabic)
fine-tuned with CTC to output **fully diacritized Arabic** (54 tokens: letters, 14 diacritic labels, `<no_diac>`,
word separator, blank), trained on ClArTTS and ArVoice (≈ 62 h). It re-implements
*Constrained CTC Decoding for Efficient Diacritic Restoration* (Marew, Keleg, Aldarmaki — Interspeech 2026).

**Constrained decoding.** The page text is known, so the letters are fixed and the decoder only chooses the
diacritic after each letter (a lattice of *letter → any diacritic*, searched with a CTC Viterbi).

**Checking a page (confidence check).** For every word the page is scored twice:
**A** — with the book's vowel marks, **B** — with the best marks the model can find for that word.
The word is flagged only if B fits the audio better than A by more than `DIAC_THRESHOLD`
(a log-likelihood margin, default `3`). When the model is unsure the margin is small and nothing is flagged;
a clear mistake gives a large margin. Letters the book prints without a mark (the alif of «ال», long vowels)
are not judged. There are no hand-written special cases.

Optionally (`CHECK_LETTERS=1`) the free (greedy) transcription is also compared with the page to catch
wrong letter sounds (e.g. ض said as د) and skipped words.

### Model results (test sets, %)

| Test set | Decoding | WER | DER | CER |
|---|---|---|---|---|
| ClArTTS | unconstrained (greedy) | 16.06 | 4.34 | 3.09 |
| ClArTTS | **constrained** | **9.89** | **3.04** | **1.57** |
| ArVoice | unconstrained (greedy) | 27.81 | 4.75 | 9.10 |
| ArVoice | **constrained** | **18.57** | 4.76 | **2.43** |

DER = diacritic error rate. On ClArTTS constrained decoding significantly lowers DER (bootstrap 95% CI of the
difference [−1.62, −1.00]); on ArVoice the difference is not significant.

 
## Trained model and training
 
Weights: [toqash/hikayati-diactc](https://huggingface.co/toqash/hikayati-diactc).
Training and evaluation notebook: [`training/`](training/).

## Getting started

**Requirements:** Python 3.10–3.12, [ffmpeg](https://ffmpeg.org/), ~4 GB free RAM, access to the model
(a Hugging Face repo or a local folder with `config.json`, the weights, `preprocessor_config.json`, `vocab.json`).

```bash
# ffmpeg — Windows: winget install ffmpeg · macOS: brew install ffmpeg · Linux: sudo apt install ffmpeg
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
hf auth login                     # only if the model repo is private (read token)
```

Run:

```bash
# macOS / Linux
MODEL_REPO=<hf-user>/<model-repo> uvicorn app:app --port 8000

# Windows (PowerShell)
$env:MODEL_REPO="<hf-user>/<model-repo>"
uvicorn app:app --port 8000
```

Open **http://localhost:8000** and allow the microphone. The first start downloads the model (≈ 1.2 GB) and caches it.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_REPO` | — | Hugging Face repo id or local model folder |
| `DIAC_THRESHOLD` | `3` | How much better other vowel marks must fit before a word is flagged (higher = fewer flags) |
| `CHECK_LETTERS` | `0` | `1` = also check letter sounds and skipped words |
| `MOCK` | `0` | `1` = run without the model (made-up results), for working on the pages |

During development add `--reload`. Pages are sent with `Cache-Control: no-store`, so a normal refresh shows changes.

## API

| Method | Path | |
|---|---|---|
| `GET` | `/api/books` | list of books |
| `GET` | `/api/books/{book_id}` | one book with its pages |
| `POST` | `/api/check` | multipart form: `audio`, `book_id`, `page` |

`/api/check` returns:

```json
{
  "page": 6, "total": 13, "correct": 12, "threshold": 3.0, "check_letters": false,
  "words": [
    {"index": 1, "expected": "الْأَسْمَاكُ", "said": "الْأَسْمَاكَ", "status": "diacritic",
     "margin": 5.67, "hint": "على حرف «ك»: المكتوب ضمة، وأنت قرأتها فتحة."}
  ]
}
```

`status` is `ok`, `diacritic`, `letter` or `missed`. `margin` is returned for every word, so the threshold can be
tuned on your own recordings.

## Project structure

```
app.py          FastAPI server: model loading, /api/check, pages and book files
checker.py      per-word checking (confidence check for vowel marks, optional letter check)
decoding.py     vocabulary, normalization and CTC decoding (from the training notebook)
static/         index.html (library) · read.html (reader) · style.css
books/<id>/     book.json + images/
```

### Adding a book

Create `books/<book_id>/book.json` (same format as the included book) with an `images/` folder, then restart:

```json
{
  "book_id": "storyweaver-226952", "title": "بُيُوتُ الْحَيَوَانَاتِ", "level": 1,
  "license": "CC BY 4.0", "attribution": "…", "cover_image": "images/cover.jpg",
  "pages": [{"page": 2, "image": "images/page-02.jpg", "text": "تَعِيشُ الْحَيَوَانَاتُ فِي كُلِّ مَكَانٍ حَوْلَنَا."}]
}
```

The page text must be **fully vowelled** — the checker only judges letters that carry a printed mark.

## Limitations

- The model was trained on adult speech (ClArTTS, ArVoice). Children's voices are different; accuracy on children
  should be measured, and the model ideally fine-tuned on children's recordings.
- Results depend on the microphone and the room. Tune `DIAC_THRESHOLD` with a small set of clean readings and
  readings with planned mistakes.
- The model checks vowel marks; letter-sound checking (`CHECK_LETTERS=1`) relies on the free transcription and is
  less reliable.
- The microphone works on `localhost`; serving to other devices needs HTTPS.

## Credits

**Book.** بُيُوتُ الْحَيَوَانَاتِ (Arabic), translated by Dana Soleman, published by Education Above All (EAA)
(© Education Above All (EAA), 2021) based on the original story *Animal Homes* (English), written by
Ashwitha Jayakumar, illustrated by Nafisa Nandini Crishna, published by Pratham Books (© Pratham Books, 2019)
under a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license on StoryWeaver.
Read, create and translate stories for free on [www.storyweaver.org.in](https://storyweaver.org.in).
Changes: text transcribed per page; illustrations extracted from the PDF.

**Method.** Marew, Keleg, Aldarmaki. *Constrained CTC Decoding for Efficient Diacritic Restoration.* Interspeech 2026.

**Base model.** [jonatasgrosman/wav2vec2-large-xlsr-53-arabic](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-arabic).
**Data.** ClArTTS, ArVoice.

## License

The book text and illustrations are licensed under CC BY 4.0 (see Credits).
