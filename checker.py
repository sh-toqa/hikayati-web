"""Compare what the child read with the page text, word by word.

Vowel marks — confidence check (goodness of pronunciation):
  For every word the model scores two readings of the whole page with the CTC Viterbi from the notebook:
    A) the page exactly as printed (the book's vowel marks)
    B) the same, but this one word's vowel marks are free (the best ones the model can find)
  margin = score(B) - score(A) is how much better the audio fits some other marks than the printed ones
  (a log-likelihood ratio; 0 = the printed marks are already the best). The word is flagged only if the
  margin is larger than DIAC_THRESHOLD. Where the book prints no mark on a letter there is nothing to
  check, so that letter is free in both A and B.

Letters (optional, CHECK_LETTERS=1) — free (greedy) decoding compared with the page words.
"""
import os
from difflib import SequenceMatcher

from decoding import (BLANK_ID, NO_DIAC, SLOT_IDS, WORD_SEP_ID, constrained_ctc_viterbi, greedy_ctc_decode,
                      id2token, ids_to_text, letter_groups, normalize_text, strip_diacritics, token2id)

# How much better (in log-likelihood, nats) another set of marks must fit the audio before a word is flagged.
# 0 would flag every word where the model prefers anything else; higher = fewer, surer flags.
# Tune it on your own recordings (evaluation set).
DIAC_THRESHOLD = float(os.environ.get("DIAC_THRESHOLD", "3.0"))

_NAMES = {"َ": "فتحة", "ُ": "ضمة", "ِ": "كسرة", "ْ": "سكون",
          "ً": "تنوين فتح", "ٌ": "تنوين ضم", "ٍ": "تنوين كسر", "ّ": "شدة"}


class AlignmentError(ValueError):
    """The recording is too short for the page text (no CTC path exists)."""


def mark_name(d):
    if not d:
        return "بدون حركة"
    if len(d) == 2 and d[1] == "ّ":
        return "شدة مع " + _NAMES.get(d[0], "حركة")
    return _NAMES.get(d, "حركة")


# ── vowel marks ──────────────────────────────────────────────────────────────
def build_reference(expected):
    """Lattice of the page as printed. Returns (allowed, slots_of_word):
    allowed[j]       token ids allowed at output position j
    slots_of_word[w] positions of the diacritic slots of word w that carry a printed mark"""
    allowed, slots_of_word, w = [], [[]], 0
    for ch, marks in letter_groups(expected):
        if ch == " ":
            allowed.append([WORD_SEP_ID])
            slots_of_word.append([])
            w += 1
            continue
        allowed.append([token2id[ch]])
        if marks and marks in token2id:                      # printed mark -> fixed to it in reading A
            slots_of_word[w].append(len(allowed))
            allowed.append([token2id[marks]])
        else:                                                # no printed mark -> nothing to check, free
            allowed.append(list(SLOT_IDS))
    return allowed, slots_of_word


def reading_of(expected_word, chosen, positions_in_word):
    """Rebuild the word with the marks the model chose (for display)."""
    out, k = [], 0
    for ch, marks in letter_groups(expected_word):
        out.append(ch)
        if marks:
            tok = id2token[chosen[positions_in_word[k]]]
            out.append("" if tok == NO_DIAC else tok)
            k += 1
    return "".join(out)


def diacritic_hint(expected, said):
    """First letter whose printed mark differs: 'على حرف «ك»: المكتوب ضمة، وأنت قرأتها فتحة.'"""
    for (ch, d_exp), (_, d_said) in zip(letter_groups(expected), letter_groups(said)):
        if d_exp and d_exp != d_said:
            return f"على حرف «{ch}»: المكتوب {mark_name(d_exp)}، وأنت قرأتها {mark_name(d_said)}."
    return "انتبه لحركات هذه الكلمة واقرأها كما هي مكتوبة."


def check_marks(log_probs, expected):
    """Returns one dict per word: {said, margin, wrong}."""
    allowed, slots_of_word = build_reference(expected)
    _, score_a = constrained_ctc_viterbi(log_probs, allowed, BLANK_ID)
    if score_a == float("-inf"):
        raise AlignmentError("recording too short for this page")

    results = []
    for w, word in enumerate(expected.split()):
        slots = slots_of_word[w]
        if not slots:                                        # no printed marks in this word
            results.append({"said": word, "margin": 0.0, "wrong": False})
            continue
        free = [list(SLOT_IDS) if j in slots else a for j, a in enumerate(allowed)]
        chosen, score_b = constrained_ctc_viterbi(log_probs, free, BLANK_ID)
        margin = max(0.0, score_b - score_a)
        said = reading_of(word, chosen, slots) if chosen else word
        results.append({"said": said, "margin": round(margin, 2),
                        "wrong": margin > DIAC_THRESHOLD and said != word})
    return results


# ── letters (only with CHECK_LETTERS=1) ──────────────────────────────────────
def letter_hint(expected, said):
    exp_l, said_l = strip_diacritics(expected), strip_diacritics(said)
    for op, a1, a2, b1, b2 in SequenceMatcher(a=exp_l, b=said_l, autojunk=False).get_opcodes():
        if op == "replace":
            return f"قلتَ «{said_l[b1:b2]}» بدل «{exp_l[a1:a2]}». انتبه لنطق هذا الحرف."
        if op == "delete":
            return f"لم يظهر حرف «{exp_l[a1:a2]}» في قراءتك."
        if op == "insert":
            return f"أضفتَ «{said_l[b1:b2]}» إلى الكلمة."
    return "انتبه لنطق حروف هذه الكلمة."


def letter_check(log_probs, plain_words):
    """Free (greedy) decoding aligned to the page words -> {word index: what was heard (None = skipped)}."""
    greedy_full = ids_to_text(greedy_ctc_decode(log_probs)).split()
    greedy_words = [strip_diacritics(w) for w in greedy_full]
    letter_said = {}
    for op, a1, a2, b1, b2 in SequenceMatcher(a=plain_words, b=greedy_words, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        for k, i in enumerate(range(a1, a2)):
            j = b1 + k
            letter_said[i] = greedy_full[j] if (op == "replace" and j < b2) else None
    return letter_said


# ── page ─────────────────────────────────────────────────────────────────────
def check_page(log_probs, page, check_letters=False):
    """log_probs: (T, V) numpy array from the model. page: one entry of book.json["pages"].

    Returns {"page", "total", "correct", "threshold", "check_letters",
             "words": [{index, expected, said, status, hint, margin}]}
    status is "ok", "diacritic" (wrong vowel mark), "letter" (wrong letter sound) or "missed".
    """
    expected = normalize_text(page["text"])                 # diacritized page text, punctuation removed
    exp_words = expected.split()
    marks = check_marks(log_probs, expected)
    letter_said = letter_check(log_probs, strip_diacritics(expected).split()) if check_letters else {}

    words = []
    for i, exp in enumerate(exp_words):
        m = marks[i]
        if i in letter_said:
            said = letter_said[i] or ""
            status = "letter" if said else "missed"
            hint = letter_hint(exp, said) if said else "لم أسمع هذه الكلمة. اقرأها بصوت أوضح."
        elif m["wrong"]:
            said, status, hint = m["said"], "diacritic", diacritic_hint(exp, m["said"])
        else:
            said, status, hint = m["said"], "ok", ""
        words.append({"index": i, "expected": exp, "said": said, "status": status, "hint": hint,
                      "margin": m["margin"]})

    correct = sum(w["status"] == "ok" for w in words)
    return {"page": page["page"], "total": len(words), "correct": correct, "words": words,
            "threshold": DIAC_THRESHOLD, "check_letters": check_letters}