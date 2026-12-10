"""Text normalization, vocabulary and CTC decoding — copied unchanged from the training notebook
(speech-final-project.ipynb). Keep this file in sync with the notebook the model was trained with."""
import re
import unicodedata

import numpy as np

# ── Character inventory ─────────────────────────────────────────────────────
# Arabic letters that can carry a diacritic (same range the official repo uses)
LETTERS = [chr(c) for c in range(0x0621, 0x063B)] + [chr(c) for c in range(0x0641, 0x064B)]
LETTER_SET = set(LETTERS)

# The 8 single diacritics: fathatan, dammatan, kasratan, fatha, damma, kasra, shadda, sukun
SINGLE_DIACS = ["\u064b", "\u064c", "\u064d", "\u064e", "\u064f", "\u0650", "\u0651", "\u0652"]
SHADDA = "\u0651"
# Shadda can be combined with a vowel. After NFC the vowel always comes BEFORE the shadda.
SHADDA_COMBOS = [d + SHADDA for d in SINGLE_DIACS[:6]]
VALID_DIACS = SINGLE_DIACS + SHADDA_COMBOS      # 14 valid "diacritic labels" (paper §3, "Label design")

DIAC_RANGE = "\u064b-\u0652"                    # regex range that covers all diacritic code points


def normalize_text(text):
    """Paper §4.2: NFC + collapse whitespace (+ drop unspoken symbols)."""
    text = unicodedata.normalize("NFC", text)                      # one canonical form for every character
    # remove marks that would split words or are not pronounced: tatweel, dagger alef, Quranic marks, zero-width chars
    text = re.sub("[\u0640\u0670\u06d6-\u06dc\u06df-\u06ed\u200b-\u200f\u202a-\u202e\ufeff]", "", text)
    # everything that is not an Arabic letter, a diacritic or a space becomes a space (punctuation, digits, Latin)
    text = re.sub("[^\u0621-\u063a\u0641-\u064a\u064b-\u0652 ]", " ", text)
    return re.sub(" +", " ", text).strip()                         # collapse repeated spaces


def strip_diacritics(text):
    """Undiacritized version of a text (this is the 'input transcript' u of the paper)."""
    return re.sub(f"[{DIAC_RANGE}]", "", text)


def letter_groups(text):
    """Split text into (character, diacritics-that-follow-it) pairs: 'كَتَبَ' → [('ك','َ'), ('ت','َ'), ('ب','َ')]."""
    return re.findall(f"([^{DIAC_RANGE}])([{DIAC_RANGE}]*)", text)


def diacritic_coverage(text):
    """DCov (paper §4.4): fraction of diacritizable letters that carry a diacritic."""
    letters = [(c, d) for c, d in letter_groups(text) if c in LETTER_SET]
    if not letters:
        return 0.0
    return sum(1 for _, d in letters if d) / len(letters)


BLANK, UNK, WORD_SEP, NO_DIAC = "<pad>", "<unk>", "|", "<no_diac>"
# Token list. Position in the list = token id. The CTC blank MUST be id 0 (we also pass it as pad_token_id to the model).
vocab_tokens = [BLANK, UNK, WORD_SEP, NO_DIAC] + LETTERS + VALID_DIACS
token2id = {t: i for i, t in enumerate(vocab_tokens)}
id2token = {i: t for t, i in token2id.items()}

BLANK_ID, UNK_ID, WORD_SEP_ID, NO_DIAC_ID = (token2id[t] for t in (BLANK, UNK, WORD_SEP, NO_DIAC))
# "Wildcard" set W of the paper (§3.2): what may appear in a diacritic slot = 14 diacritic labels + <no_diac>.
# (The CTC blank is not listed here: CTC may always insert blanks between labels by itself.)
SLOT_IDS = [token2id[d] for d in VALID_DIACS] + [NO_DIAC_ID]


def encode_text(text):
    """Normalized diacritized text → list of token ids (letter, diacritic, letter, diacritic, ...).
    Returns None if the text contains something we cannot represent (utterance is then skipped)."""
    ids = []
    for ch, diacs in letter_groups(text):
        if ch == " ":
            if diacs:                       # a diacritic after a space is an annotation error
                return None
            ids.append(WORD_SEP_ID)         # words are separated by the '|' token
            continue
        if ch not in LETTER_SET:
            return None
        ids.append(token2id[ch])            # the base letter
        if diacs == "":
            ids.append(NO_DIAC_ID)          # letter without diacritic → explicit <no_diac>
        elif diacs in token2id:
            ids.append(token2id[diacs])     # one (possibly merged) diacritic label
        else:
            return None                     # unusual combination (e.g. two vowels) → skip utterance
    return ids


def ids_to_text(ids):
    """Token ids → text. '|' becomes a space, special tokens vanish, letters+diacritics are concatenated."""
    out = []
    for k in ids:
        tok = id2token[k]
        if tok == WORD_SEP:
            out.append(" ")
        elif tok in (BLANK, UNK, NO_DIAC):
            continue
        else:
            out.append(tok)
    return re.sub(" +", " ", "".join(out)).strip()


def greedy_ctc_decode(log_probs):
    """Default CTC decoding (Fig. 2a): best token per frame → merge repeats → drop blanks."""
    best = log_probs.argmax(axis=-1)                                           # best token at each frame
    merged = [int(k) for i, k in enumerate(best) if i == 0 or k != best[i - 1]]  # 'aaabb' → 'ab'
    return [k for k in merged if k != BLANK_ID]                                # remove blanks


def build_lattice(plain_text):
    """Undiacritized text → the lattice (Eq. 4–5).
    allowed[j]  = token ids that output position j may take
    slot_pos[i] = which output position is the diacritic slot of source character i"""
    allowed, slot_pos = [], {}
    for i, ch in enumerate(plain_text):
        if ch == " ":
            allowed.append([WORD_SEP_ID])            # word boundary is fixed
        else:
            allowed.append([token2id[ch]])           # Eq. (5): the letter itself, nothing else
            slot_pos[i] = len(allowed)               # remember where this letter's slot is
            allowed.append(list(SLOT_IDS))           # Eq. (4): wildcard → any diacritic label or <no_diac>
    return allowed, slot_pos


def pattern_string(plain_text):
    """Human-readable pattern like the paper's 'c1.c2.c3.'  ('.' = wildcard slot, '|' = word boundary)."""
    return "".join("|" if ch == " " else ch + "." for ch in plain_text)


def constrained_ctc_viterbi(log_probs, allowed, blank_id=0):
    """Best CTC path whose collapsed output picks exactly one token from allowed[j] at every position j.
    log_probs : (T, V) numpy array, log-probabilities from the model
    allowed   : list of lists of token ids (from build_lattice)
    Returns (chosen token id per position, score). chosen is None when no valid path exists
    (this happens only if the audio has fewer frames than the pattern needs)."""
    T, N = log_probs.shape[0], len(allowed)
    if N == 0:
        return [], 0.0

    # 1) Create the states: blank_0, labels of pos 0, blank_1, labels of pos 1, ..., blank_N
    state_tok, blank_state, label_states, label_pos = [], [], [], {}
    for j in range(N):
        blank_state.append(len(state_tok)); state_tok.append(blank_id)
        ids_here = []
        for k in allowed[j]:
            label_pos[len(state_tok)] = j
            ids_here.append(len(state_tok)); state_tok.append(k)
        label_states.append(ids_here)
    blank_state.append(len(state_tok)); state_tok.append(blank_id)    # last blank after the final position
    S = len(state_tok)

    # 2) For every state list the states it may come from in the previous frame (the CTC moves above)
    preds = [[] for _ in range(S)]
    for j in range(N + 1):
        b = blank_state[j]
        preds[b] = [b] + (label_states[j - 1] if j > 0 else [])        # blank continues, or a label just ended
    for j in range(N):
        for s, k in zip(label_states[j], allowed[j]):
            p = [s, blank_state[j]]                                    # same token continues / came from blank
            if j > 0:                                                  # came straight from previous position,
                p += [q for q, k2 in zip(label_states[j - 1], allowed[j - 1]) if k2 != k]  # only if token differs
            preds[s] = p
    width = max(len(p) for p in preds)
    P = np.full((S, width), S, dtype=np.int64)       # index S = dummy state whose score is always -inf (padding)
    for s, p in enumerate(preds):
        P[s, :len(p)] = p

    # 3) Viterbi over the frames
    emit = log_probs[:, np.array(state_tok)]          # (T, S): log-prob of each state's token at each frame
    score = np.full(S + 1, -np.inf, dtype=np.float32)
    start = [blank_state[0]] + label_states[0]        # a path may start with a blank or with position 0
    score[start] = emit[0, start]
    back = np.zeros((T, S), dtype=np.int32)           # back[t, s] = best previous state, used to walk back
    rows = np.arange(S)
    for t in range(1, T):
        cand = score[P]                               # (S, width): previous score of every possible predecessor
        arg = cand.argmax(axis=1)                     # best predecessor of each state
        back[t] = P[rows, arg]
        score[:S] = cand[rows, arg] + emit[t]         # best score so far + this frame's log-prob
    ends = [blank_state[N]] + label_states[N - 1]     # a path may end after the last position or in a blank
    final = score[ends]
    if not np.isfinite(final.max()):
        return None, float("-inf")

    # 4) Walk back from the best end state, then read off the token chosen for each position
    s = ends[int(final.argmax())]
    path = [0] * T
    for t in range(T - 1, 0, -1):
        path[t] = s
        s = int(back[t, s])
    path[0] = s
    chosen = [None] * N
    for s in path:
        if s in label_pos:
            chosen[label_pos[s]] = state_tok[s]
    return chosen, float(final.max())


def constrained_diacritize(log_probs, plain_text):
    """Audio log-probs + undiacritized text → diacritized text. The base letters are copied from the input,
    so they can never change; the model only decides each diacritic."""
    allowed, slot_pos = build_lattice(plain_text)
    chosen, _ = constrained_ctc_viterbi(log_probs, allowed, BLANK_ID)
    out = []
    for i, ch in enumerate(plain_text):
        out.append(ch)
        if chosen is not None and i in slot_pos:
            tok = id2token[chosen[slot_pos[i]]]
            if tok != NO_DIAC:                       # <no_diac> means "write nothing"
                out.append(tok)
    return "".join(out)
