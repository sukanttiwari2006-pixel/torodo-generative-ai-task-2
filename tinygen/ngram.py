"""A tiny n-gram text generator, written from scratch with the standard library.

It learns which word tends to follow the previous (n - 1) words in the
Jalrekha River Ferries (fictional) announcement corpus, then generates new
announcements one token at a time.

NOTE FOR INTERNS: the previous intern left this file half-finished and buggy.
Some functions raise NotImplementedError (marked TODO). Others run but give
wrong answers. The tests in tests/ describe the correct behaviour. Fix the
code, not the tests, and record every bug in FINDINGS.md.
"""
import html
import math
import re
from collections import Counter, defaultdict

BOS = "<s>"     # start of line (padding)
EOS = "</s>"    # end of line
UNK = "<unk>"   # any word not seen in training


# ---------------------------------------------------------------- cleaning
TIME_NORM_RE = re.compile(r"\b(\d{1,2})[:.](\d{2})(?:\s*(am|pm|hrs))?\b")


def normalise_time(text):
    """Rewrite every time in lower-case text as 24-hour HH:MM.

    Examples:
        "7:40 am"   -> "07:40"
        "7:40 pm"   -> "19:40"
        "12:15 pm"  -> "12:15"
        "12:10 am"  -> "00:10"
        "7.40"      -> "07:40"
        "07:40 hrs" -> "07:40"
        "19:05"     -> "19:05"
    A time is 1 or 2 digits, then ':' or '.', then exactly 2 digits.
    Text that is not a time (for example "jetty 2.") must not change.
    """
    def _replace(match):
        hour = int(match.group(1))
        minute = int(match.group(2))
        suffix = match.group(3)
        if suffix == "am":
            if hour == 12:
                hour = 0
        elif suffix == "pm":
            if hour != 12:
                hour += 12
        return f"{hour:02d}:{minute:02d}"

    return TIME_NORM_RE.sub(_replace, text)


def normalise_line(line):
    """Return one cleaned line.

    Rules, in this order:
      1. turn HTML entities back into characters (&amp; -> &)
      2. replace HTML tags such as <br> or <b> with a space
      3. lower-case everything
      4. rewrite times with normalise_time()
      5. collapse runs of spaces and tabs into one space; strip both ends
    """
    line = html.unescape(line)
    line = re.sub(r"<[^>]+>", " ", line)
    line = line.lower()
    line = normalise_time(line)
    line = " ".join(line.split())
    return line


def clean_corpus(raw_lines):
    """Turn raw corpus lines into training lines.

    Rules, in this order:
      1. normalise every line with normalise_line()
      2. drop empty lines
      3. drop lines that do not end with '.', '!' or '?' (they were cut off)
      4. drop exact duplicates, keeping the first one
    """
    seen = set()
    out = []
    for raw in raw_lines:
        line = normalise_line(raw)
        if not line or line[-1] not in ".!?":
            continue
        if line in seen:
            continue
        seen.add(line)
        out.append(line)
    return out


# -------------------------------------------------------------- tokens
TOKEN_RE = re.compile(r"\d{2}:\d{2}|[a-z0-9']+(?:-[a-z0-9']+)*|[^\sa-z0-9]")


def tokenize(line):
    """Split a normalised line into tokens.

    Times such as 07:40 stay one token. Words keep inner hyphens and
    apostrophes (two-wheelers, adult's). Every other symbol (. , ! ? &) is
    its own token. Use TOKEN_RE.
    """
    return TOKEN_RE.findall(line)


def detokenize(tokens):
    """Join tokens back into a readable line."""
    text = " ".join(tokens)
    return re.sub(r" ([.,!?])", r"\1", text)


# --------------------------------------------------------------- model
class NGramModel:
    """An n-gram language model with add-k smoothing.

    P(word | context) = (count(context, word) + k) / (count(context) + k * V)
    where V is the vocabulary size (all training tokens plus EOS and UNK).
    """

    def __init__(self, n=3, k=1.0):
        if n < 1:
            raise ValueError("n must be 1 or more")
        self.n = n
        self.k = k

    def fit(self, lines):
        self.vocab = sorted({t for line in lines for t in tokenize(line)} | {EOS, UNK})
        self.vocab_set = set(self.vocab)
        self.counts = defaultdict(Counter)
        self.context_totals = Counter()
        for line in lines:
            toks = [BOS] * (self.n - 1) + tokenize(line) + [EOS]
            for i in range(self.n - 1, len(toks)):
                ctx = tuple(toks[i - self.n + 1:i])
                self.counts[ctx][toks[i]] += 1
                self.context_totals[ctx] += 1
        return self

    def _context(self, history):
        """The last (n - 1) tokens of history, padded with BOS, unknown words as UNK."""
        if self.n == 1:
            return ()
        hist = [w if w in self.vocab_set else UNK for w in history][-(self.n - 1):]
        return tuple([BOS] * (self.n - 1 - len(hist)) + hist)

    def prob(self, history, word):
        ctx = self._context(history)
        w = word if word in self.vocab_set else UNK
        return (self.counts[ctx][w] + self.k) / (self.context_totals[ctx] + self.k * len(self.vocab))

    def next_distribution(self, history):
        """Probability of every vocabulary token as the next token."""
        return {w: self.prob(history, w) for w in self.vocab}

    def perplexity(self, lines):
        """exp(- average natural-log probability per token), counting EOS as a token."""
        total, n_tokens = 0.0, 0
        for line in lines:
            history = []
            for w in tokenize(line) + [EOS]:
                total += math.log(self.prob(history, w))
                history.append(w)
                n_tokens += 1
        return math.exp(-total / n_tokens)


# ------------------------------------------------------------ decoding
def _renormalise(dist):
    total = sum(dist.values())
    return {w: p / total for w, p in dist.items()}


def apply_temperature(dist, temperature):
    """Sharpen (temperature < 1) or flatten (temperature > 1) a distribution.

    New weight of each token = p ** (1 / temperature), then renormalise.
    """
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0; use greedy decoding for 0")
    return _renormalise({w: p ** (1.0 / temperature) for w, p in dist.items()})


def top_k_filter(dist, k):
    """Keep only the k most likely tokens (ties: alphabetical order), renormalised."""
    top = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return _renormalise(dict(top))


def top_p_filter(dist, p):
    """Keep the smallest set of most likely tokens whose total probability is at least p.

    Sort by probability (high to low, ties alphabetical), keep adding tokens
    until the running total reaches p (the token that reaches p is kept), then
    renormalise.
    """
    kept, cum = {}, 0.0
    for w, prob in sorted(dist.items(), key=lambda kv: (-kv[1], kv[0])):
        kept[w] = prob
        cum += prob
        if cum >= p:
            break
    return _renormalise(kept)


def generate(model, rng, strategy="sample", temperature=1.0, top_k=None, top_p=None, max_len=40):
    """Generate one announcement.

    strategy "greedy": always take the most likely next token (ties alphabetical).
    strategy "sample": draw the next token at random after applying temperature,
    then top_k, then top_p (each only if set). rng is a random.Random object, so
    the same seed always gives the same text. UNK is never generated.
    """
    history = []
    for _ in range(max_len):
        dist = model.next_distribution(history)
        dist.pop(UNK, None)
        dist = _renormalise(dist)
        if strategy == "greedy":
            word = min(dist, key=lambda w: (-dist[w], w))
        elif strategy == "sample":
            if temperature != 1.0:
                dist = apply_temperature(dist, temperature)
            if top_k:
                dist = top_k_filter(dist, top_k)
            if top_p:
                dist = top_p_filter(dist, top_p)
            words = sorted(dist)
            word = rng.choices(words, weights=[dist[w] for w in words])[0]
        else:
            raise ValueError(f"unknown strategy {strategy}")
        if word == EOS:
            break
        history.append(word)
    return detokenize(history)
