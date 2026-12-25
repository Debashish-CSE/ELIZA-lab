"""Core engine: registries (preprocess / features / models), dataset loading, pipeline execution."""
import hashlib, cloudpickle, os, io, json, re, zipfile, pickle, time, uuid, threading, traceback
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, AdaBoostClassifier, BaggingClassifier, VotingClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from PIL import Image, ImageOps

def _home(): return Path(os.environ.get("AIRS_DATA", Path(__file__).resolve().parent.parent))
def _data_root():
    try:
        d = Path(json.loads((_home() / "storage.json").read_text(encoding="utf-8"))["dir"]); d.mkdir(parents=True, exist_ok=True)
        os.environ.update(HF_HOME=str(d / "hf"), TORCH_HOME=str(d / "torch"), STANZA_RESOURCES_DIR=str(d / "stanza"))   # downloads follow the chosen folder
        return d / "workspace"
    except Exception: return _home() / "workspace"     # not set, or drive unplugged
ROOT = _data_root()
DS_DIR, RUN_DIR = ROOT / "datasets", ROOT / "runs"
DS_DIR.mkdir(parents=True, exist_ok=True); RUN_DIR.mkdir(parents=True, exist_ok=True)

def P(t, d, h, choices=None):
    return {"type": t, "default": d, "help": h, **({"choices": choices} if choices else {})}

# ---- NLP preprocessing (stateless, per document) ----
def p_lower(x): return x.lower()
def p_urls(x): return re.sub(r"(https?://|www\.)\S+", " url ", x)
def p_users(x): return re.sub(r"@\w+|/u/\w+", " user ", x)
def p_hashtags(x):
    extra = [" ".join(re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", h[1:])) for h in re.findall(r"#\w+", x)]
    return x + " " + " ".join(extra)
def p_elong(x): return re.sub(r"(.)\1{2,}", r"\1\1", x)
def p_special(x): return re.sub(r"[^a-zA-Z0-9# ]", " ", x)
def p_stop(x): return " ".join(w for w in x.split() if w.lower() not in ENGLISH_STOP_WORDS and len(w) > 1)
def p_stem(x):
    from nltk.stem import PorterStemmer
    s = PorterStemmer(); return " ".join(s.stem(w) for w in x.split())
def p_ws(x): return re.sub(r"\s+", " ", x).strip()

# ---- CV preprocessing (per image) ----
def c_resize(a, size=32): return np.asarray(Image.fromarray(a).resize((int(size), int(size))))
def c_gray(a): return a if a.ndim == 2 else np.asarray(Image.fromarray(a).convert("L"))
def c_equalize(a): return np.asarray(ImageOps.equalize(Image.fromarray(a)))
def c_blur(a, radius=1.0):
    from PIL import ImageFilter
    return np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(radius)))
def a_flip(a): return [a[:, ::-1].copy()]
def a_rotate(a, degrees=10): return [np.asarray(Image.fromarray(a).rotate(d)) for d in (degrees, -degrees)]

NLP_PRE = {
 "lowercase": ("Lowercase", "Lowercases text so 'Vaccine' and 'vaccine' match.", p_lower, {}),
 "normalize_urls": ("Normalize URLs", "Replaces links with the token 'url'.", p_urls, {}),
 "normalize_users": ("Normalize @users", "Replaces @mentions and /u/names with 'user'.", p_users, {}),
 "segment_hashtags": ("Segment hashtags", "Appends the words inside #CamelCaseHashtags. Run BEFORE lowercase / special-char removal.", p_hashtags, {}),
 "collapse_elongated": ("Collapse elongated words", "'sooooo' -> 'soo'.", p_elong, {}),
 "remove_special": ("Remove special characters", "Keeps letters, digits and #.", p_special, {}),
 "remove_stopwords": ("Remove stopwords", "Drops very common words (the, and, of...).", p_stop, {}),
 "stem": ("Porter stemming", "Reduces words to stems (running -> run).", p_stem, {}),
 "squeeze_spaces": ("Squeeze whitespace", "Collapses repeated spaces.", p_ws, {}),
}
CV_PRE = {
 "resize": ("Resize", "Resizes every image to size x size pixels.", c_resize, {"size": P("int", 32, "Target side length in pixels.")}),
 "grayscale": ("Grayscale", "Converts to one channel.", c_gray, {}),
 "equalize": ("Histogram equalization", "Boosts contrast.", c_equalize, {}),
 "blur": ("Gaussian blur", "Smooths noise.", c_blur, {"radius": P("float", 1.0, "Blur radius.")}),
}
AUGS = {
 "aug_flip": ("Augment: horizontal flip", "Adds a mirrored copy of each TRAIN image (test is untouched).", a_flip, {}),
 "aug_rotate": ("Augment: rotate", "Adds two rotated copies of each TRAIN image.", a_rotate, {"degrees": P("int", 10, "Rotation angle.")}),
}

# ---- Feature extractors: fit / transform / names ----
class Stateless:
    def __init__(s, f, names, scale=False): s.f, s._n, s.sc = f, names, StandardScaler() if scale else None
    def fit(s, X, y=None):
        if s.sc: s.sc.fit(np.array([s.f(x) for x in X], float))
        return s
    def transform(s, X):
        M = np.array([s.f(x) for x in X], float)
        return s.sc.transform(M) if s.sc else M
    def names(s): return s._n
class Sk:
    def __init__(s, est, pref): s.e, s.pref = est, pref
    def fit(s, X, y=None): s.e.fit(X); return s
    def transform(s, X): return s.e.transform(X)
    def names(s):
        try: return [f"{s.pref}:{n}" for n in s.e.get_feature_names_out()]
        except Exception: return []
class Tab:
    def __init__(s, est, pref): s.e, s.pref = est, pref
    def fit(s, X, y=None): s.e.fit(np.asarray(X, float)); return s
    def transform(s, X): return s.e.transform(np.asarray(X, float))
    def names(s): return []

HAND = ["n_words", "avg_word_len", "n_question", "n_exclaim", "n_upper_words", "n_hashtags", "n_digits", "type_token_ratio"]
def hand(x):
    w = x.split(); n = max(len(w), 1)
    return [len(w), sum(map(len, w)) / n, x.count("?"), x.count("!"), sum(t.isupper() for t in w), x.count("#"), sum(c.isdigit() for c in x), len(set(t.lower() for t in w)) / n]
def ngr(v): a = [int(i) for i in str(v).split(",")]; return (a[0], a[-1])
def f_tfidf(ngram="1,2", max_features=50000, min_df=1): return Sk(TfidfVectorizer(ngram_range=ngr(ngram), max_features=int(max_features), min_df=int(min_df)), "tfidf")
def f_count(ngram="1,1", max_features=50000): return Sk(CountVectorizer(ngram_range=ngr(ngram), max_features=int(max_features)), "bow")
def f_char(ngram="2,4", max_features=50000): return Sk(TfidfVectorizer(analyzer="char_wb", ngram_range=ngr(ngram), max_features=int(max_features)), "char")
def f_hand(): return Stateless(hand, HAND, scale=True)
def f_pix(size=16):
    def f(a): return np.asarray(Image.fromarray(a).convert("L").resize((int(size), int(size)))).ravel() / 255.0
    return Stateless(f, [f"px{i}" for i in range(int(size) ** 2)])
def f_hog(orientations=9, ppc=8):
    from skimage.feature import hog
    def f(a): return hog(np.asarray(Image.fromarray(a).convert("L")), orientations=int(orientations), pixels_per_cell=(int(ppc),) * 2, cells_per_block=(1, 1))
    return Stateless(f, [])
def f_hist(bins=8):
    def f(a):
        a = a if a.ndim == 3 else np.stack([a] * 3, -1)
        return np.concatenate([np.histogram(a[..., c], bins=int(bins), range=(0, 255))[0] / a[..., c].size for c in range(3)])
    return Stateless(f, [f"{c}{i}" for c in "RGB" for i in range(int(bins))])
def f_pca(n_components=10): return Tab(PCA(n_components=int(n_components)), "pca")

class StanzaPOS:
    """Universal POS tag proportions/counts from Stanza (downloads the English model on first use)."""
    TAGS = ["NOUN", "PROPN", "VERB", "AUX", "ADJ", "ADV", "PRON", "DET", "ADP", "CCONJ", "SCONJ", "NUM", "PUNCT", "INTJ", "PART", "SYM", "X"]
    def __init__(s, use_gpu=True, normalize=True): s.gpu, s.norm, s.nlp = bool(use_gpu), bool(normalize), None
    def __getstate__(s): d = dict(s.__dict__); d["nlp"] = None; return d
    def fit(s, X, y=None): return s
    def names(s): return [f"pos_{t}" for t in s.TAGS]
    def transform(s, X):
        import stanza, torch
        if s.nlp is None:
            s.nlp = stanza.Pipeline("en", processors="tokenize,pos", use_gpu=bool(s.gpu and torch.cuda.is_available()), tokenize_no_ssplit=True, verbose=False)
        idx = {t: i for i, t in enumerate(s.TAGS)}; out = []
        for i in range(0, len(X), 64):
            docs = [stanza.Document([], text=t if str(t).strip() else ".") for t in X[i:i + 64]]
            for d in s.nlp(docs):
                c = np.zeros(len(idx))
                for sent in d.sentences:
                    for w in sent.words:
                        if w.upos in idx: c[idx[w.upos]] += 1
                out.append(c / max(c.sum(), 1) if s.norm else c)
        return np.array(out)

def f_vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    a = SentimentIntensityAnalyzer()
    def f(x): r = a.polarity_scores(x); return [r["neg"], r["neu"], r["pos"], r["compound"]]
    return Stateless(f, ["vader_neg", "vader_neu", "vader_pos", "vader_compound"])
def f_afinn():
    from afinn import Afinn
    a = Afinn()
    def f(x):
        w = x.split(); sc = [a.score(t) for t in w]; tot = float(sum(sc))
        return [tot, tot / max(len(w), 1), sum(v > 0 for v in sc), sum(v < 0 for v in sc)]
    return Stateless(f, ["afinn_total", "afinn_mean", "afinn_n_pos", "afinn_n_neg"], scale=True)
def f_read():
    def f(x):
        w = x.split(); n = max(len(w), 1); sents = max(len(re.findall(r"[.!?]+", x)), 1)
        return [4.71 * (sum(map(len, w)) / n) + 0.5 * (n / sents) - 21.43, n / sents, len(set(t.lower() for t in w)) / n]
    return Stateless(f, ["ari", "avg_sentence_len", "type_token_ratio"], scale=True)

class HFEmb:
    """Frozen Hugging Face encoder, mean-pooled embeddings (GPU if available)."""
    def __init__(s, model_id, max_length=128, image=False): s.mid, s.ml, s.img, s.m, s.p = model_id, int(max_length), image, None, None
    def __getstate__(s): d = dict(s.__dict__); d["m"] = d["p"] = None; return d
    def fit(s, X, y=None): return s
    def names(s): return []
    def transform(s, X):
        import torch
        from transformers import AutoModel, AutoTokenizer, AutoImageProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if s.m is None:
            s.m = AutoModel.from_pretrained(s.mid).to(dev).eval(); s.p = (AutoImageProcessor if s.img else AutoTokenizer).from_pretrained(s.mid)
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 32):
                b = X[i:i + 32]
                if s.img: enc = s.p([Image.fromarray(np.stack([a] * 3, -1) if a.ndim == 2 else a) for a in b], return_tensors="pt")
                else: enc = s.p(list(b), truncation=True, max_length=s.ml, padding=True, return_tensors="pt")
                h = s.m(**{k: v.to(dev) for k, v in enc.items()}).last_hidden_state
                if s.img: out.append(h.mean(1).cpu().numpy())
                else: m = enc["attention_mask"].to(dev).unsqueeze(-1); out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        return np.vstack(out)
NLP_EMB = ["distilbert-base-uncased", "bert-base-uncased", "roberta-base", "sentence-transformers/all-MiniLM-L6-v2", "microsoft/deberta-v3-base"]
CV_EMB = ["google/vit-base-patch16-224", "facebook/dino-vits16", "microsoft/resnet-50"]
NLP_FEAT = {
 "tfidf": ("TF-IDF word n-grams", "Weights words by how distinctive they are. Strong baseline for text.", f_tfidf, {"ngram": P("str", "1,2", "n-gram range, e.g. '1,2'."), "max_features": P("int", 50000, "Vocabulary cap."), "min_df": P("int", 1, "Ignore terms in fewer documents.")}),
 "bow": ("Bag of words (counts)", "Raw word counts (needed by some models).", f_count, {"ngram": P("str", "1,1", "n-gram range."), "max_features": P("int", 50000, "Vocabulary cap.")}),
 "char_tfidf": ("TF-IDF char n-grams", "Character n-grams: robust to typos and slang.", f_char, {"ngram": P("str", "2,4", "char n-gram range."), "max_features": P("int", 50000, "Cap.")}),
 "hf_embed": ("Transformer embeddings (frozen)", "Mean-pooled hidden states of a pretrained model, computed on your GPU. Combine with a classic classifier.", lambda model_id="distilbert-base-uncased", max_length=128: HFEmb(model_id, max_length), {"model_id": P("combo", NLP_EMB[0], "Hugging Face model id.", NLP_EMB), "max_length": P("int", 128, "Max tokens.")}),
 "pos_stanza": ("POS tags (Stanza)", "Share of nouns, verbs, adjectives... per text via Stanza. Use on raw-ish text (skip lowercasing/stopword removal). Downloads the English model on first use.", lambda use_gpu=True, normalize=True: StanzaPOS(use_gpu, normalize), {"use_gpu": P("bool", True, "Use the GPU if available."), "normalize": P("bool", True, "Proportions instead of raw counts.")}),
 "vader": ("Sentiment: VADER", "Negative/neutral/positive/compound scores. Works best on raw text (keeps punctuation, caps, emoticons).", f_vader, {}),
 "afinn": ("Sentiment: AFINN", "Word-valence lexicon: total, mean, positive and negative word counts.", f_afinn, {}),
 "readability": ("Readability / diversity", "Automated Readability Index, sentence length, type-token ratio.", f_read, {}),
 "handcrafted": ("Handcrafted stylometric", "Length, punctuation, uppercase, hashtags, lexical diversity. Exported as a feature map.", f_hand, {}),
}
CV_FEAT = {
 "hf_embed": ("Vision embeddings (frozen)", "Pooled features of a pretrained vision model, computed on your GPU.", lambda model_id="google/vit-base-patch16-224": HFEmb(model_id, 0, True), {"model_id": P("combo", CV_EMB[0], "Hugging Face model id.", CV_EMB)}),
 "pixels": ("Raw pixels", "Downscaled grayscale pixels as a vector.", f_pix, {"size": P("int", 16, "Side length.")}),
 "hog": ("HOG", "Histogram of Oriented Gradients: edge/shape descriptor.", f_hog, {"orientations": P("int", 9, "Orientation bins."), "ppc": P("int", 8, "Pixels per cell.")}),
 "color_hist": ("Colour histogram", "Per-channel intensity histogram.", f_hist, {"bins": P("int", 8, "Bins per channel.")}),
}
TAB_FEAT = {
 "standard": ("Standard scaler", "Zero mean, unit variance.", lambda: Tab(StandardScaler(), "std"), {}),
 "minmax": ("Min-max scaler", "Scales each column to [0,1].", lambda: Tab(MinMaxScaler(), "mm"), {}),
 "pca": ("PCA", "Projects to fewer components.", f_pca, {"n_components": P("int", 10, "Components.")}),
}

class ApiEmbed:
    """Embeddings from an OpenAI-compatible API: no model download. Endpoint and key come from Assistant settings. Texts leave this computer."""
    def __init__(s, model): s.model = model
    def fit(s, X, y=None): return s
    def names(s): return []
    def transform(s, X):
        import urllib.request
        from . import assistant as A
        c = A.get_cfg(); out = []
        for i in range(0, len(X), 64):
            q = urllib.request.Request(c["base_url"].rstrip("/") + "/embeddings", json.dumps({"model": s.model, "input": [t or " " for t in X[i:i + 64]]}).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + c["api_key"]})
            with urllib.request.urlopen(q, timeout=120) as r: out += [d["embedding"] for d in json.load(r)["data"]]
        return np.array(out)
NLP_FEAT["api_embed"] = ("API embeddings (no download)", "Uses the endpoint and key saved in Settings > Assistant. Sends your texts to that provider.", lambda model="text-embedding-3-small": ApiEmbed(model), {"model": P("str", "text-embedding-3-small", "Embedding model offered by your provider.")})

class TokenIds:
    """Text -> fixed-length word ids, vocabulary fitted on the training split only."""
    def __init__(s, max_length=128, vocab=20000): s.ml, s.vs = int(max_length), int(vocab)
    def fit(s, X, y=None):
        from collections import Counter
        s.v = {w: i + 2 for i, (w, _) in enumerate(Counter(w for t in X for w in t.split()).most_common(s.vs))}; return s
    def transform(s, X):
        M = np.zeros((len(X), s.ml), np.int64)
        for i, t in enumerate(X):
            ids = [s.v.get(w, 1) for w in t.split()][:s.ml]; M[i, :len(ids)] = ids
        return M
    def names(s): return []
NLP_FEAT["token_ids"] = ("Word sequences (for LSTM)", "Required by the LSTM, BiLSTM and CNN-BiLSTM models. Use it alone.", lambda max_length=128, vocab=20000: TokenIds(max_length, vocab), {"max_length": P("int", 128, "Words kept per text."), "vocab": P("int", 20000, "Vocabulary size.")})

_CK = threading.local()      # set by the runner: where this run keeps its checkpoints
def _ckpt_path():
    d = getattr(_CK, "dir", None)
    if d is None: return None
    _CK.n = getattr(_CK, "n", 0) + 1; return Path(d) / f"fit{_CK.n}.pt"
def _ckpt_save(p, state):
    import torch
    p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(".tmp"); torch.save(state, t); os.replace(t, p)

class SeqNet(ClassifierMixin, BaseEstimator):
    def __init__(self, arch="bilstm", embed=128, hidden=128, epochs=8, batch_size=32, lr=1e-3, dropout=0.3, random_state=0):
        self.arch, self.embed, self.hidden, self.epochs, self.batch_size, self.lr, self.dropout, self.random_state = arch, embed, hidden, epochs, batch_size, lr, dropout, random_state
    def fit(s, X, y):
        import torch; from torch import nn
        torch.manual_seed(s.random_state); X = np.asarray(X, np.int64); s.classes_, yi = np.unique(y, return_inverse=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
        cnn, bi = s.arch == "cnn_bilstm", s.arch != "lstm"
        class Net(nn.Module):
            def __init__(m):
                super().__init__(); m.e = nn.Embedding(int(X.max()) + 2, s.embed, padding_idx=0)
                m.c = nn.Conv1d(s.embed, s.embed, 3, padding=1) if cnn else None
                m.r = nn.LSTM(s.embed, s.hidden, batch_first=True, bidirectional=bi); m.d = nn.Dropout(s.dropout); m.o = nn.Linear(s.hidden * (2 if bi else 1), len(s.classes_))
            def forward(m, x):
                h = m.e(x.clamp(max=m.e.num_embeddings - 1))
                if m.c is not None: h = torch.relu(m.c(h.transpose(1, 2))).transpose(1, 2)
                return m.o(m.d(m.r(h)[0].masked_fill((x == 0).unsqueeze(-1), -1e4).amax(1)))
        s.net_ = Net().to(dev); opt = torch.optim.Adam(s.net_.parameters(), lr=s.lr); T, Y = torch.tensor(X), torch.tensor(yi)
        ck = _ckpt_path(); sig = hashlib.sha1(json.dumps([s.arch, s.embed, s.hidden, s.epochs, s.batch_size, s.lr, s.dropout, s.random_state, len(X), int(X.sum()) % 10 ** 9]).encode()).hexdigest(); start = 0
        if ck and ck.exists():
            try:
                st = torch.load(ck, map_location="cpu", weights_only=True)          # tensors and plain values only: a checkpoint cannot run code
                if st["sig"] == sig: s.net_.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); torch.set_rng_state(st["rng"]); start = st["epoch"]
            except Exception: start = 0
        for ep in range(start, s.epochs):
            for b in torch.randperm(len(T)).split(s.batch_size):
                opt.zero_grad(); nn.functional.cross_entropy(s.net_(T[b].to(dev)), Y[b].to(dev)).backward(); opt.step()
            if ck: _ckpt_save(ck, {"sig": sig, "epoch": ep + 1, "net": {k: v.cpu() for k, v in s.net_.state_dict().items()}, "opt": opt.state_dict(), "rng": torch.get_rng_state()})
            s._after_epoch(ep)
        s.net_.cpu().eval(); return s
    def _after_epoch(s, ep): pass
    def predict_proba(s, X):
        import torch
        with torch.no_grad(): return np.concatenate([torch.softmax(s.net_(b), 1).numpy() for b in torch.tensor(np.asarray(X, np.int64)).split(256)])
    def predict(s, X): return s.classes_[s.predict_proba(X).argmax(1)]

def _bases(sparse=False, nonneg=False):
    """Base learners chosen from the data: sparse text-like features get fast linear / naive Bayes models (forests are slow and weak there)."""
    if sparse:
        from sklearn.calibration import CalibratedClassifierCV; from sklearn.naive_bayes import MultinomialNB; from sklearn.svm import LinearSVC
        return [("lr", LogisticRegression(max_iter=2000)), *([("nb", MultinomialNB())] if nonneg else []), ("svm", CalibratedClassifierCV(LinearSVC(), cv=3))]
    return [("lr", LogisticRegression(max_iter=2000)), ("rf", RandomForestClassifier(100, random_state=0, n_jobs=-1)), ("et", ExtraTreesClassifier(100, random_state=0, n_jobs=-1))]
def _pick(X):
    import scipy.sparse as _sp
    return _bases(_sp.issparse(X), bool(X.min() >= 0))
class AutoVoting(VotingClassifier):
    def fit(self, X, y, **kw): self.estimators = _pick(X); return super().fit(X, y, **kw)
class AutoStacking(StackingClassifier):
    def fit(self, X, y, **kw): self.estimators = _pick(X); return super().fit(X, y, **kw)
class Blend(ClassifierMixin, BaseEstimator):
    """Base models fit on one part of the training data, a logistic meta-model on their probabilities for the held-out part."""
    def __init__(self, holdout=0.2, random_state=0): self.holdout, self.random_state = holdout, random_state
    def fit(s, X, y):
        a, b, c, d = train_test_split(X, y, test_size=s.holdout, stratify=y, random_state=s.random_state)
        s.m_ = [m.fit(a, c) for _, m in _pick(a)]; s.meta_ = LogisticRegression(max_iter=2000).fit(s._z(b), d); s.classes_ = s.meta_.classes_; return s
    def _z(s, X): return np.hstack([m.predict_proba(X) for m in s.m_])
    def predict_proba(s, X): return s.meta_.predict_proba(s._z(X))
    def predict(s, X): return s.meta_.predict(s._z(X))

# ---- Models ----
def mk(cls, fix=None, conv=None):
    def b(**p):
        p = dict(p)
        for k, f in (conv or {}).items():
            if k in p: p[k] = f(p[k])
        return cls(**{**(fix or {}), **p})
    return b
MODELS = {
 "linear_svc": ("Linear SVM", "Fast, strong for sparse text features.", mk(LinearSVC, {"max_iter": 5000}), {"C": P("float", 1.0, "Regularization (higher = fit harder).")}, {"C": [0.1, 1, 10]}),
 "logreg": ("Logistic regression", "Linear probabilistic classifier.", mk(LogisticRegression, {"max_iter": 2000}), {"C": P("float", 1.0, "Inverse regularization.")}, {"C": [0.1, 1, 10]}),
 "mnb": ("Multinomial Naive Bayes", "Needs non-negative features (use TF-IDF/BoW, not handcrafted).", mk(MultinomialNB), {"alpha": P("float", 1.0, "Smoothing.")}, {"alpha": [0.1, 0.5, 1.0]}),
 "sgd": ("SGD classifier", "Linear model trained by stochastic gradient descent.", mk(SGDClassifier, {"random_state": 0}), {"alpha": P("float", 1e-4, "Regularization.")}, {"alpha": [1e-5, 1e-4, 1e-3]}),
 "rf": ("Random forest", "Ensemble of trees; good on dense features.", mk(RandomForestClassifier, {"random_state": 0, "n_jobs": -1}, {"max_depth": lambda v: None if int(v) == 0 else int(v)}), {"n_estimators": P("int", 200, "Trees."), "max_depth": P("int", 0, "0 = unlimited.")}, {"n_estimators": [100, 300], "max_depth": [0, 10, 30]}),
 "svc": ("SVM (kernel)", "Non-linear SVM.", mk(SVC), {"C": P("float", 1.0, "Regularization."), "kernel": P("choice", "rbf", "Kernel.", ["rbf", "linear", "poly"])}, {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"]}),
 "knn": ("k-Nearest neighbours", "Votes among closest samples.", mk(KNeighborsClassifier), {"n_neighbors": P("int", 5, "k.")}, {"n_neighbors": [3, 5, 9]}),
 "gb": ("Gradient boosting", "Sequential boosted trees.", mk(GradientBoostingClassifier, {"random_state": 0}), {"n_estimators": P("int", 100, "Stages."), "learning_rate": P("float", 0.1, "Shrinkage.")}, {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1, 0.3]}),
 "mlp": ("MLP neural net", "Small feed-forward network.", mk(MLPClassifier, {"random_state": 0}, {"hidden_layer_sizes": lambda v: tuple(int(i) for i in str(v).split(","))}), {"hidden_layer_sizes": P("str", "100", "Comma list of layer sizes."), "max_iter": P("int", 300, "Epochs.")}, {"alpha": [1e-4, 1e-3]}),
}
NLP_TF = ["distilbert-base-uncased", "bert-base-uncased", "roberta-base", "microsoft/deberta-v3-base", "xlm-roberta-base", "albert-base-v2", "google/electra-base-discriminator", "vinai/bertweet-base", "csebuetnlp/banglabert", "sagorsarker/bangla-bert-base"]
CV_TF = ["google/vit-base-patch16-224", "facebook/deit-base-patch16-224", "microsoft/resnet-50", "facebook/convnext-tiny-224", "microsoft/swin-tiny-patch4-window7-224"]
def tfp(pre, text):
    d = {"model_id": P("combo", pre[0], "Any Hugging Face model id (presets listed).", pre), "epochs": P("int", 3, "Passes over the training data."), "batch_size": P("int", 16, "Lower it if the GPU runs out of memory."),
         "lr": P("float", 2e-5, "Learning rate (1e-5..5e-5 is typical)."), "weight_decay": P("float", 0.01, "AdamW weight decay."), "warmup_ratio": P("float", 0.1, "Fraction of steps used for LR warm-up."),
         "grad_accum": P("int", 1, "Gradient accumulation: effective batch = batch_size x this."), "class_weights": P("bool", False, "Weight the loss by inverse class frequency."),
         "label_smoothing": P("float", 0.0, "0.0-0.1; softens hard labels."), "fp16": P("bool", True, "Mixed precision on NVIDIA GPUs (auto-disabled for DeBERTa when unstable)."),
         "patience": P("int", 2, "Early stopping: epochs without validation macro-F1 gain."), }
    if text: d["max_length"] = P("int", 128, "Max tokens per text.")
    return d
TF_NAMES = ("tf_nlp", "tf_cv")
def _bag(base="tree", n_estimators=50, max_samples=0.8):
    return BaggingClassifier({"tree": DecisionTreeClassifier(), "logreg": LogisticRegression(max_iter=2000), "knn": KNeighborsClassifier()}[base], n_estimators=int(n_estimators), max_samples=float(max_samples), n_jobs=-1, random_state=0)
_N = lambda d: {"n_estimators": P("int", d, "Number of base learners.")}
ENSEMBLES = {
 "bagging": ("Ensemble: bagging", "Many copies of one learner on bootstrap samples.", _bag, {"base": P("choice", "tree", "Base learner.", ["tree", "logreg", "knn"]), **_N(50), "max_samples": P("float", 0.8, "Share of data per learner.")}, {"n_estimators": [25, 50]}),
 "adaboost": ("Ensemble: AdaBoost", "Boosting that re-weights mistakes.", mk(AdaBoostClassifier, {"random_state": 0}), {**_N(100), "learning_rate": P("float", 0.5, "Shrinkage.")}, {"n_estimators": [50, 200]}),
 "extra_trees": ("Ensemble: extra trees", "Randomised forest.", mk(ExtraTreesClassifier, {"random_state": 0, "n_jobs": -1}), _N(300), {"n_estimators": [100, 300]}),
 "voting": ("Ensemble: soft voting", "Averages several base models; chosen from the data (fast linear models for text, forests for dense data).", lambda: AutoVoting([("lr", LogisticRegression())], voting="soft"), {}, {}),
 "stacking": ("Ensemble: stacking", "Meta-model learns from cross-validated base predictions.", lambda cv=5: AutoStacking([("lr", LogisticRegression())], LogisticRegression(max_iter=2000), cv=int(cv)), {"cv": P("int", 5, "Inner folds.")}, {}),
 "blending": ("Ensemble: blending", "Meta-model learns from a held-out slice.", mk(Blend), {"holdout": P("float", 0.2, "Share held out for the meta-model.")}, {}),
}
MODELS.update(ENSEMBLES)
for _a, _l in (("lstm", "LSTM"), ("bilstm", "BiLSTM"), ("cnn_bilstm", "CNN-BiLSTM")):
    MODELS[_a] = (_l + " (PyTorch)", "Sequence model. Add the 'Word sequences' feature step.", mk(SeqNet, {"arch": _a}), {"embed": P("int", 128, "Embedding size."), "hidden": P("int", 128, "LSTM units."), "epochs": P("int", 8, "Passes over data."), "batch_size": P("int", 32, "Batch size."), "lr": P("float", 1e-3, "Learning rate."), "dropout": P("float", 0.3, "Dropout.")}, {"lr": [1e-3, 3e-3]})
MODELS["tf_nlp"] = ("Transformer fine-tuning (NLP)", "Fine-tunes a Hugging Face model on your GPU (CPU fallback). Feature steps are not needed.", None, tfp(NLP_TF, True), {"lr": [2e-5, 5e-5], "batch_size": [16, 32]})
MODELS["tf_cv"] = ("Vision transformer / CNN fine-tuning", "Fine-tunes a Hugging Face image model on your GPU (CPU fallback).", None, tfp(CV_TF, False), {"lr": [2e-5, 5e-5], "batch_size": [16, 32]})
DOMAIN_MODELS = {"nlp": ["tf_nlp", "linear_svc", "logreg", "mnb", "sgd", "rf", "mlp"], "cv": ["tf_cv", "logreg", "svc", "rf", "knn", "gb", "mlp", "linear_svc"], "tabular": ["logreg", "svc", "rf", "knn", "gb", "mlp", "linear_svc"]}
for _d, _m in DOMAIN_MODELS.items(): _m.extend(list(ENSEMBLES) + (["lstm", "bilstm", "cnn_bilstm"] if _d == "nlp" else []))
DOMAINS = {"nlp": ("Natural Language Processing", NLP_PRE, {}, NLP_FEAT), "cv": ("Computer Vision", CV_PRE, AUGS, CV_FEAT), "tabular": ("Tabular / general ML", {}, {}, TAB_FEAT)}

def catalog():
    strip = lambda d: {k: {"label": v[0], "help": v[1], "params": v[3]} for k, v in d.items()}
    out = {}
    for d, (lab, pre, aug, feat) in DOMAINS.items():
        out[d] = {"label": lab, "preprocess": {**strip(pre), **strip(aug)}, "features": strip(feat),
                  "models": {m: {"label": MODELS[m][0], "help": MODELS[m][1], "params": MODELS[m][3], "grid": MODELS[m][4], "kind": "transformer" if m in TF_NAMES else "classic"} for m in DOMAIN_MODELS[d]}}
    return out

# ---- Datasets ----
def guess(cols, cands, default): return next((c for c in cands if c in cols), default)
def read_table(name, raw):
    n = name.lower()
    if n.endswith(".jsonl"): return pd.read_json(io.BytesIO(raw), lines=True)
    if n.endswith(".json"): return pd.read_json(io.BytesIO(raw))
    if n.endswith((".tsv", ".txt")): return pd.read_csv(io.BytesIO(raw), sep="\t")
    return pd.read_csv(io.BytesIO(raw))




# ---- Execution ----
def cast(t, v):
    if t == "bool": return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
    return {"int": int, "float": float}.get(t, str)(v)
def fill(step, reg):
    given = step.get("params", {}) or {}
    return {k: cast(d["type"], given.get(k, d["default"])) for k, d in reg[3].items() if given.get(k, d["default"]) not in ("", None)}  # noqa

def save_model(rid, spec, kind, payload, classes, result, extra=None):
    d = ROOT / "models" / rid; d.mkdir(parents=True, exist_ok=True)
    if payload is not None: blob = cloudpickle.dumps(payload); (d / "model.pkl").write_bytes(blob)
    meta = {"sha256": hashlib.sha256(blob).hexdigest() if payload is not None else None, "id": rid, "kind": kind, "domain": spec["domain"], "name": spec["model"]["name"], "spec": spec, "classes": classes, "f1": result["f1"], "created": time.time(), **(extra or {})}
    (d / "meta.json").write_text(json.dumps(meta, default=str))

def list_models():
    out = []
    for p in sorted((ROOT / "models").glob("*/meta.json")) if (ROOT / "models").exists() else []:
        m = json.loads(p.read_text()); out.append({k: m[k] for k in ("id", "kind", "domain", "name", "classes", "f1", "created")})
    return out

def apply_pre(spec, X):
    pre = DOMAINS[spec["domain"]][1]
    for s in spec.get("preprocess", []):
        if s["name"] in pre: f = pre[s["name"]][2]; kw = fill(s, pre[s["name"]]); X = [f(x, **kw) for x in X]
    return X

def predict_items(mid, X):
    """Apply a saved model (full pipeline) to new data. X: list of str / images / feature rows."""
    meta = json.loads((ROOT / "models" / mid / "meta.json").read_text())
    X = apply_pre(meta["spec"], X)
    if meta["kind"] == "transformer":
        from .transformers_ml import predict_transformer
        labels, conf = predict_transformer(ROOT / "models" / mid, meta["domain"], X, meta["classes"], int(meta.get("params", {}).get("max_length", 128)))
        return [{"label": l, "confidence": round(float(c), 4)} for l, c in zip(labels, conf)]
    raw = (ROOT / "models" / mid / "model.pkl").read_bytes()
    if meta.get("sha256") and hashlib.sha256(raw).hexdigest() != meta["sha256"]: raise ValueError("This model file changed after it was saved, so it was not loaded.")
    obj = cloudpickle.loads(raw)
    parts = [t.transform(X) for t in obj["features"]]
    F = sparse.hstack(parts).tocsr() if any(sparse.issparse(p) for p in parts) else np.hstack(parts)
    est = obj["est"]; pred = est.predict(F); conf = [None] * len(pred)
    if hasattr(est, "predict_proba"): conf = est.predict_proba(F).max(1)
    elif hasattr(est, "decision_function"):
        d = np.asarray(est.decision_function(F)); d = d if d.ndim > 1 else np.stack([-d, d], 1)
        e = np.exp(d - d.max(1, keepdims=True)); conf = (e / e.sum(1, keepdims=True)).max(1)
    return [{"label": str(p), "confidence": None if c is None else round(float(c), 4)} for p, c in zip(pred, conf)]





# ---- Dataset registry (indexed: listing never unpickles data) ----
IDX = DS_DIR / "index.json"
def _idx_read():
    try: return json.loads(IDX.read_text())
    except Exception: return {}
def _idx_write(d): IDX.write_text(json.dumps(d))
def dhash(X, y):
    h = hashlib.sha1()
    if isinstance(X, np.ndarray): h.update(np.ascontiguousarray(X).tobytes())
    else:
        for x in X: h.update(x.encode() if isinstance(x, str) else np.ascontiguousarray(x).tobytes())
    h.update("\x1f".join(map(str, y)).encode()); return h.hexdigest()
# Datasets are stored as .npz holding plain arrays and JSON (read with allow_pickle=False), so a dataset file can never run code.
def _ps(a): b = [str(s).encode() for s in a]; return np.frombuffer(b"".join(b), np.uint8), np.cumsum([0] + [len(x) for x in b]).astype(np.int64)
def _us(buf, off): raw = buf.tobytes(); return [raw[off[i]:off[i + 1]].decode() for i in range(len(off) - 1)]
def _jd(o): return o.tolist() if hasattr(o, "tolist") else str(o)
def pack_ds(d):
    head = {k: v for k, v in d.items() if k not in ("X", "y")}; a = {}; a["y"], a["yo"] = _ps(d["y"])
    if d["domain"] == "nlp": a["x"], a["xo"] = _ps(d["X"])
    elif d["domain"] == "cv":
        a["nd"] = np.array([np.asarray(x).ndim for x in d["X"]]); a["shape"] = np.array([list(np.asarray(x).shape) + [0] * (3 - np.asarray(x).ndim) for x in d["X"]])
        a["px"] = np.concatenate([np.asarray(x, np.uint8).ravel() for x in d["X"]])
    else: a["x"] = np.asarray(d["X"], np.float64)
    a["head"], _ = _ps([json.dumps(head, default=_jd)]); return a
def unpack_ds(z):
    head = json.loads(_us(z["head"], np.array([0, len(z["head"])]))[0]); y = np.array(_us(z["y"], z["yo"])); dom = head["domain"]
    if dom == "nlp": X = _us(z["x"], z["xo"])
    elif dom == "cv":
        X, p = [], 0
        for nd, sh in zip(z["nd"], z["shape"]):
            s = tuple(int(v) for v in sh[:nd]); n = int(np.prod(s)); X.append(z["px"][p:p + n].reshape(s)); p += n
    else: X = z["x"]
    return {**head, "X": X, "y": y}
def _npz(i): return DS_DIR / f"{i}.npz"
def has_ds(i): return _npz(i).exists() or (DS_DIR / f"{i}.pkl").exists()
def save_ds(d):
    d["id"] = uuid.uuid4().hex[:8]; np.savez_compressed(_npz(d["id"]), **pack_ds(d))
    ix = _idx_read(); ix[d["id"]] = {"name": d["name"], "domain": d["domain"], "role": d["role"], "n": d["meta"]["n"], "hash": d.get("hash")}; _idx_write(ix); return d["id"]
def load_ds(i):
    if _npz(i).exists():
        with np.load(_npz(i), allow_pickle=False) as z: return unpack_ds(z)
    p = DS_DIR / f"{i}.pkl"; d = pickle.loads(p.read_bytes())          # legacy file written by an older version in this same workspace
    try: np.savez_compressed(_npz(i), **pack_ds(d)); p.unlink()          # convert once to the safe format
    except Exception: _npz(i).unlink(missing_ok=True)
    return d
def list_ds():
    ix = _idx_read(); ch = False
    for p in [*DS_DIR.glob("*.pkl"), *DS_DIR.glob("*.npz")]:
        if p.stem not in ix: d = load_ds(p.stem); ix[p.stem] = {"name": d["name"], "domain": d["domain"], "role": d["role"], "n": d["meta"]["n"], "hash": d.get("hash")}; ch = True
    gone = [k for k in ix if not has_ds(k)]
    for k in gone: del ix[k]; ch = True
    if ch: _idx_write(ix)
    return [{"id": k, **{f: v[f] for f in ("name", "domain", "role", "n")}} for k, v in ix.items()]

def prep_tabular(df, schema):
    """Apply the training-time schema (one-hot columns, median fill) to new tabular data."""
    F = pd.get_dummies(df, dtype=float)
    if not schema: return F.apply(pd.to_numeric, errors="coerce").fillna(0).values
    return F.reindex(columns=schema["columns"], fill_value=0).fillna(pd.Series(schema["medians"])).astype(float).values

def build_ds(domain, name, role, filename, raw, c1="", c2="", max_side=128):
    extra = {}
    if domain == "nlp":
        df = read_table(filename, raw); cols = list(df.columns)
        tc = c1 if c1 in cols else guess(cols, ["text", "content", "sentence"], cols[0]); lc = c2 if c2 in cols else guess(cols, ["label", "conspiracy", "target", "class"], cols[-1])
        X = df[tc].fillna("").astype(str).tolist(); y = df[lc].astype(str).values
    elif domain == "cv":
        z = zipfile.ZipFile(io.BytesIO(raw)); X, y = [], []; max_side = int(max_side)
        for n in z.namelist():
            parts = [p for p in n.split("/") if p]
            if len(parts) >= 2 and n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                im = Image.open(io.BytesIO(z.read(n))).convert("RGB"); im.thumbnail((max_side, max_side)); X.append(np.asarray(im)); y.append(parts[-2])
        y = np.array(y); extra["max_side"] = max_side
        if not len(y): raise ValueError("zip must contain class_name/image.png folders")
    else:
        df = read_table(filename, raw); tc = c2 if c2 in df.columns else df.columns[-1]; y = df[tc].astype(str).values; F = df.drop(columns=[tc])
        drop = [c for c in F.select_dtypes(exclude="number").columns if F[c].nunique() > 30]
        F = pd.get_dummies(F.drop(columns=drop), dtype=float); med = F.median(numeric_only=True).fillna(0); F = F.fillna(med)
        X = F.values.astype(float); extra = {"schema": {"columns": list(F.columns), "medians": med.to_dict()}, "dropped_columns": drop}
    return finish(domain, name, role, X, y, extra)

def finish(domain, name, role, X, y, extra=None):
    h = dhash(X, y)
    for k, v in _idx_read().items():           # identical content already registered -> reuse (keeps experiments comparable)
        if v.get("hash") == h and v["domain"] == domain and v["role"] == role and has_ds(k):
            d = load_ds(k); d["deduplicated"] = True; return d
    cls, cnt = np.unique(y, return_counts=True); meta = {"n": len(y), "classes": dict(zip(map(str, cls), map(int, cnt)))}; w = []
    if domain == "nlp":
        L = np.array([len(t.split()) for t in X]); seen = {}
        for t, l in zip(X, y): seen.setdefault(t, set()).add(str(l))
        dup, conf = len(X) - len(seen), sum(len(v) > 1 for v in seen.values())
        meta.update(avg_words=round(float(L.mean()), 1), max_words=int(L.max()), empty_texts=int((L == 0).sum()), duplicates=dup, label_conflicts=conf, samples=[t[:140] for t in X[:3]])
        if dup: w.append(f"{dup} duplicate texts (can leak across splits).")
        if conf: w.append(f"{conf} identical texts carry different labels (label noise).")
    elif domain == "cv": meta.update(image_shape=list(X[0].shape))
    else:
        meta.update(n_features=int(np.asarray(X).shape[1]))
        if (extra or {}).get("dropped_columns"): w.append("Dropped high-cardinality text columns: " + ", ".join(extra["dropped_columns"]))
    imb = cnt.max() / max(cnt.min(), 1)
    if imb > 2: w.append(f"Class imbalance {imb:.1f}:1 - prefer macro-F1 / balanced accuracy.")
    if len(y) < 100: w.append("Very small dataset: use k-fold or repeated seeds for reliable estimates.")
    if cnt.min() < 5: w.append("A class has fewer than 5 samples: stratified splitting/CV may fail.")
    meta["warnings"] = w; d = {"domain": domain, "name": name, "role": role, "X": X, "y": y, "meta": meta, "hash": h, **(extra or {})}; save_ds(d); return d

def demo(domain):
    rng = np.random.RandomState(0)
    if domain == "nlp":
        pos = ["this is a great and wonderful result", "I love the amazing support", "fantastic quality, very happy", "excellent work and brilliant ideas"]
        neg = ["this is a terrible and awful result", "I hate the horrible service", "bad quality, very upset", "poor work and dreadful ideas"]
        X, y = [], []
        for i in range(120):
            b = rng.choice(["!!!", "", " #TestTag", " http://x.com"]); lab = i % 2
            X.append(str(rng.choice(pos if lab else neg)) + str(b)); y.append("Yes" if lab else "No")
        return finish(domain, "demo-text", "train", X, np.array(y))
    if domain == "cv":
        from sklearn.datasets import load_digits
        D = load_digits(); return finish(domain, "demo-digits", "train", [np.stack([(im * 16).astype(np.uint8)] * 3, -1) for im in D.images], D.target.astype(str))
    from sklearn.datasets import load_wine
    D = load_wine(); return finish(domain, "demo-wine", "train", D.data, D.target.astype(str), {"schema": {"columns": list(D.feature_names), "medians": dict(zip(D.feature_names, np.median(D.data, 0).tolist()))}})
