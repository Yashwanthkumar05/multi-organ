import sys, io
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from libzim.reader import Archive
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from transformers import pipeline, MarianMTModel, MarianTokenizer
import faiss
import numpy as np
import pickle
import os
import re
import langdetect
from langdetect import detect

# =============================================================
#  CONFIG
# =============================================================

ZIM_FILE        = "chemistry_test.zim"
CACHE_FILE      = "chem_embeddings.pkl"

# Upgraded models
EMBED_MODEL     = "pritamdeka/S-PubMedBert-MS-MARCO"   # science-aware embeddings
QA_MODEL        = "deepset/roberta-base-squad2"         # extractive QA
EMBEDDING_DIM   = 768                                   # PubMedBERT uses 768

BM25_WEIGHT     = 0.3
SEMANTIC_WEIGHT = 0.7
SCORE_THRESHOLD = 0.25

TOP_ARTICLES    = 5
TOP_PARAGRAPHS  = 5
QA_TRIES        = 3
QA_CONFIDENCE   = 0.1
MAX_PARA_CHARS  = 1500
SMS_CHAR_LIMIT  = 160

# Summarizer — compresses multi-paragraph context into one clean SMS sentence
SUMMARIZER_MODEL = "sshleifer/distilbart-cnn-12-6"

# =============================================================
#  SUPPORTED LANGUAGES
#  Maps langdetect code -> Helsinki-NLP model name
# =============================================================

LANG_TO_ENGLISH = {
    "ta": "Helsinki-NLP/opus-mt-ta-en",   # Tamil  -> English
    "hi": "Helsinki-NLP/opus-mt-hi-en",   # Hindi  -> English
    "te": "Helsinki-NLP/opus-mt-te-en",   # Telugu -> English
    "ml": "Helsinki-NLP/opus-mt-ml-en",   # Malayalam -> English
    "kn": "Helsinki-NLP/opus-mt-kn-en",   # Kannada -> English
    "bn": "Helsinki-NLP/opus-mt-bn-en",   # Bengali -> English
    "mr": "Helsinki-NLP/opus-mt-mr-en",   # Marathi -> English
    "ur": "Helsinki-NLP/opus-mt-ur-en",   # Urdu   -> English
}

ENGLISH_TO_LANG = {
    "ta": "Helsinki-NLP/opus-mt-en-ta",
    "hi": "Helsinki-NLP/opus-mt-en-hi",
    "te": "Helsinki-NLP/opus-mt-en-te",
    "ml": "Helsinki-NLP/opus-mt-en-ml",
    "kn": "Helsinki-NLP/opus-mt-en-kn",
    "bn": "Helsinki-NLP/opus-mt-en-bn",
    "mr": "Helsinki-NLP/opus-mt-en-mr",
    "ur": "Helsinki-NLP/opus-mt-en-ur",
}

LANG_NAMES = {
    "ta": "Tamil",
    "hi": "Hindi",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "bn": "Bengali",
    "mr": "Marathi",
    "ur": "Urdu",
    "en": "English",
}

# Cache loaded translation models to avoid reloading
_translation_cache: dict = {}

# =============================================================
#  CHEMISTRY QUERY EXPANSION
# =============================================================

CHEM_SYNONYMS = {
    "h2o":          "water",
    "nacl":         "sodium chloride",
    "co2":          "carbon dioxide",
    "h2so4":        "sulfuric acid",
    "hcl":          "hydrochloric acid",
    "naoh":         "sodium hydroxide",
    "nh3":          "ammonia",
    "ch4":          "methane",
    "c2h5oh":       "ethanol",
    "fe":           "iron",
    "au":           "gold",
    "ag":           "silver",
    "cu":           "copper",
    "pb":           "lead",
    "na":           "sodium",
    "k":            "potassium",
    "ca":           "calcium",
    "mg":           "magnesium",
    "cl":           "chlorine",
    "o2":           "oxygen",
    "n2":           "nitrogen",
    "h2":           "hydrogen",
    "rust":         "iron oxide corrosion",
    "salt":         "sodium chloride",
    "baking soda":  "sodium bicarbonate",
    "vinegar":      "acetic acid",
    "acid rain":    "sulfuric acid nitrogen oxide precipitation",
    "oxidation":    "redox electron loss oxidation",
    "reduction":    "redox electron gain reduction",
    "ph":           "pH acidity alkalinity",
    "periodic":     "periodic table elements",
    "bond":         "chemical bond covalent ionic",
    "mol":          "mole molar mass",
    "rxn":          "reaction chemical equation",
    "eq":           "equilibrium chemical balance",
    "electrolysis": "electrolysis electrode anode cathode",
    "titration":    "titration neutralisation acid base",
    "alkane":       "alkane saturated hydrocarbon",
    "alkene":       "alkene unsaturated hydrocarbon",
    "polymer":      "polymer monomer polymerisation",
    "catalyst":     "catalyst activation energy reaction rate",
    "isotope":      "isotope atomic mass neutron",
    "valency":      "valence electron bond",
    "atomic no":    "atomic number proton",
    "mol wt":       "molecular weight molar mass",
}

def expand_query(query: str) -> str:
    q = query.lower().strip()
    for shorthand, expansion in CHEM_SYNONYMS.items():
        if shorthand in q:
            q = q.replace(shorthand, expansion)
    return q

def tokenize(text: str) -> list:
    return re.findall(r'\b\w+\b', text.lower())

# =============================================================
#  LANGUAGE DETECTION
# =============================================================

def detect_language(text: str) -> str:
    """Detect language code. Returns 'en' if detection fails."""
    try:
        lang = detect(text)
        return lang
    except Exception:
        return "en"

# =============================================================
#  TRANSLATION LAYER
# =============================================================

def _load_translation_model(model_name: str):
    """Load and cache a MarianMT translation model."""
    if model_name not in _translation_cache:
        print(f"  Loading translation model: {model_name}")
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model     = MarianMTModel.from_pretrained(model_name)
        _translation_cache[model_name] = (tokenizer, model)
    return _translation_cache[model_name]


def translate(text: str, model_name: str) -> str:
    """Translate text using a MarianMT model."""
    tokenizer, model = _load_translation_model(model_name)
    inputs  = tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=512)
    outputs = model.generate(**inputs)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def to_english(text: str, lang: str) -> str:
    """Translate any supported language to English."""
    if lang == "en" or lang not in LANG_TO_ENGLISH:
        return text
    model_name = LANG_TO_ENGLISH[lang]
    return translate(text, model_name)


def from_english(text: str, lang: str) -> str:
    """Translate English answer back to original language."""
    if lang == "en" or lang not in ENGLISH_TO_LANG:
        return text
    model_name = ENGLISH_TO_LANG[lang]
    return translate(text, model_name)

# =============================================================
#  LOAD ZIM FILE
# =============================================================

print("Opening ZIM file...")
zim = Archive(ZIM_FILE)

titles = []
for i in range(zim.article_count):
    try:
        entry = zim._get_entry_by_id(i)
        t = entry.title.strip()
        if t:
            titles.append(t)
    except Exception as e:
        print(f"  Skipping entry {i}: {e}")

print(f"Loaded {len(titles)} titles")

# =============================================================
#  BM25 INDEX
# =============================================================

print("Building BM25 index...")
tokenized_titles = [tokenize(t) for t in titles]
bm25 = BM25Okapi(tokenized_titles)
print("BM25 index ready")

# =============================================================
#  SEMANTIC INDEX  (upgraded: PubMedBERT)
# =============================================================

print(f"Loading embedding model: {EMBED_MODEL}")
embed_model = SentenceTransformer(EMBED_MODEL)

if os.path.exists(CACHE_FILE):
    print("Loading cached embeddings...")
    with open(CACHE_FILE, "rb") as f:
        embeddings = pickle.load(f)
    # Rebuild if embedding dim has changed (model swap)
    if embeddings.shape[1] != EMBEDDING_DIM:
        print(f"  Cache dim {embeddings.shape[1]} != {EMBEDDING_DIM}, rebuilding...")
        os.remove(CACHE_FILE)
        embeddings = None

if not os.path.exists(CACHE_FILE):
    print("Encoding titles — this may take a few minutes...")
    embeddings = embed_model.encode(
        titles,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(embeddings, f)
    print(f"Embeddings saved to: {CACHE_FILE}")

faiss.normalize_L2(embeddings)
faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
faiss_index.add(embeddings)
print(f"Semantic index ready -- {faiss_index.ntotal} vectors")

# =============================================================
#  QA MODEL  (upgraded: flan-t5 generative)
# =============================================================

print(f"Loading QA model: {QA_MODEL}")
qa_pipeline = pipeline(
    "question-answering",
    model=QA_MODEL
)
print("QA model ready")

print("Loading summarizer model...")
summarizer = pipeline(
    "summarization",
    model=SUMMARIZER_MODEL
)
print("Summarizer ready\n")

# =============================================================
#  ARTICLE FETCHER
# =============================================================

def fetch_article(title: str) -> list[str] | None:
    if not zim.has_entry_by_title(title):
        return None

    entry = zim.get_entry_by_title(title)
    item  = entry.get_item()
    html  = bytes(item.content).decode("utf-8", errors="replace")
    soup  = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "table", "sup", "figure"]):
        tag.decompose()

    paragraphs = [
        p.get_text(strip=True)
        for p in soup.find_all("p")
        if len(p.get_text(strip=True)) > 80
    ]
    return paragraphs if paragraphs else None

# =============================================================
#  HYBRID ARTICLE SEARCH
# =============================================================

def hybrid_search(query: str, top_n: int = TOP_ARTICLES) -> list[tuple[str, float]]:
    expanded = expand_query(query)

    # BM25
    bm25_scores = bm25.get_scores(tokenize(expanded))
    bm25_max    = bm25_scores.max()
    if bm25_max > 0:
        bm25_scores = bm25_scores / bm25_max

    # Semantic
    q_vec = embed_model.encode([expanded], convert_to_numpy=True)
    faiss.normalize_L2(q_vec)
    sem_scores, sem_indices = faiss_index.search(q_vec, len(titles))

    sem_norm = np.zeros(len(titles))
    for idx, score in zip(sem_indices[0], sem_scores[0]):
        sem_norm[idx] = max(0.0, float(score))

    combined = BM25_WEIGHT * bm25_scores + SEMANTIC_WEIGHT * sem_norm
    best     = np.argsort(combined)[::-1][:top_n]

    return [(titles[i], float(combined[i])) for i in best]

# =============================================================
#  PARAGRAPH RETRIEVAL
# =============================================================

def retrieve_paragraphs(query: str, articles: list) -> list[tuple[str, str, float]]:
    paragraphs, meta = [], []

    for title, _ in articles:
        paras = fetch_article(title)
        if not paras:
            continue
        for p in paras:
            paragraphs.append(p)
            meta.append(title)

    if not paragraphs:
        return []

    para_emb = embed_model.encode(paragraphs, convert_to_numpy=True)
    faiss.normalize_L2(para_emb)

    para_index = faiss.IndexFlatIP(EMBEDDING_DIM)
    para_index.add(para_emb)

    q_vec = embed_model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_vec)

    scores, ids = para_index.search(q_vec, min(TOP_PARAGRAPHS, len(paragraphs)))

    return [
        (paragraphs[i], meta[i], float(scores[0][rank]))
        for rank, i in enumerate(ids[0])
    ]

# =============================================================
#  GENERATIVE QA  (flan-t5)
# =============================================================

# =============================================================
#  QUERY REWRITER
#  Converts conversational questions into clean factual queries
#  so RoBERTa finds the right paragraph
# =============================================================

QUERY_REWRITES = {
    # Safety / edibility questions -> redirect to properties
    r"(is|can).*(safe|eat|drink|toxic|dangerous|harmful|poison)": "properties and safety of {topic}",
    # "what is X" -> definition
    r"what is (.+)":                                               "definition of {topic}",
    # "how does X work" -> mechanism
    r"how does (.+) work":                                         "{topic} mechanism and process",
    # "why does X" -> cause/reason
    r"why does (.+)":                                              "cause and reason for {topic}",
    # "difference between X and Y"
    r"difference between (.+) and (.+)":                          "compare {topic}",
}

def rewrite_query(query: str) -> str:
    """
    Rewrite conversational query into a factual retrieval query.
    E.g. "is methane safe to eat" -> "properties and safety of methane"
    """
    q = query.lower().strip()

    # Extract the core topic (non-stopword content words)
    stopwords = {"is","are","was","were","can","could","does","do","what",
                 "how","why","when","where","who","a","an","the","to","of",
                 "in","on","at","for","with","about","safe","eat","drink"}
    words = [w for w in re.findall(r"\w+", q) if w not in stopwords]
    topic = " ".join(words[:4]) if words else q

    for pattern, template in QUERY_REWRITES.items():
        if re.search(pattern, q):
            return template.format(topic=topic)

    return q   # no rewrite needed


def build_context(paragraphs: list, question: str, max_chars: int = 1500) -> tuple:
    """
    Instead of using only the top-1 paragraph, merge the top-N
    most relevant paragraphs into one context block for RoBERTa.
    Also returns the intro paragraph (first para of best article)
    as a fallback summary source.
    Returns (merged_context, intro_paragraph, best_source)
    """
    if not paragraphs:
        return "", "", ""

    merged   = []
    total    = 0
    source   = paragraphs[0][1]
    intro    = paragraphs[0][0]   # first/best paragraph as intro

    for para, meta, score in paragraphs:
        if total + len(para) > max_chars:
            break
        merged.append(para)
        total += len(para)

    return " ".join(merged), intro, source


def run_qa(question: str, context: str):
    """Run RoBERTa extractive QA -- returns (answer, score) or (None, 0)."""
    try:
        result = qa_pipeline(
            question=question,
            context=context[:MAX_PARA_CHARS],
            handle_impossible_answer=True,
            max_answer_len=100
        )
        if result["score"] < QA_CONFIDENCE:
            return None, result["score"]
        return result["answer"], result["score"]
    except Exception as e:
        print(f"  QA error: {e}")
        return None, 0.0

# =============================================================
#  WEIGHT TUNER  (optional utility)
# =============================================================

def tune_weights(test_queries: dict):
    """
    Find optimal BM25/Semantic weights for your ZIM file.
    test_queries = {"what is sulfuric acid": "Sulfuric acid", ...}
    """
    print("\n-- Weight Tuner --")
    best_weights = (0.3, 0.7)
    best_correct = 0

    for bm25_w in [0.1, 0.2, 0.3, 0.4, 0.5]:
        sem_w   = round(1.0 - bm25_w, 1)
        correct = 0

        for query, expected in test_queries.items():
            bm25_s = bm25.get_scores(tokenize(expand_query(query)))
            bm_max = bm25_s.max()
            if bm_max > 0:
                bm25_s = bm25_s / bm_max

            q_vec = embed_model.encode([query], convert_to_numpy=True)
            faiss.normalize_L2(q_vec)
            ss, si = faiss_index.search(q_vec, len(titles))

            sn = np.zeros(len(titles))
            for idx, sc in zip(si[0], ss[0]):
                sn[idx] = max(0.0, float(sc))

            combined  = bm25_w * bm25_s + sem_w * sn
            best_idx  = int(np.argmax(combined))
            if titles[best_idx].lower() == expected.lower():
                correct += 1

        print(f"  BM25={bm25_w} / Semantic={sem_w} -> {correct}/{len(test_queries)} correct")
        if correct > best_correct:
            best_correct  = correct
            best_weights  = (bm25_w, sem_w)

    print(f"\n  Best: BM25={best_weights[0]} / Semantic={best_weights[1]}")
    return best_weights

# =============================================================
#  MAIN SEARCH  (full multilingual pipeline)
# =============================================================

def search(query: str, sms_mode: bool = False):
    """
    Full pipeline:
      Input (any language)
        -> Detect language
        -> Translate to English
        -> Rewrite query for better retrieval
        -> Expand chemical formulas/synonyms
        -> Hybrid search (BM25 + Semantic)
        -> Paragraph retrieval (FAISS re-rank)
        -> Merge top paragraphs into context
        -> RoBERTa extractive QA
        -> Summarize for SMS
        -> Translate back to original language
    """

    print("\n" + "=" * 60)
    print(f"  Query    : {query}")

    # --- Step 1: Language detection ---
    lang      = detect_language(query)
    lang_name = LANG_NAMES.get(lang, lang.upper())
    print(f"  Language : {lang_name} ({lang})")

    # --- Step 2: Translate to English ---
    if lang != "en":
        print(f"  Translating {lang_name} -> English...")
        english_query = to_english(query, lang)
        print(f"  Translated : {english_query}")
    else:
        english_query = query

    # --- Step 3: Rewrite query for better retrieval ---
    retrieval_query = rewrite_query(english_query)
    expanded_query  = expand_query(retrieval_query)
    if expanded_query != english_query.lower():
        print(f"  Rewritten  : {expanded_query}")

    print("=" * 60)

    # --- Step 4: Hybrid article search ---
    articles = hybrid_search(expanded_query)

    if not articles or articles[0][1] < SCORE_THRESHOLD:
        msg = "Sorry, no matching chemistry article found."
        if lang != "en":
            msg = from_english(msg, lang)
        print(f"\n  {msg}")
        return msg

    if not sms_mode:
        print("\n  Top articles:")
        for i, (t, s) in enumerate(articles, 1):
            bar   = "#" * int(s * 20)
            label = " << best" if i == 1 else ""
            print(f"    {i}. {t:<40} {s:.3f}  {bar}{label}")

    # --- Step 5: Paragraph retrieval ---
    paragraphs = retrieve_paragraphs(expanded_query, articles)

    if not paragraphs:
        msg = "Article found but could not extract content."
        if lang != "en":
            msg = from_english(msg, lang)
        print(f"\n  {msg}")
        return msg

    # --- Step 6: Build merged context from top paragraphs ---
    merged_context, intro_para, best_source = build_context(paragraphs, english_query)

    # --- Step 7: RoBERTa QA on merged context ---
    # Try original query first, then rewritten query
    best_answer, best_score = run_qa(english_query, merged_context)

    if not best_answer or best_score < 0.15:
        # Retry with rewritten query
        best_answer, best_score = run_qa(expanded_query, merged_context)

    if not best_answer or best_score < 0.1:
        # Fallback: use intro paragraph directly as answer source
        best_answer = intro_para[:300]
        best_score  = 0.0

    # --- Step 8: Translate answer back ---
    if lang != "en":
        print(f"\n  Translating answer -> {lang_name}...")
        final_answer = from_english(best_answer, lang)
    else:
        final_answer = best_answer

    # --- Output ---
    print("\n" + "-" * 60)
    print(f"  Answer   : {final_answer}")
    if lang != "en":
        print(f"  (English): {best_answer}")
    print(f"  Score    : {round(best_score, 3)}")
    print(f"  Source   : {best_source}")
    print("-" * 60)

    if not sms_mode:
        print("\n  Context used:\n")
        print(merged_context[:600])

    # --- Step 9: SMS — summarize into clean 160-char reply ---
    if sms_mode:
        sms_text = summarize_for_sms(
            qa_answer = best_answer,
            context   = merged_context,
            question  = english_query
        )
        if lang != "en":
            sms_text = from_english(sms_text, lang)
        return sms_text

    return final_answer

# =============================================================
#  SMS GATEWAY SIMULATOR
#  Simulates receiving an SMS and sending a reply
# =============================================================

def summarize_for_sms(qa_answer: str, context: str, question: str) -> str:
    """
    Build a complete, informative SMS reply within 160 chars.

    Strategy:
      1. Start with the RoBERTa extracted answer (most precise)
      2. Use distilbart to summarize the full context into 1 sentence
      3. Merge: if QA answer is already a complete sentence use it,
         otherwise prefix it with the summarized context
      4. Trim cleanly at sentence boundary within 160 chars
    """

    # --- Step 1: Try to use QA answer directly if complete ---
    qa_clean = qa_answer.strip().rstrip(".")
    if len(qa_clean) > 20 and len(qa_clean) <= 130:
        # QA answer is substantial and fits — enrich with one extra fact
        try:
            summary = summarizer(
                context,
                max_length=60,
                min_length=20,
                do_sample=False
            )[0]["summary_text"].strip()

            # Combine: answer + summary context if it fits
            combined = f"{qa_clean}. {summary}"
            if len(combined) <= SMS_CHAR_LIMIT:
                return smart_trim(combined, SMS_CHAR_LIMIT)
        except Exception:
            pass
        return smart_trim(qa_clean, SMS_CHAR_LIMIT)

    # --- Step 2: QA answer too short/long — summarize context directly ---
    try:
        # Calculate token-safe length (distilbart needs reasonable input)
        safe_context = context[:1024]
        summary = summarizer(
            safe_context,
            max_length=80,
            min_length=30,
            do_sample=False
        )[0]["summary_text"].strip()
        return smart_trim(summary, SMS_CHAR_LIMIT)
    except Exception:
        pass

    # --- Fallback: trim QA answer at sentence boundary ---
    return smart_trim(qa_answer, SMS_CHAR_LIMIT)


def smart_trim(text: str, limit: int) -> str:
    """
    Trim text to fit within limit characters.
    Cuts at the last complete sentence boundary, not mid-word.
    """
    if len(text) <= limit:
        return text

    # Try to cut at last full stop within limit
    cutoff = text[:limit]
    last_period = cutoff.rfind(".")
    if last_period > limit // 2:
        return cutoff[:last_period + 1]

    # Try last space (avoid cutting a word)
    last_space = cutoff.rfind(" ")
    if last_space > 0:
        return cutoff[:last_space] + "..."

    return cutoff[:limit - 3] + "..."


def handle_sms(phone_number: str, message: str):
    """
    Simulate SMS receive -> process -> reply.
    In production, replace print() with your SMS API call
    (e.g. Twilio, MSG91, Textlocal for India).
    """
    print("\n" + "*" * 60)
    print(f"  SMS FROM : {phone_number}")
    print(f"  MESSAGE  : {message}")
    print("*" * 60)

    reply = search(message, sms_mode=True)

    print(f"\n  SMS REPLY ({len(reply)} chars):")
    print(f"  {reply}")
    print("*" * 60)
    return reply

# =============================================================
#  RUN
# =============================================================

if __name__ == "__main__":

    print("\n" + "#" * 60)
    print("  CHEMISTRY SMS SYSTEM")
    print("  Ask any chemistry question in any language.")
    print("  Supported: English, Tamil, Hindi, Telugu,")
    print("  Malayalam, Kannada, Bengali, Marathi, Urdu")
    print("  Type \'quit\' to exit.")
    print("#" * 60)

    while True:
        print()
        phone = input("  Phone number (or press Enter to skip): ").strip()
        if phone.lower() == "quit":
            print("  Goodbye!")
            break
        if not phone:
            phone = "+91-0000000000"

        message = input("  Your question: ").strip()
        if message.lower() in ("quit", "exit", "q"):
            print("  Goodbye!")
            break
        if not message:
            print("  Please enter a question.")
            continue

        handle_sms(phone, message)