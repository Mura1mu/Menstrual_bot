from pathlib import Path
from datetime import datetime
import re

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

import pandas as pd
from sentence_transformers import SentenceTransformer, util  # pip install sentence-transformers
from rapidfuzz import process, fuzz                          # pip install rapidfuzz
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM # pip install transformers torch
from langdetect import detect                                # pip install langdetect
from googletrans import Translator

# CONFIG & GLOBALS

APP_ROOT = Path(__file__).parent
CSV_PATH = APP_ROOT / "training_data.csv"

# Retriever globals
QUESTIONS, ANSWERS, KB_EMB, MODEL = [], [], None, None
RETRIEVER_READY = False
NORM_QUESTIONS = []  # normalized Qs for fuzzy search

# Generator (instruction-tuned, CPU-friendly)
FLAN_MODEL_ID = "google/flan-t5-base"
FLAN_TOK = AutoTokenizer.from_pretrained(FLAN_MODEL_ID)
FLAN_MDL = AutoModelForSeq2SeqLM.from_pretrained(FLAN_MODEL_ID)
FLAN_MDL.eval()

# Global Translator instance for all translation tasks and rich features
TRANSLATOR = Translator()

SYSTEM = (
    "You are AskBinti, a clear, friendly menstrual health assistant. "
    "You are NOT a doctor. Be concise, practical, and safe. "
    "If symptoms suggest an emergency, advise urgent care."
)

# Retrieval thresholds (tune with logs)
HIGH_CONF = 0.72   # >= HIGH_CONF => return FAQ answer
LOW_CONF  = 0.55   # <= LOW_CONF  => skip FAQ; use FLAN
FUZZY_OK  = 0.78   # RapidFuzz token_set_ratio threshold (0..1)


# HELPER FUNCTIONS

def _guess_col(cols, candidates):
    """Find a likely column among candidates (case/substring tolerant)."""
    cl = [c.lower().strip() for c in cols]
    # exact
    for cand in candidates:
        cand_l = cand.lower().strip()
        if cand_l in cl:
            return cols[cl.index(cand_l)]
    # startswith/contains
    for cand in candidates:
        cand_l = cand.lower().strip()
        for i, c in enumerate(cl):
            if c.startswith(cand_l) or cand_l in c:
                return cols[i]
    return None

def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def fuzzy_lookup(user_q: str):
    """Return (idx, score0to1) best fuzzy match against KB, or None."""
    if not QUESTIONS:
        return None
    q = _normalize(user_q)
    if not q:
        return None
    # precomputed normalized KB
    cand, score, idx = process.extractOne(q, NORM_QUESTIONS, scorer=fuzz.token_set_ratio)
    return (idx, score / 100.0)

def load_retriever():
    """Try to load CSV + build embeddings. If anything fails, run FLAN-only."""
    global QUESTIONS, ANSWERS, KB_EMB, MODEL, RETRIEVER_READY, NORM_QUESTIONS
    try:
        if not CSV_PATH.exists():
            raise FileNotFoundError(f"{CSV_PATH} not found")

        df = pd.read_csv(CSV_PATH, encoding_errors="ignore")

        q_col = _guess_col(df.columns, ["instruction (string)", "instruction", "question", "prompt", "input", "user_question"])
        a_col = _guess_col(df.columns, ["output (string)", "output", "answer", "completion", "response"])

        if not q_col or not a_col:
            text_cols = [c for c in df.columns if df[c].dtype == "object"]
            if len(text_cols) >= 2:
                q_col, a_col = text_cols[0], text_cols[1]
            else:
                raise ValueError(f"Could not find Q/A columns. Available: {list(df.columns)}")

        QUESTIONS = df[q_col].fillna("").astype(str).tolist()
        ANSWERS   = df[a_col].fillna("").astype(str).tolist()

        MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        KB_EMB = MODEL.encode(QUESTIONS, convert_to_numpy=True, normalize_embeddings=True)

        NORM_QUESTIONS = [_normalize(q) for q in QUESTIONS]
        RETRIEVER_READY = True
        print(f"[KB] Loaded {len(QUESTIONS)} Q/A from '{CSV_PATH.name}' (Q='{q_col}', A='{a_col}')")
    except Exception as e:
        RETRIEVER_READY = False
        QUESTIONS, ANSWERS, KB_EMB, MODEL, NORM_QUESTIONS = [], [], None, None, []
        print(f"[WARN] Retriever disabled (using FLAN only): {e}")

def gen_fallback(user_q: str, allow_clarify: bool = False) -> str:
    """Generate with FLAN-T5; optionally ask one clarifying question if unclear."""
    clarify = (" If the question seems unclear or heavily misspelled, ask ONE short clarifying question "
               "instead of answering, max 15 words.") if allow_clarify else ""
    prompt = (
        f"{SYSTEM}\n\n"
        f"Answer the question in 80–120 words. Use plain language.{clarify}\n"
        f"Question: {user_q}\nAnswer:"
    )
    inp = FLAN_TOK(prompt, return_tensors="pt")
    out = FLAN_MDL.generate(
        **inp,
        max_new_tokens=140,
        num_beams=4,
        no_repeat_ngram_size=3
    )
    txt = FLAN_TOK.decode(out[0], skip_special_tokens=True).strip()
    ans = txt.split("Answer:", 1)[-1].strip() if "Answer:" in txt else txt

    # Retry once if too short/useless
    if len(ans) < 40:
        prompt2 = (
            f"{SYSTEM}\n\n"
            "You must provide a helpful answer of 90–120 words about menstrual health. "
            "If the question is unclear, ask ONE short clarifying question first.\n"
            f"Question: {user_q}\nAnswer:"
        )
        inp2 = FLAN_TOK(prompt2, return_tensors="pt")
        out2 = FLAN_MDL.generate(
            **inp2,
            max_new_tokens=150,
            num_beams=4,
            no_repeat_ngram_size=3
        )
        txt2 = FLAN_TOK.decode(out2[0], skip_special_tokens=True).strip()
        ans2 = txt2.split("Answer:", 1)[-1].strip() if "Answer:" in txt2 else txt2
        if len(ans2) > len(ans):
            ans = ans2

    return ans

def add_safety(text: str) -> str:
    """
    Append simple red-flag guidance + disclaimer.
    NOTE: The safety warning is always added in English first, then the whole 
    response is translated later in get_answer if original_lang is 'sw'.
    """
    lower = text.lower()
    alerts = []
    flags = {
        "severe pain": "Severe pain → urgent care",
        "faint": "Fainting/dizziness → urgent care",
        "fever": "Fever with pelvic pain → possible infection",
        "pregnan": "Bleeding in pregnancy → urgent care",
        "soaking": "Soaking pad/tampon hourly → heavy bleeding",
        "clots": "Very large clots → heavy bleeding"
    }
    for k, v in flags.items():
        if k in lower:
            alerts.append(v)
    
    # Ensure text ends with a period before appending
    if text and not text.strip().endswith((".", "?", "!")):
        text = text.strip() + "."
        
    tail = " ⚠️ " + "; ".join(sorted(set(alerts))) + "." if alerts else ""
    disclaimer = " (Educational info only)"
    
    return (text + tail + disclaimer).strip()

def process_dictionary_query(user_q: str, original_lang: str) -> str | None:
    """
    Checks if the query is a simple dictionary lookup (e.g., 'define X')
    and uses googletrans to fetch definitions, examples, and alternate translations.
    """
    try:
        norm_q = user_q.lower().strip()
        # Simple patterns to detect dictionary queries
        match = re.search(r'(what is|what are|define|meaning of|mfano wa|maana ya)\s+(.*)', norm_q)
        if not match:
            return None

        # Extract the key term the user is asking about
        key_term = match.group(2).strip()
        
        # If the key term is just a single word or short phrase, proceed with lookup
        if len(key_term.split()) > 4:
            return None 

        # We always translate the key term to English first for a richer lookup
        if original_lang != 'en':
            translation = TRANSLATOR.translate(key_term, src=original_lang, dest='en')
            lookup_term = translation.text
        else:
            lookup_term = key_term

        # Use the core translate method which fetches rich data
        # Note: dest='en' is often best for dictionary data, but we use the source lang as dest 
        # to ensure we get the full results list.
        result = TRANSLATOR.translate(lookup_term, dest='en', src='auto')

        response_parts = []
        
        # 1. Definitions (like the Ruby Gem's 'definitions' feature)
        if result.extra_data and result.extra_data.get('definitions'):
            response_parts.append(f"**Definitions for '{key_term}' ({result.src.upper()}):**")
            for part_of_speech, definitions in result.extra_data['definitions']:
                response_parts.append(f"*{part_of_speech.capitalize()}*")
                for i, (definition, example, synonym) in enumerate(definitions[:3]): # Limit to 3 defs
                    # We only include the definition text
                    response_parts.append(f"• {definition.strip().capitalize()}")

        # 2. Examples (like the Ruby Gem's 'examples' feature)
        if result.extra_data and result.extra_data.get('examples'):
            response_parts.append("\n**Example Usage:**")
            for i, example in enumerate(result.extra_data['examples'][0][:2]): # Limit to 2 examples
                response_parts.append(f"• {example.strip().capitalize()}")

        # 3. Alternate Translations (like the Ruby Gem's 'alternate_translations' feature)
        if result.extra_data and result.extra_data.get('all-translations'):
            # The 'all-translations' is complex, but the 'extra_data.confidence' usually holds alternates
            # We'll use the 'definitions' synonym part for alternate words if available
            synonyms = []
            if result.extra_data.get('definitions'):
                for part_of_speech, definitions in result.extra_data['definitions']:
                    for definition, example, synonym_list in definitions:
                        if synonym_list:
                            synonyms.extend(synonym_list)
            
            if synonyms:
                unique_synonyms = sorted(list(set(synonyms)))
                response_parts.append("\n**Alternate Words (Synonyms):**")
                response_parts.append(", ".join(unique_synonyms[:5])) # Limit to 5 alternates

        # If we successfully found rich data, format and return it
        if len(response_parts) > 1: # More than just the header
            final_reply = "\n".join(response_parts)
            
            # Translate the final reply back to Kiswahili if needed
            if original_lang == 'sw':
                translated_reply = TRANSLATOR.translate(final_reply, src='en', dest='sw')
                return translated_reply.text
                
            return final_reply
            
    except Exception as e:
        print(f"[WARN] Dictionary lookup failed: {e}")
        return None
        
    return None

def get_answer(user_q: str) -> str:
    """Hybrid QA: fuzzy rescue FIRST, then dense retriever, then FLAN fallback. Always add safety."""
    
    # 1. Detect Language
    try:
        detected_lang = detect(user_q)
    except:
        detected_lang = "en"  # Default to English if detection fails

    original_lang = detected_lang
    
    # 2. Check for Salutations
    salutations_en = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening", "greetings", "howdy", "sup", "yo"]
    salutations_sw = ["habari", "jambo", "hodi", "karibu", "asante", "nzuri", "sasa", "pole", "mambo", "shikamoo"]
    
    norm_q = _normalize(user_q)
    
    # Check if the query contains a salutation word AND is very short (max 4 words)
    is_salutation_word = any(sal in norm_q.split() for sal in salutations_en) or any(sal in norm_q.split() for sal in salutations_sw)
    is_short_query = len(norm_q.split()) <= 4
    
    if is_salutation_word and is_short_query:
        greeting = "Hello! I'm AskBinti, your friendly menstrual health assistant. How can I help you today? 🌸"
        if original_lang == "sw":
            greeting = "Habari! Mimi ni AskBinti, msaidizi wako wa afya ya hedhi. Ninawezaje kukusaidia leo? 🌸"
        # Greetings are already safe and in the correct language, so we return early
        return greeting 

    # 3. Check for Dictionary/Rich Feature Query
    dictionary_reply = process_dictionary_query(user_q, original_lang)
    if dictionary_reply:
        return dictionary_reply
    # 

    # 4. Core QA Logic 
    
    # Translate if necessary (for QA lookup only)
    user_q_for_qa = user_q
    if detected_lang == "sw":
        try:
            # FIX: If the query is short/generic, we still translate it for the
            # echo check below, but we don't need a full-blown translation failure warning.
            translation = TRANSLATOR.translate(user_q, src='sw', dest='en')
            user_q_for_qa = translation.text
        except:
            print("[WARN] Swahili to English QA translation for lookup failed.")
            # Fallback to original if translation fails for QA

    ans = "" # Initialize ans before QA flow
    
    # If retriever isn't ready, go generator (allow clarifying Q)
    if not RETRIEVER_READY or MODEL is None or KB_EMB is None or not QUESTIONS:
        ans = gen_fallback(user_q_for_qa, allow_clarify=True)
    else:
        # ---- 1) Fuzzy match first (handles typos like 'crampz') ----
        fr = fuzzy_lookup(user_q_for_qa)
        if fr:
            f_idx, f_score = fr
            if f_score >= FUZZY_OK:
                ans = ANSWERS[f_idx]
            else:
                # ---- 2) Dense similarity (MiniLM) ----
                query_emb = MODEL.encode(user_q_for_qa, convert_to_numpy=True, normalize_embeddings=True)
                scores = util.cos_sim(query_emb, KB_EMB)[0]
                best_idx = int(scores.argmax())
                best_score = float(scores[best_idx])

                if best_score >= HIGH_CONF:
                    ans = ANSWERS[best_idx]
                elif best_score <= LOW_CONF:
                    if fr and f_score >= (FUZZY_OK - 0.04):
                        ans = ANSWERS[f_idx]
                    else:
                        ans = gen_fallback(user_q_for_qa, allow_clarify=True)
                else:
                    # Gray zone → refine closest FAQ with generator
                    base = ANSWERS[best_idx].strip()
                    ans = gen_fallback(
                        f"Improve and condense this answer for the question '{user_q_for_qa}'. "
                        f"Keep it accurate and under 80 words:\n\n{base}"
                    )
                    if not ans:
                        ans = base
    
    # 5. Handle Echo/Meta-Question Failure (FIX: Prevent echoing)
    norm_q_qa = _normalize(user_q_for_qa) # English version
    norm_ans = _normalize(ans)            # English version

    # Generic request check based on English translation
    # Added "i want help" and "nataka unisaidie" normalized to English as triggers
    is_generic_request = any(phrase in norm_q_qa for phrase in ["i want you to help me", "i want help", "help me", "tell me something", "nataka unisaidie"])
    
    # Echo check: if the answer is >90% similar to the question AND it's a generic request or very short
    is_echo_or_failed_answer = fuzz.ratio(norm_ans, norm_q_qa) > 90 or len(ans) < 20 # Check for repeating the question or a near-empty answer

    if is_generic_request and is_echo_or_failed_answer:
        # Provide a corrective response (in English for final translation later)
        ans = "I'd be happy to! To give you the best information, please ask me a specific question about your menstrual cycle, cramps, PMS, or hygiene."

    # 6. Add Safety & Final Translation
    # The answer (ans) is now either the successful QA result OR the English corrective message.
    
    # Add safety warning (in English first)
    final_ans_en = add_safety(ans)
    
    # Translate the entire final answer back to original language if needed
    if original_lang == "sw":
        try:
            translation = TRANSLATOR.translate(final_ans_en, src='en', dest='sw')
            return translation.text
        except Exception as e:
            print(f"[WARN] English to Swahili final translation failed: {e}. Returning English answer.")
            return final_ans_en # Return English if translation fails

    # Return the English answer if the original query was English
    return final_ans_en


#
# FLASK APP & DATABASE

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# DB config
app.config['SQLALCHEMY_DATABASE_URI'] = "sqlite:///menstrual_bot.db"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Session(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    ended_at = db.Column(db.DateTime, nullable=True)

    user = db.relationship("User", backref="sessions")

class Query(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("session.id"), nullable=False)
    user_input = db.Column(db.Text, nullable=False)
    bot_response = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

    session = db.relationship("Session", backref="queries")


# ROUTES


@app.get("/")
def home():
    return render_template("index.html")

@app.get("/login")
def login_page():
    return render_template("login.html")

@app.get("/register")
def register_page():
    return render_template("register.html")

@app.get("/chat")
def chat_page():
    return render_template("chat.html")

@app.get("/logout")
def logout_page():
    return render_template("index.html", message="You have been logged out 🌸")

@app.get("/health")
def health():
    return jsonify(status="ok", retriever=RETRIEVER_READY)

@app.post("/register")
def register():
    data = request.get_json(force=True, silent=True) or {}
    username = (data.get("username") or "").strip()
    email = (data.get("email") or "").strip()
    password = data.get("password") or ""

    if not username or not email or not password:
        return jsonify(error="Missing fields"), 400

    if User.query.filter((User.username == username) | (User.email == email)).first():
        return jsonify(error="User already exists"), 400

    user = User(username=username, email=email)
    user.set_password(password)
    db.session.add(user)
    db.session.commit()
    return jsonify(message="User registered successfully"), 201

@app.post("/login")
def login():
    data = request.get_json(force=True, silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    user = User.query.filter_by(username=username).first()
    if user and user.check_password(password):
        session = Session(user_id=user.id)
        db.session.add(session)
        db.session.commit()
        return jsonify(message="Login successful", session_id=session.id), 200

    return jsonify(error="Invalid username or password"), 401

@app.post("/chat")
def chat():
    data = request.get_json(force=True, silent=True) or {}
    session_id = data.get("session_id")
    user_msg = (data.get("message") or "").strip()

    if not session_id or not user_msg:
        return jsonify(error="Missing session_id or message"), 400

    bot_reply = get_answer(user_msg)

    q = Query(session_id=session_id, user_input=user_msg, bot_response=bot_reply)
    db.session.add(q)
    db.session.commit()

    return jsonify(reply=bot_reply, query_id=q.id), 200


# ENTRY POINT

if __name__ == "__main__":
    # Load retriever if CSV present; otherwise FLAN-only.
    load_retriever()

    # Ensure tables exist on first run.
    with app.app_context():
        db.create_all()

    app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)