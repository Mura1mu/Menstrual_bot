# test_binti_debug.py
import time, kagglehub, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

print("[1] start", flush=True)
PATH = kagglehub.model_download("adi2606/menstrual-health-awareness-chatbot/transformers/v1")
print("[2] path:", PATH, flush=True)

tok = AutoTokenizer.from_pretrained(PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(PATH, torch_dtype="auto")
model.eval()
print("[3] loaded", flush=True)

SYSTEM = ("You are AskBinti, a clear, friendly menstrual health assistant. "
          "You are NOT a doctor. Provide concise, safe, practical guidance.")

q = "What causes menstrual cramps and when should I worry?"
prompt = (f"{SYSTEM}\n\n"
          f"Task: Answer the user’s question in under 90 words. "
          f"Be specific and practical. Avoid repeating the question.\n\n"
          f"Question: {q}\n\nAnswer:")

print("[4] generating...", flush=True)
inp = tok(prompt, return_tensors="pt")
t0 = time.time()
out = model.generate(
    **inp,
    max_new_tokens=80,      # keep small on CPU
    num_beams=1,            # fastest
    do_sample=False,        # deterministic
    no_repeat_ngram_size=3,
    repetition_penalty=1.2,
    early_stopping=True
)
t1 = time.time()
print(f"[5] done in {t1-t0:.2f}s", flush=True)

raw = tok.decode(out[0], skip_special_tokens=True)
print("[6] RAW:", raw[:400], flush=True)
final = raw.split("Answer:", 1)[-1].strip() if "Answer:" in raw else raw.strip()
print("[7] FINAL:", final[:400], flush=True)
