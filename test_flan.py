# test_flan.py - smoke test for FLAN-T5
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL = "google/flan-t5-base"
tok = AutoTokenizer.from_pretrained(MODEL)
mdl = AutoModelForSeq2SeqLM.from_pretrained(MODEL)
mdl.eval()

SYSTEM = ("You are AskBinti, a clear, friendly menstrual health assistant. "
          "You are NOT a doctor. Be concise, practical, and safe.")

def ask(q: str) -> str:
    prompt = (f"{SYSTEM}\n\n"
              "Answer the question in 80–110 words. Use plain language. "
              "Include when to seek medical care if relevant.\n"
              f"Question: {q}\nAnswer:")
    inp = tok(prompt, return_tensors="pt")
    out = mdl.generate(**inp, max_new_tokens=120, num_beams=4, no_repeat_ngram_size=3)
    txt = tok.decode(out[0], skip_special_tokens=True).strip()
    return txt.split("Answer:",1)[-1].strip() if "Answer:" in txt else txt

print(ask("What causes menstrual cramps and when should I worry?"))
