"""Stage 5, step 0: prepare clean English sentences from OpenMed/MedDialog (CPU only).

Reads ONLY the `train` split (226,557 rows; `validation` is never touched), extracts
`patient_message` and `doctor_response`, strips web-consultation boilerplate / URLs,
splits into sentences (nltk `sent_tokenize`), keeps 4-30 word sentences, deduplicates
on normalized text and writes `data/meddialog_en_sentences.jsonl`:

    {"id": "meddialog_0000001", "row_idx": 0, "speaker": "patient", "en": "..."}

`datasets` and `nltk` (+ `punkt_tab`) are imported lazily, only on the real-run path, so
`--dry_run` works locally with the standard library only (it uses synthetic rows, a
trivial fallback splitter, asserts the invariants and writes nothing).

    python -m lsc_slt.synthetic.prepare_sentences --dry_run
    python -m lsc_slt.synthetic.prepare_sentences --max_rows 1000
    python -m lsc_slt.synthetic.prepare_sentences
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from lsc_slt.utils.paths import BASE_DIR

if TYPE_CHECKING:
    from datasets import Dataset

HF_DATASET = "OpenMed/MedDialog"
FIELDS = (("patient_message", "patient"), ("doctor_response", "doctor"))

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
MISSING_SPACE_RE = re.compile(r"([a-z0-9])([.!?])([A-Z])")
# Boilerplate words glued to the previous word without a space ("HiThank", "helpsRegards", "lifeTake Care").
# Deliberately NOT a generic camelCase split, which would break mL / IgE / HbA1c / pH.
GLUED_RE = re.compile(r"([a-z])(?=(?:Thanks?|Regards|Best|Take|Care|Hope|Wish\w*|Hello|Hi|Hallow|Dear|Welcome)\b)")
GLUED_GREETING_RE = re.compile(r"\b(hi|hello|hallow|hey)(?=thank)", re.I)  # "hithanks"
HCM_DOT_RE = re.compile(r"(?<=HCM)\.(?=[A-Za-z])")                          # "HCM.Allergy should" -> "HCM. Allergy should"
LEAD_GREETING_RE = re.compile(r"^(?:(?:hi|hello|hallow|hey|hai|dear)\b[ ,.!:-]*)+", re.I)
BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\(?\d{1,2}[.)])\s+", re.M)

# Boilerplate stripped from the raw text (greetings / openers / sign-offs).
STRIP_RES = [re.compile(p, re.I) for p in (
    r"\b(?:hi|hello|hey|dear)\s+(?:dr\.?|doctor)\b[ ,.!:-]*",
    r"\b(?:hi|hello|hey)\s*(?:there)?\s*[,!.]+(?=\s)",
    r"\bthanks?(?: you)? for (?:your|the|this) (?:query|question|consultation|post)"
    r"(?: (?:on|to|at|in|with|for|via))?(?: ?chat ?doctor| ?health ?care ?magic| ?healthcaremagic)*[ ,.!:-]*",
    r"\bwelcome to (?:health ?care ?magic|chat ?doctor)[^.!?]*[.!?]?",
    r"\bthanks?(?: you)?(?: and regards| & regards)?\s*[,.!]*\s*(?:dr\.?\s+[A-Z][\w.]*(?:\s+[A-Z][\w.]*){0,2})?\s*$",
    r"\b(?:regards|best regards|warm regards|take care|wish you (?:a )?(?:good|speedy)[\w ]*)\s*[,.!]*\s*(?:dr\.?\s+[A-Z][\w.]*(?:\s+[A-Z][\w.]*){0,2})?\s*$",
)]
# Sentences dropped entirely when they still contain these remnants.
DROP_RES = [re.compile(p, re.I) for p in (
    r"health ?care ?magic", r"chat ?doctor", r"\bhcm", r"\bwelcome to\b",
    r"\bhope (?:this|that|it|i)\b", r"^best\b", r"\bbest wishes\b", r"\bgood luck\b",
    r"\bwishing\b", r"\bi am dr\b", r"\bfeel free to (?:ask|contact)",
    r"\blet me know\b", r"\brevert back\b", r"\bregards\b", r"\btake ?care\b", r"\bwish(?:ing|es)? (?:you|your)\b",
    r"\bthank(?:s|ing| you)\b", r"\bdr\.?(?: [A-Z]\w+)?\s*$",
)]


def clean_text(text: str) -> str:
    """Remove URLs, e-mail addresses, bullets and forum boilerplate; repair missing spaces."""
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = text.replace("\r", "\n")
    text = BULLET_RE.sub("", text)
    text = MISSING_SPACE_RE.sub(r"\1\2 \3", text)
    text = re.sub(r",(?=[A-Za-z])", ", ", text)
    text = GLUED_GREETING_RE.sub(r"\1 ", text)
    text = GLUED_RE.sub(r"\1 ", text)
    text = HCM_DOT_RE.sub(". ", text)  # "Hello,I have" -> "Hello, I have" (digits untouched: 1,000)
    for rx in STRIP_RES:
        text = rx.sub(" ", text)
    text = MISSING_SPACE_RE.sub(r"\1\2 \3", text)
    return re.sub(r"\s+", " ", text).strip(" ,;:-")


def norm_key(s: str) -> str:
    """Dedup key: lowercase letters, digits and single spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s.lower())).strip()


def percentile(sorted_vals: list[int], q: float) -> int:
    """Nearest-rank percentile of a sorted list (0 if empty)."""
    if not sorted_vals:
        return 0
    return sorted_vals[min(len(sorted_vals) - 1, max(0, int(round(q / 100 * len(sorted_vals) + 0.5)) - 1))]


def regex_split(text: str) -> list[str]:
    """Stdlib fallback used ONLY by --dry_run (real runs use nltk sent_tokenize)."""
    return re.split(r"(?<=[.!?])\s+", text)


def get_nltk_splitter() -> Callable[[str], list[str]]:
    """English nltk sentence splitter; exits if nltk or punkt_tab is missing."""
    try:
        from nltk.tokenize import sent_tokenize
        sent_tokenize("Test one. Test two.")  # fails fast if punkt_tab is missing
    except (ImportError, LookupError) as e:
        raise SystemExit(f"nltk with 'punkt_tab' is required: pip install nltk && "
                         f"python -m nltk.downloader punkt_tab ({e})")
    return lambda t: sent_tokenize(t, language="english")


def load_rows(max_rows: int | None) -> Dataset:
    """The MedDialog train split (first max_rows rows)."""
    from datasets import load_dataset
    ds = load_dataset(HF_DATASET, split="train")  # never 'validation'
    if max_rows is not None:
        ds = ds.select(range(min(max_rows, len(ds))))
    print(f"Loaded {HF_DATASET} train: {len(ds):,} rows")
    return ds


def extract(rows: Iterable[dict], splitter: Callable[[str], list[str]], min_words: int,
            max_words: int) -> tuple[list[dict], Counter]:
    """rows: iterable of dicts. Returns (records, stats Counter)."""
    stats, seen, records = Counter(), set(), []
    for row_idx, row in enumerate(rows):
        stats["rows"] += 1
        for field, speaker in FIELDS:
            raw = row.get(field)
            if not raw or not str(raw).strip():
                stats["empty_field"] += 1
                continue
            for sent in splitter(clean_text(str(raw))):
                sent = LEAD_GREETING_RE.sub("", re.sub(r"\s+", " ", sent)).strip(" ,;:-")
                if not sent:
                    continue
                stats["raw_sentences"] += 1
                n_alpha = sum(c.isalpha() for c in sent)
                if n_alpha < 0.5 * len(sent.replace(" ", "")) or any(rx.search(sent) for rx in DROP_RES):
                    stats["drop_boilerplate_or_noise"] += 1
                    continue
                n = len(sent.split())
                if n < min_words:
                    stats["drop_too_short"] += 1
                    continue
                if n > max_words:
                    stats["drop_too_long"] += 1
                    continue
                key = norm_key(sent)
                if key in seen:
                    stats["drop_duplicate"] += 1
                    continue
                seen.add(key)
                records.append({"row_idx": row_idx, "speaker": speaker, "en": sent})
    for i, r in enumerate(records, 1):
        r["id"] = f"meddialog_{i:07d}"
    records = [{"id": r["id"], "row_idx": r["row_idx"], "speaker": r["speaker"], "en": r["en"]} for r in records]
    return records, stats


def report(records: list[dict], stats: Counter) -> None:
    """Print the filtering counts, length percentiles and random examples."""
    print(f"\nRows processed: {stats['rows']:,} | raw sentences: {stats['raw_sentences']:,}")
    for k in ("empty_field", "drop_boilerplate_or_noise", "drop_too_short", "drop_too_long", "drop_duplicate"):
        print(f"  {k}: {stats[k]:,}")
    print(f"Total extracted sentences: {len(records):,}")
    lens = sorted(len(r["en"].split()) for r in records)
    print("Word length p50/p90/p95: " + "/".join(str(percentile(lens, q)) for q in (50, 90, 95)))
    print("Speakers:", dict(Counter(r["speaker"] for r in records)))
    print("\n10 random samples:")
    for r in random.Random(42).sample(records, min(10, len(records))):
        print(f"  {r['id']} [{r['speaker']}, row {r['row_idx']}] {r['en']}")


DRY_ROWS = [
    {"patient_message": "Hello Doctor, I have had a headache for three days.Please advise me about the treatment. See http://example.com/x for details.",
     "doctor_response": "Thanks for your question on Health Care Magic. Take paracetamol twice a day after food. Hope this helps. Regards, Dr. Smith"},
    {"patient_message": "I have had a headache for three days.", "doctor_response": "Yes."},  # dup of row 0 + too short
    {"patient_message": "Hi doctor, my son has fever and cough since yesterday, should I give him antibiotics or just wait and watch?",
     "doctor_response": None},
    {"patient_message": "- Pain in the chest\n- Shortness of breath when I climb the stairs at home every single evening after work",
     "doctor_response": " ".join(["word"] * 40) + "."},  # too long
    {"patient_message": "Hello,I have studied your case and I think there is nerve compression. Hi,thank you for providing the brief history of you.",
     "doctor_response": "Hello,please take rest for a week."},
    {"patient_message": "HiThank you for asking HCMI have gone through your query.",
     "doctor_response": "Hallow Dear, Bedbug bite does not harm the baby in the uterus. Give 5 mL of syrup, IgE is normal.Hope this answer helpsRegardsDr."},
    {"patient_message": "HelloThanks for your query, based on the facts that you have posted it appears that you have a greenish discharge.",
     "doctor_response": "Wishing you happy and healthy lifeTake CareBest RegardsDr Deepak K KMBBS, MS, MCH"},
    {"patient_message": "Best, Dr. Viraj Shah", "doctor_response": "I am Dr. Supriya. Best wishes and good luck, Dr. Brown. I hope I was adequately able to answer your question today."},
    {"patient_message": "123 456 789 000 111.", "doctor_response": "Please get an ECG done and consult a cardiologist, e.g. in the hospital."},
]


def dry_run(min_words: int, max_words: int) -> None:
    """Run the extraction on built-in rows with the regex splitter and check the result."""
    records, stats = extract(DRY_ROWS, regex_split, min_words, max_words)
    report(records, stats)
    texts = [r["en"] for r in records]
    assert records, "dry run produced no sentences"
    assert [r["id"] for r in records] == [f"meddialog_{i:07d}" for i in range(1, len(records) + 1)]
    assert all(min_words <= len(t.split()) <= max_words for t in texts), "word bounds violated"
    assert all(r["speaker"] in ("patient", "doctor") for r in records)
    assert len({norm_key(t) for t in texts}) == len(texts), "duplicates survived"
    assert not any(re.search(r"http|www\.|health ?care ?magic|regards|hello doctor", t, re.I) for t in texts)
    assert any("headache for three days." in t for t in texts) and not any("days.Please" in t for t in texts)
    assert not any(re.match(r"(hi|hello)\b", t, re.I) or re.search(r"thank you", t, re.I) for t in texts)
    assert any(t.startswith("I have studied your case") for t in texts)
    assert any("5 mL of syrup" in t for t in texts) and any(t.startswith("Bedbug bite") for t in texts)
    assert any(t.startswith("based on the facts") for t in texts)
    assert not any(re.search(r"hcm|regards|wishing|hope|\bDr\b", t, re.I) for t in texts)
    assert not any(re.search(r"^best|i am dr|good luck|hope i", t, re.I) for t in texts)
    assert stats["drop_duplicate"] >= 1 and stats["drop_too_short"] >= 1 and stats["drop_too_long"] >= 1
    print("\nDRY RUN OK (nothing written)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--output", default=None, help="default: <base_dir>/data/meddialog_en_sentences.jsonl")
    ap.add_argument("--max_rows", type=int, default=None, help="only process the first N train rows")
    ap.add_argument("--min_words", type=int, default=4)
    ap.add_argument("--max_words", type=int, default=30)
    ap.add_argument("--dry_run", action="store_true",
                    help="synthetic rows + stdlib splitter, asserts, writes nothing (no nltk/datasets needed)")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run(args.min_words, args.max_words)

    splitter = get_nltk_splitter()
    records, stats = extract(load_rows(args.max_rows), splitter, args.min_words, args.max_words)
    out = args.output or os.path.join(args.base_dir, "data", "meddialog_en_sentences.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    report(records, stats)
    print(f"\nWrote {len(records):,} sentences -> {out}")


if __name__ == "__main__":
    main()
