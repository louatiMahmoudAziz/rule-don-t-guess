#!/usr/bin/env python3
"""Classify every record of each context with one model; cache labels + confidence + usage.
NOT YET RUN AGAINST A LIVE API. Run the smoke test first and read its output.

    $env:GEMINI_API_KEY = "..."                                  (Google AI Studio key; default provider, native REST API)
    python scripts/classify.py --list-models                     (exact model ids available to the key)
    python scripts/classify.py --data data --model <cheap-id>  --tag cheap  --smoke 20
    python scripts/classify.py --data data --model <strong-id> --tag strong --smoke 20
    python scripts/classify.py --data data --model <cheap-id>  --tag cheap  --lens 1024 2048 ... 131072
    python scripts/classify.py --data data --model <strong-id> --tag strong --lens 1024 2048 ... 131072
Use --provider openai (with OPENAI_API_KEY) to run OpenAI models instead.

Both models get the same prompt, the same JSON schema and the same fixed batch size.
The model sees question text only (no user, no date, no gold label).
Writes labels/<tag>_<len>.jsonl, one row per record; resumable. Transient API errors are retried
with exponential backoff; if they persist the run stops without writing the failed batch.
Token usage and latency are summed over every attempt of a batch (backoff waits excluded) and
keyed by a call_id that is unique across resumed runs. A record with no schema-valid reply is
written with label null (explicit failure), never with a substitute category. The API-reported model
snapshot is logged per row so the run can be pinned. --smoke N classifies the first N records
of the shortest context, prints them, and writes nothing.
"""
import argparse, json, re, sys, time, uuid
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oolong_pairs import data, records
from oolong_pairs.retry import with_retry, TransientRetriesExhausted

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {
    "type": "array", "items": {"type": "object", "additionalProperties": False,
                               "required": ["id", "label", "confidence"], "properties": {
        "id": {"type": "integer"},
        "label": {"type": "string", "enum": ["DESC", "ENTY", "HUM", "NUM", "LOC", "ABBR"]},
        "confidence": {"type": "number"}}}}}}

PROMPT = """Classify each question by the type of answer it asks for. Use exactly one of:
DESC (description and abstract concept), ENTY (entity), HUM (human being), NUM (numeric value), LOC (location), ABBR (abbreviation).
Return JSON: {{"items": [{{"id": <id>, "label": "<DESC|ENTY|HUM|NUM|LOC|ABBR>", "confidence": <number 0-1: probability your label is correct>}}]}}
with one item per question, in order.

Questions:
{items}"""


def call(provider, model, prompt, max_tokens, effort=None):
    """Returns (text, input tokens, output tokens, seconds, API-reported model id)."""
    t = time.time()
    if provider == "anthropic":
        import anthropic
        r = anthropic.Anthropic().messages.create(model=model, max_tokens=max_tokens,
                                                  messages=[{"role": "user", "content": prompt}])
        return r.content[0].text, r.usage.input_tokens, r.usage.output_tokens, time.time() - t, r.model
    if provider == "gemini":
        return gemini_call(model, prompt, effort, t)
    from openai import OpenAI
    kw = {"reasoning_effort": effort} if effort else {}
    # Sampling parameters are left at provider defaults (some reasoning models reject temperature).
    r = OpenAI().chat.completions.create(
        model=model, max_completion_tokens=max_tokens, messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_schema", "json_schema": {"name": "labels", "strict": True, "schema": SCHEMA}}, **kw)
    return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens, time.time() - t, r.model


# ---- Google AI Studio: native REST API (no SDK), so errors show Google's own message ----------
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_SCHEMA = {"type": "OBJECT", "required": ["items"], "properties": {"items": {
    "type": "ARRAY", "items": {"type": "OBJECT", "required": ["id", "label", "confidence"], "properties": {
        "id": {"type": "INTEGER"},
        "label": {"type": "STRING", "enum": ["DESC", "ENTY", "HUM", "NUM", "LOC", "ABBR"]},
        "confidence": {"type": "NUMBER"}}}}}}


class ApiError(Exception):
    def __init__(self, status_code, body):
        super().__init__(f"HTTP {status_code}: {body[:600]}")
        self.status_code = status_code


def gemini_key():
    import os
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY (Google AI Studio key) in this terminal first.")
    return key.strip()


def gemini_http(path, body=None):
    import urllib.request, urllib.error
    req = urllib.request.Request(f"{GEMINI_URL}/{path}", data=json.dumps(body).encode() if body is not None else None,
                                 headers={"x-goog-api-key": gemini_key(), "Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise ApiError(e.code, e.read().decode("utf-8", "replace")) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:      # network trouble: retryable
        raise ApiError(503, f"network error: {e!r}") from None


def gemini_call(model, prompt, effort, t):
    cfg = {"responseMimeType": "application/json", "responseSchema": GEMINI_SCHEMA}
    if effort:
        cfg["thinkingConfig"] = {"thinkingLevel": effort}
    r = gemini_http(f"models/{model}:generateContent",
                    {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": cfg})
    cands = r.get("candidates") or [{}]
    text = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []) if not p.get("thought"))
    u = r.get("usageMetadata", {})
    # thinking tokens are billed as output, so they are counted as output here
    return (text, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
            time.time() - t, r.get("modelVersion", model))


def gemini_models():
    out, token = [], ""
    while True:
        r = gemini_http("models?pageSize=1000" + (f"&pageToken={token}" if token else ""))
        out += [m["name"].split("/", 1)[-1] for m in r.get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])]
        token = r.get("nextPageToken", "")
        if not token:
            return sorted(out)


def parse(text, chunk):
    obj = json.loads(re.search(r"[\[{].*[\]}]", text, re.S).group(0))
    arr = obj["items"] if isinstance(obj, dict) else obj
    got = {int(o["id"]): o for o in arr}
    rows = []
    for r in chunk:
        c = float(got[r.idx]["confidence"])
        if not 0.0 <= c <= 1.0:
            raise ValueError(f"confidence out of range: {c}")
        rows.append({"idx": r.idx, "label": records.normalize_label(got[r.idx]["label"]), "confidence": c})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="labels")
    ap.add_argument("--provider", choices=["gemini", "openai", "anthropic"], default="gemini")
    ap.add_argument("--model"); ap.add_argument("--tag")
    ap.add_argument("--lens", type=int, nargs="+")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--retries", type=int, default=2, help="extra attempts when the reply fails schema validation")
    ap.add_argument("--api-retries", type=int, default=6,
                    help="retries with exponential backoff for transient API errors (rate limit, timeout, 5xx)")
    ap.add_argument("--max-out-per-record", type=int, default=60,
                    help="output-token allowance per record; raise it if a reasoning model truncates")
    ap.add_argument("--reasoning-effort", default=None, help="passed through to the API if set; use the same value for both models")
    ap.add_argument("--smoke", type=int, default=0, help="classify the first N records of the shortest context and print them")
    ap.add_argument("--list-models", action="store_true", help="print the model ids this key can use, then exit (gemini/openai)")
    a = ap.parse_args()
    if a.list_models:
        if a.provider == "gemini":
            ids = gemini_models()
        else:
            from openai import OpenAI
            ids = sorted(x.id for x in OpenAI().models.list())
        print("\n".join(ids)); print(f"\n{len(ids)} models usable with this key")
        return
    if not a.model or not a.tag:
        ap.error("--model and --tag are required")
    if a.smoke:
        n = data.available_lengths(Path(a.data))[0]
        chunk = records.parse_context(data.load_context(Path(a.data), n)["text"])[:a.smoke]
        prompt = PROMPT.format(items="\n".join(f"{r.idx}: {r.text}" for r in chunk))
        try:
            (text, tin, tout, lat, mid), _ = with_retry(
                lambda: call(a.provider, a.model, prompt, a.max_out_per_record * len(chunk) + 200, a.reasoning_effort), a.api_retries)
        except ApiError as e:
            sys.exit(f"SMOKE FAILED for model {a.model!r}: {e}\n"
                     "If this says the model was not found, run: python scripts/classify.py --list-models")
        try:
            rows = parse(text, chunk)                  # raises on any schema problem
        except Exception as e:
            sys.exit(f"SMOKE FAILED: the reply did not match the schema ({e!r}).\nRaw reply:\n{text[:1500]}")
        for r, row in zip(chunk, rows):
            print(f"{row['label']:<5} {row['confidence']:.2f}  {r.text[:90]}")
        confs = sorted(row["confidence"] for row in rows)
        print(f"\nSMOKE OK: model={mid} records={len(rows)} in_tok={tin} out_tok={tout} latency={lat:.1f}s")
        print(f"confidence min/median/max = {confs[0]:.2f}/{confs[len(confs)//2]:.2f}/{confs[-1]:.2f}; "
              f"distinct values = {len(set(confs))}  (if nearly constant, self-reported confidence is uninformative)")
        return
    if not a.lens:
        ap.error("--lens is required unless --smoke is used")
    out = Path(a.out); out.mkdir(exist_ok=True)
    for n in a.lens:
        recs = records.parse_context(data.load_context(Path(a.data), n)["text"])   # unlabeled column only
        path = out / f"{a.tag}_{n}.jsonl"
        done = {json.loads(l)["idx"] for l in path.open()} if path.exists() else set()
        todo = [r for r in recs if r.idx not in done]
        run_id = uuid.uuid4().hex[:12]                 # unique per invocation, so resumed runs never collide
        with path.open("a") as f:
            for b in range(0, len(todo), a.batch):
                chunk = todo[b:b + a.batch]
                prompt = PROMPT.format(items="\n".join(f"{r.idx}: {r.text}" for r in chunk))
                api_retries, tin, tout, lat = 0, 0, 0, 0.0   # usage is summed over ALL attempts of this batch
                for attempt in range(a.retries + 1):
                    try:
                        (text, tin_, tout_, lat_, mid), k = with_retry(
                            lambda: call(a.provider, a.model, prompt,
                                         a.max_out_per_record * len(chunk) + 200, a.reasoning_effort), a.api_retries)
                    except TransientRetriesExhausted as e:
                        # An outage is not a model error: write nothing for this batch and stop.
                        sys.exit(f"len={n}: stopped with {len(todo) - b} records left: {e}\n"
                                 f"Completed batches are saved in {path}; rerun the same command to resume.")
                    api_retries += k; tin += tin_; tout += tout_; lat += lat_
                    try:
                        rows = parse(text, chunk)
                        break
                    except Exception as e:                      # schema failure: retry, then record it
                        rows = None; err = repr(e)
                if rows is None:
                    rows = [{"idx": r.idx, "label": None, "confidence": 0.0, "error": err} for r in chunk]
                for row in rows:
                    row.update(model=a.model, model_reported=mid, call_id=f"{run_id}-{b // a.batch}", batch_in_tok=tin, batch_out_tok=tout,
                               batch_latency_s=round(lat, 3), batch_size=len(chunk), attempts=attempt + 1,
                               api_retries=api_retries)
                    f.write(json.dumps(row) + "\n")
                f.flush()
        print(f"len={n}: wrote {path}")


if __name__ == "__main__":
    main()
