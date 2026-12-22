"""Use the frozen E1 classifier and validate every MAP and verification output."""

from e1 import inference
from e3.calls import emit
from oolong_pairs.records import FAIL


def classify(chat, records, batch, stage):
    settings = inference.Settings(model=chat.cfg.root, disable_thinking=True)
    expected = [r.idx for r in records]
    if any(getattr(r, "gold", None) is not None for r in records):
        raise ValueError("Labels cannot enter inference")
    for attempt in range(3):
        body = inference.request_body(settings, records, chat.cfg.seed, batch, attempt)
        emit(
            chat.trace, "classification", stage=stage, ids=expected, batch=batch, validation_try=attempt
        )
        msg = chat.turn_request(
            stage,
            body["messages"],
            seed=body["seed"],
            max_tokens=body["max_tokens"],
            response_format=body["response_format"],
        )
        try:
            rows = inference.parse_reply(msg["content"], records)
            break
        except (TypeError, ValueError, KeyError, OverflowError, RecursionError) as exc:
            emit(chat.trace, "invalid_labels", error=str(exc), batch=batch, stage=stage)
    else:
        rows = [dict(idx=i, label=FAIL, confidence=0.0) for i in expected]
    emit(chat.trace, "labels", stage=stage, batch=batch, rows=rows)
    return rows


def map_labels(chat, records):
    chunks = [records[i : i + inference.BATCH] for i in range(0, len(records), inference.BATCH)]
    emit(chat.trace, "split", chunks=[[r.idx for r in chunk] for chunk in chunks])
    rows = [row for i, chunk in enumerate(chunks) for row in classify(chat, chunk, i, "map")]
    if [r["idx"] for r in rows] != list(range(len(records))):
        raise ValueError("Incomplete or reordered MAP")
    emit(chat.trace, "parse", records=len(rows), failed=sum(r["label"] == FAIL for r in rows))
    return rows
