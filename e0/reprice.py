"""Read completed E1 batch traces without loading models, benchmark data or E1 code."""

from __future__ import annotations

from pathlib import Path

from inference_cost import PRICING_VERSION, CostModel, summarize

from .protocol import MODELS, digest, load, propose, write_new


def _name(value):
    if not isinstance(value, str):
        return None
    basename = value.replace("\\", "/").rstrip("/").split("/")[-1]
    return next((m for m in MODELS if m.casefold() == basename.casefold()), None)


def _rate(protocol, report, explicit):
    proposed = report.get("proposed_coefficients") if report is not None else None
    if report is not None and (
        report.get("experiment") != "E0"
        or report.get("status") != "review_required"
        or not proposed
        or proposed != propose(report["fits"])
    ):
        raise ValueError("Expected a complete E0 proposal with no blocking fit flags")
    names = {
        _name(protocol["settings"]["model"]),
        _name(protocol.get("cost_accounting", {}).get("model")),
        _name(protocol.get("server", {}).get("E1_MODEL_SOURCE")),
        explicit,
    } - {None}
    if not names:
        raise ValueError("Opaque E1 alias. Supply --model")
    if len(names) != 1 or not names.issubset(MODELS):
        raise ValueError("Conflicting E1 model identities")
    model = names.pop()
    if report is None:
        return CostModel.resolve(model)
    rates = CostModel(model, **proposed[model])
    if min(rates.input_coefficient, rates.output_coefficient) < 1:
        raise ValueError("Invalid E0 proposal")
    return rates


def _calls(root, manifest, rep, seed, rates):
    protocol = manifest["protocol"]
    folder = root / f"rep-{rep:02d}" / "batches"
    size, count = protocol["batch_size"], protocol["records"]
    offsets = range(0, count, size)
    if {p.name for p in folder.glob("*.json")} != {f"{n:02d}.json" for n in range(len(offsets))}:
        raise ValueError(f"Missing or unexpected batch in {folder}")
    for n, offset in enumerate(offsets):
        path = folder / f"{n:02d}.json"
        state = load(path)
        ids = list(range(offset, min(count, offset + size)))
        expected = dict(run_id=manifest["run_id"], seed=seed, batch=n, ids=ids)
        if (
            state["identity"] != expected
            or not state["attempts"]
            or [row["idx"] for row in (state["rows"] or [])] != ids
        ):
            raise ValueError(f"Incomplete or mismatched E1 checkpoint {path}")
        for number, attempt in enumerate(state["attempts"], 1):
            if (
                attempt["attempt"] != number
                or attempt["outcome"] == "in_flight"
                or attempt["request"]["model"] != protocol["settings"]["model"]
                or _name(attempt.get("reported_model")) not in (None, rates.model)
            ):
                raise ValueError(f"Inconsistent E1 attempt in {path}")
            # The raw provider counters survive even in E1 runs that predate cost accounting.
            usage = attempt.get("usage")
            if not isinstance(usage, dict):
                usage = {}
            charge = rates.account(
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                latency_seconds=attempt.get("latency_seconds"),
            )
            yield dict(batch=n, attempt=number, outcome=attempt["outcome"], **charge)


def reprice(root: Path, report_path: Path | None, out: Path, model=None):
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Write the new report outside the E1 directory")
    manifest = load(root / "protocol.json")
    protocol = manifest["protocol"]
    report = load(report_path) if report_path is not None else None
    seeds = protocol["settings"]["seeds"]
    if (
        protocol["experiment"] != "E1"
        or digest(protocol) != manifest["run_id"]
        or len(seeds) != 3
        or len(set(seeds)) != 3
        or protocol["batch_size"] != 25
        or protocol["records"] != 388
    ):
        raise ValueError("Expected an intact E1 protocol")
    rates = _rate(protocol, report, model)
    repetitions = []
    for rep, seed in enumerate(seeds, 1):
        calls = list(_calls(root, manifest, rep, seed, rates))
        repetitions.append(dict(seed=seed, attempts=calls, cost=summarize(calls)))
    result = dict(
        experiment="E1 offline repricing",
        e1_run_id=manifest["run_id"],
        pricing=PRICING_VERSION if report is None else "E0 proposal",
        e0_report_sha256=digest(report) if report is not None else None,
        model=rates.model,
        repetitions=repetitions,
        aggregate=summarize(a for rep in repetitions for a in rep["attempts"]),
    )
    write_new(out, result)
    return result
