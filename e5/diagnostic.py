"""Run one CodeAct trajectory in a fresh, explicitly marked diagnostic directory."""

from dataclasses import replace
from pathlib import Path

from baselines import runner as base
from baselines.evidence import sha
from e0.protocol import write_new
from e1 import benchmark
from e3.__main__ import score
from e3.calls import accounting
from e6 import panel, runner


def specification(protocol, query_id, repetition=None):
    """Resolve the selected query and repetition within the original protocol."""
    if protocol["variant"] != "codeact" or protocol["experiment"] not in ("E5", "E6", "E7"):
        raise ValueError("Diagnostics require CodeAct in E5, E6 or E7")
    if query_id not in protocol["queries"]:
        raise ValueError("Diagnostic query is outside the experiment's query set")
    schedule = protocol.get("schedule", [dict(repetition=1, seed=protocol["settings"]["seed"])])
    if repetition is None:
        repetition = schedule[0]["repetition"]
    for spec in schedule:
        if spec["repetition"] == repetition:
            return dict(query_id=query_id, **spec)
    raise ValueError("Diagnostic repetition is outside the experiment's schedule")


def experiment(name, cfg, data, out, *, query_id, repetition=None, check=False):
    """Use the ordinary CodeAct path and score only the selected trajectory."""
    if name == "E5":
        protocol = base.protocol(name, "codeact", cfg)
        context, rows, questions = base.inputs(data)
    elif name in ("E6", "E7"):
        protocol = runner.metadata(name, "codeact", cfg)
        context, rows, questions = panel.inputs(data, name)
    else:
        raise ValueError("Diagnostics require E5, E6 or E7")
    diagnostic = specification(protocol, query_id, repetition)
    protocol["diagnostic"] = diagnostic
    settings = replace(cfg, seed=diagnostic["seed"])

    def references():
        return panel.references(data)[1] if name == "E6" else benchmark.references(data)[3]

    if check:
        references()
        if out is not None and Path(out).exists():
            raise FileExistsError(f"Diagnostic output already exists: {out}")
        return
    if out is None:
        raise ValueError("Supply a fresh diagnostic output directory")
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_new(out / "protocol.json", protocol)
    trace_path = out / f"q{query_id:02d}.jsonl"
    with trace_path.open("x", encoding="utf8") as trace:
        result, calls = base.run_query(
            settings, "codeact", query_id, context, rows, questions[query_id], trace
        )
    pairs = score(result, references()[query_id])
    usage = accounting(calls)
    report = dict(
        experiment=name,
        variant="codeact",
        diagnostic=diagnostic,
        queries=[dict(query_id=query_id, **result, pairs=pairs)],
        usage=usage,
        shared_usage=accounting([]),
        new_usage=usage,
        mean_f1=pairs["f1"],
        failures=int(result["status"] in ("failed", "limit")),
        traces={trace_path.name: sha(trace_path)},
    )
    write_new(out / "summary.json", report)
    print(
        f"{name} CodeAct diagnostic seed={settings.seed} query={query_id} "
        f"{result['status']}, {len(calls)} attempts",
        flush=True,
    )
    return report
