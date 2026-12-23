# E3 on two Clipper nodes

[The alternate launcher](../slurm/e3-two-node.slurm) requests two `short-gpu`
nodes for four hours and one H100 NVL, eight CPUs and 96 GiB per node. It uses
one [Slurm step](https://slurm.schedmd.com/srun.html) with one task per node.
The supervisors validate the actual node assignment, task rank and visible GPU.
Both nodes may legitimately call their only visible device `0`.

| Slurm allocation order | Processes | Network |
| --- | --- | --- |
| First, rank 0 | Qwen3-32B, E3 controller, isolated REPL, TLS client | Two loopback ports for root and recursive requests |
| Second, rank 1 | Qwen3-4B, TLS server | One loopback model port and one authenticated TLS listener on the allocated node's IPv4 address |

The [original single-node launcher](../slurm/e3.slurm) remains available. The
two-node supervisor starts the same `python -m e3` runner with its original
condition presets, prompts, queries 2, 7, 12 and 19, seed stream, token and cost
limits, request deadlines, scoring and audit journals. No model requests are
added by the transport. The four-hour Slurm wall limit includes startup, all
queries and scoring. A slower link can affect latency and timeouts, especially for
`pilot`. Identify topology when comparing timings. An interrupted job is incomplete.

## Run the connectivity check first

Use the [E3 setup](E3.md) for the pinned inputs, local model snapshots, project
`.venv` with vLLM 0.24.0 and `.venv-e3` with `rlms==0.1.3`. Both nodes need the
same checkout and shared logs directory, Python 3.11 or newer with TLS 1.3, and
the `openssl` executable. The first node must reach a dynamically allocated TCP
port on the second. The check uses an actual two-node allocation. It makes
no inference calls and starts no vLLM servers.

~~~bash
cd /mnt/projects/mansours_project/rule_dont_guess/code
sbatch --time=00:10:00 slurm/e3-two-node.slurm relaxed --preflight
~~~

Look for `Bidirectional TLS and E3 preflight passed` and a successful Slurm exit in
`slurm-e3-pair-JOBID.out` and Slurm accounting. The check covers placement,
file visibility, both vLLM versions, the mutual TLS handshake and round trip,
the E3 data checks and the real non-root sandbox probe. It cannot verify model
loading, GPU capacity or the nodes assigned to a later job. Every live job repeats
the check before loading either model.

Submit one condition per allocation. These are alternatives.

~~~bash
sbatch slurm/e3-two-node.slurm pilot
sbatch slurm/e3-two-node.slurm relaxed
sbatch slurm/e3-two-node.slurm paper-adapted
~~~

The default condition is `relaxed`. The model names are fixed. The E3 path variables,
`E3_CONTEXT_LIMIT`, `E3_STARTUP_SECONDS` and numeric E3 limit and seed overrides
are available for explicitly labeled diagnostics. The launcher selects ports.
Keep default values for the planned comparison. Output defaults to
`../experiments/e3-two-node-CONDITION-JOBID`. Supply a fresh `E3_OUT` if needed.

## Authentication and lifecycle

Both vLLM instances bind only to `127.0.0.1`. Each supervisor generates a short-lived
certificate and private key in a node-local temporary directory and removes the
files immediately after loading them. Only public certificates and endpoint
information are exchanged through a fresh, owner-only shared log directory.
The shared filesystem and the job's Unix account are the trust boundary.
[Python TLS contexts](https://docs.python.org/3/library/ssl.html#ssl.CERT_REQUIRED)
require the peer certificates, use only these job-specific trust anchors, and
check the server identity. A random job bearer key is sent over the authenticated
control channel and provided only to the relevant children through their environment.
The isolated REPL retains its original empty credential environment, closed
descriptors, resource limits and syscall restrictions.

The controller connects to its original two loopback endpoints. The recursive
relay accepts the E3 chat and health request paths with the matching bearer key.
It forwards bytes without changing responses or retrying requests. TLS failures
close the connection. There is no plaintext inter-node fallback.

Both supervisors verify that an invalid token is rejected, `/health` responds,
and authenticated `/v1/models` includes the intended model. The controller node
also checks the recursive endpoint through the tunnel. During inference the
watchdog checks both services every 30 seconds. Three successive availability
failures abort the run. Wrong identities, authentication errors or server exits
fail immediately. Checks use no chat completions and incur no inference charges.
Server startup defaults to 1,200 seconds per node.

On normal completion, cancellation, failure or Slurm's advance TERM signal,
supervisors close sockets and terminate their child process groups. Groups still
present after ten seconds receive KILL. Slurm's `--kill-on-bad-exit=1` stops the
other rank if one fails. A nonzero E3 exit remains a failed job. Check the
summary for query-level limits and failures. Keep partial traces for auditing.

## Evidence

The private `../logs/e3-two-node-JOBID-*` directory retains the deployment
description and separate server logs for live jobs. The experiment directory
also contains `deployment.json` with both nodes, roles, models, visible devices,
ports, versions, transport type, condition, job ID, launcher source hashes and
the SHA-256 of the original `protocol.json`. Keep these files together.
The existing E3 protocol, query JSONL format and summary stay unchanged.

~~~bash
../.venv-e3/bin/python -m e3.audit ../experiments/e3-two-node-relaxed-JOBID
~~~

For offline validation, `python -m pytest -q tests/test_e3_cluster.py` uses real
TLS over loopback with disposable mock HTTP servers. Hardware, Slurm placement,
cluster routing and GPU memory still require a live Clipper run.
