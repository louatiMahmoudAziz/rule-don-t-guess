#!/usr/bin/env python3
"""Record the current harness fingerprint in HARNESS_FROZEN.json. After this, compare.py refuses
to run if any harness file changes (unless --allow-unfrozen is passed and the reason documented)."""
import importlib.util, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare", ROOT / "scripts" / "compare.py")
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
hv = c.harness_version()
(ROOT / "HARNESS_FROZEN.json").write_text(json.dumps({"harness_version": hv, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                     "files": c.HARNESS_FILES, "note": " ".join(sys.argv[1:])}, indent=1))
print("frozen harness version", hv)
