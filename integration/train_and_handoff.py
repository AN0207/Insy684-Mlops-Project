"""Run the existing training flow and publish only the verified version."""
import re
import subprocess
from pathlib import Path

handoff = Path("/handoff/model-version")
handoff.unlink(missing_ok=True)
version = None
with subprocess.Popen(
    ["python", "hotel_training_flow.py"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
) as process:
    for line in process.stdout:
        print(line, end="", flush=True)
        match = re.search(r"Verified registered model: models:/hotel-cancellation/(\d+)", line)
        if match:
            version = match.group(1)
    if process.wait() != 0 or not version:
        raise SystemExit("Training failed or did not verify a model version.")
handoff.write_text(version + "\n")
