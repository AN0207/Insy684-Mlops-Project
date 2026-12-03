"""Traffic simulator: send unseen bookings to the hotel API, then record outcomes.

Each booking is scored by POST /predict. When the call succeeds, the simulator
stores the booking's known outcome in hotel_prediction_logs.true_label, matched
by the returned request_id, as described in docs/model-api.md. The outcome is
never sent to the API.

Settings come from environment variables (or the matching command-line flags):

    API_URL               http://api:8000
    DATABASE_URL          PostgreSQL URL shared with the API
    TRAFFIC_MODE          normal (default) or drift
    REQUESTS_PER_SECOND   5
    INVALID_RATE          0.02, share of deliberately broken bookings
    MAX_REQUESTS          0 means run until stopped
"""

import argparse
import json
import logging
import os
import time
import urllib.error
import urllib.request

import numpy as np
from sqlalchemy import text

from monitoring.data import (
    drift_weights,
    invalid_request,
    load_unseen_pools,
    sample_drifted,
    sample_normal,
    to_request,
)
from monitoring.storage import TrafficEvent, engine_from_env

logger = logging.getLogger("traffic")
MODES = ("normal", "drift")


def post_json(url: str, body: dict, timeout: float = 10.0) -> tuple[int, dict]:
    """POST a JSON body and return (status code, parsed response)."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        try:
            payload = json.loads(error.read() or b"{}")
        except ValueError:
            payload = {}
        return error.code, payload


def wait_for_api(api_url: str, attempts: int = 60) -> None:
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(f"{api_url}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise SystemExit(f"API at {api_url} is not healthy.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--mode", choices=MODES, default=os.getenv("TRAFFIC_MODE", "normal"))
    parser.add_argument(
        "--rate", type=float, default=float(os.getenv("REQUESTS_PER_SECOND", "5"))
    )
    parser.add_argument(
        "--invalid-rate", type=float, default=float(os.getenv("INVALID_RATE", "0.02"))
    )
    parser.add_argument(
        "--max-requests", type=int, default=int(os.getenv("MAX_REQUESTS", "0"))
    )
    parser.add_argument("--seed", type=int, default=int(os.getenv("TRAFFIC_SEED", "7")))
    args = parser.parse_args(argv)
    if args.rate <= 0:
        parser.error("--rate must be positive")
    if not 0 <= args.invalid_rate < 1:
        parser.error("--invalid-rate must be between 0 and 1")
    return args


def run(args) -> dict:
    api_url = args.api_url.rstrip("/")
    _, pool = load_unseen_pools()
    weights = drift_weights(pool)
    rng = np.random.default_rng(args.seed)
    engine = engine_from_env()
    wait_for_api(api_url)

    with engine.begin() as connection:
        connection.execute(
            TrafficEvent.__table__.insert().values(
                mode=args.mode, requests_per_second=args.rate
            )
        )
    logger.info(
        "Sending %s traffic to %s at %.1f requests/s (%d unseen bookings available).",
        args.mode, api_url, args.rate, len(pool),
    )

    counts = {"sent": 0, "ok": 0, "rejected": 0, "failed": 0}
    interval = 1.0 / args.rate
    next_send = time.monotonic()
    while not args.max_requests or counts["sent"] < args.max_requests:
        row = sample_drifted(pool, rng, weights) if args.mode == "drift" else sample_normal(pool, rng)
        broken = rng.random() < args.invalid_rate
        body = invalid_request(row, rng) if broken else to_request(row)
        try:
            status, payload = post_json(f"{api_url}/predict", body)
        except OSError as error:
            status, payload = 0, {"detail": str(error)}
        counts["sent"] += 1

        if status == 200:
            counts["ok"] += 1
            # The real outcome arrives separately from the prediction request.
            with engine.begin() as connection:
                connection.execute(
                    text(
                        "UPDATE hotel_prediction_logs SET true_label = :label "
                        "WHERE request_id = :request_id"
                    ),
                    {"label": int(row["is_canceled"]), "request_id": payload["request_id"]},
                )
        elif status == 422:
            counts["rejected"] += 1
        else:
            counts["failed"] += 1
            logger.warning("Request failed with status %s: %s", status, payload.get("detail"))

        if counts["sent"] % 100 == 0:
            logger.info("%s mode: %s", args.mode, counts)

        next_send += interval
        time.sleep(max(0.0, next_send - time.monotonic()))

    logger.info("Finished %s traffic: %s", args.mode, counts)
    return counts


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(parse_args(argv))


if __name__ == "__main__":
    main()
