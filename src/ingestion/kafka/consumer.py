"""Consume transactions from Kafka and call the FastAPI /predict endpoint."""
from __future__ import annotations

import argparse
import json
import logging

import requests
from kafka import KafkaConsumer

LOG = logging.getLogger("kafka.consumer")
TOPIC = "transactions"

FEATURE_KEYS = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]


def build_consumer(bootstrap_servers: str, topic: str, group_id: str) -> KafkaConsumer:
    return KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers.split(","),
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        group_id=group_id,
        auto_offset_reset="earliest",
        enable_auto_commit=True,
    )


def run(bootstrap_servers: str, topic: str, group_id: str, api_url: str, timeout: float) -> None:
    consumer = build_consumer(bootstrap_servers, topic, group_id)
    session = requests.Session()
    processed = 0
    flagged = 0

    LOG.info("consuming topic=%s -> %s", topic, api_url)
    for msg in consumer:
        record = msg.value
        payload = {k: record[k] for k in FEATURE_KEYS if k in record}
        try:
            resp = session.post(api_url, json=payload, timeout=timeout)
            resp.raise_for_status()
            result = resp.json()
        except requests.RequestException as exc:
            LOG.warning("predict failed offset=%s: %s", msg.offset, exc)
            continue

        processed += 1
        if result.get("prediction") == 1:
            flagged += 1
            LOG.warning(
                "FRAUD offset=%s prob=%.4f label=%s",
                msg.offset, result.get("fraud_probability", 0.0), record.get("_label"),
            )
        if processed % 500 == 0:
            LOG.info("processed=%d flagged=%d", processed, flagged)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument("--topic", default=TOPIC)
    parser.add_argument("--group-id", default="fraud-scoring")
    parser.add_argument("--api-url", default="http://localhost:8000/predict")
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(args.bootstrap_servers, args.topic, args.group_id, args.api_url, args.timeout)


if __name__ == "__main__":
    main()
