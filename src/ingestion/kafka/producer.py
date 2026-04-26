"""Stream transactions from creditcard.csv into a Kafka topic."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

from kafka import KafkaProducer

LOG = logging.getLogger("kafka.producer")

DEFAULT_CSV = Path(__file__).resolve().parents[3] / "data" / "raw" / "creditcard.csv"
TOPIC = "transactions"


def build_producer(bootstrap_servers: str) -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers.split(","),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        linger_ms=10,
        acks="all",
    )


def stream(csv_path: Path, bootstrap_servers: str, topic: str, rate: float, limit: int | None) -> None:
    producer = build_producer(bootstrap_servers)
    delay = 1.0 / rate if rate > 0 else 0.0
    sent = 0

    with csv_path.open("r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            record = {k: float(v) for k, v in row.items() if k != "Class"}
            record["_label"] = int(float(row.get("Class", 0)))
            producer.send(topic, value=record)
            sent += 1
            if sent % 1000 == 0:
                LOG.info("sent %d transactions", sent)
            if limit and sent >= limit:
                break
            if delay:
                time.sleep(delay)

    producer.flush()
    producer.close()
    LOG.info("done; total sent=%d", sent)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument("--topic", default=TOPIC)
    parser.add_argument("--rate", type=float, default=10.0, help="messages per second (0 = no throttle)")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    stream(args.csv, args.bootstrap_servers, args.topic, args.rate, args.limit)


if __name__ == "__main__":
    main()
