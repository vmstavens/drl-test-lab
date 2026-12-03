"""Import existing JSON metrics into TensorBoard, optionally following live writes."""

import argparse
import json
import time
from pathlib import Path

from learning.supermimic.metrics import MetricsWriter


def read_complete_record(stream):
    position = stream.tell()
    line = stream.readline()
    if not line.endswith("\n"):
        stream.seek(position)
        return None
    return json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run / "tensorboard_import"
    # A fresh directory prevents silently duplicating previously imported points.
    with (args.run / "metrics.jsonl").open() as stream:
        output.mkdir(parents=True, exist_ok=False)
        print(f"TensorBoard events: {output.resolve()}", flush=True)
        try:
            with MetricsWriter(output) as writer:
                while True:
                    record = read_complete_record(stream)
                    if record is not None:
                        writer.write(record)
                    elif args.follow:
                        time.sleep(2)
                    else:
                        break
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
