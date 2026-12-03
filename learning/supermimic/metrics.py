"""TensorBoard scalars shared by online training and JSON-log imports."""

import math
import time
from collections.abc import Mapping

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


class MetricsWriter:
    def __init__(self, directory):
        self.writer = EventFileWriter(str(directory))

    def write(self, record):
        values = []

        def visit(mapping, prefix=""):
            for key, value in mapping.items():
                tag = f"{prefix}/{key}" if prefix else key
                if isinstance(value, Mapping):
                    visit(value, tag)
                elif isinstance(value, (int, float)) and math.isfinite(value):
                    values.append(Summary.Value(tag=tag, simple_value=float(value)))

        visit(record)
        self.writer.add_event(
            Event(
                wall_time=time.time(),
                step=int(record["simulator_transitions"]),
                summary=Summary(value=values),
            )
        )
        self.writer.flush()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.writer.close()
