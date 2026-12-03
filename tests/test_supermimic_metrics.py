import io

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from learning.supermimic.metrics import MetricsWriter
from tools.watch_training import read_complete_record


def test_metrics_events_keep_steps_and_sparse_evaluation(tmp_path):
    with MetricsWriter(tmp_path) as writer:
        writer.write({"simulator_transitions": 512, "actor_loss": 0.2})
        writer.write(
            {
                "simulator_transitions": 1024,
                "success_rate": 0.5,
                "heldout_model": {"error": 0.1, "unavailable": None},
            }
        )
    events = EventAccumulator(str(tmp_path)).Reload()
    assert events.Scalars("actor_loss")[0].step == 512
    success = events.Scalars("success_rate")
    assert len(success) == 1
    assert success[0].step == 1024
    assert success[0].value == 0.5
    assert events.Scalars("heldout_model/error")[0].step == 1024
    assert "heldout_model/unavailable" not in events.Tags()["scalars"]


def test_live_import_waits_for_complete_json_line():
    stream = io.StringIO('{"iteration": 1')
    assert read_complete_record(stream) is None
    assert stream.tell() == 0
    stream.seek(0, 2)
    stream.write("}\n")
    stream.seek(0)
    assert read_complete_record(stream) == {"iteration": 1}
    assert read_complete_record(stream) is None
