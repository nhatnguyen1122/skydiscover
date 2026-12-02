"""Cost accounting across resumes: run_stats.json in checkpoints and whole-run summaries."""
import json
import time

from skydiscover.llm.usage import USAGE
from skydiscover.runner import RUN_STATS_FILE, Runner, _add_usage


def _bare_runner(start_iteration=0, prior=None):
    r = Runner.__new__(Runner)  # skip config/database setup
    r._prior_stats = prior
    r._segment_started_at = time.time()
    r._segment_usage_at_start = USAGE.snapshot()
    r._segment_start_iteration = start_iteration
    return r


def _call(model, prompt, completion):
    USAGE.record(model, {"prompt_tokens": prompt, "completion_tokens": completion}, 1.0, "mutation")


def test_add_usage_sums_nested_numbers():
    a = {"total": {"calls": 2, "total_tokens": 10, "llm_seconds": 1.25}, "by_model": {"m": {"calls": 2}}}
    b = {"total": {"calls": 3, "total_tokens": 5, "llm_seconds": 0.5}, "by_model": {"n": {"calls": 1}}}
    s = _add_usage(a, b)
    assert s["total"] == {"calls": 5, "total_tokens": 15, "llm_seconds": 1.75}
    assert s["by_model"] == {"m": {"calls": 2}, "n": {"calls": 1}}
    assert _add_usage({}, b) == b


def test_fresh_run_counts_only_its_own_calls():
    _call("other", 999, 999)  # usage from before the run must not count
    r = _bare_runner()
    _call("m", 100, 20)
    _call("m", 50, 10)
    stats = r._cumulative_stats(10)
    t = stats["token_usage"]["total"]
    assert (t["calls"], t["prompt_tokens"], t["completion_tokens"]) == (2, 150, 30)
    assert set(stats["token_usage"]["by_model"]) == {"m"}
    assert len(stats["segments"]) == 1 and stats["segments"][0]["end_iteration"] == 10


def test_resumed_run_adds_earlier_segments(tmp_path):
    first = _bare_runner()
    _call("m", 100, 20)
    ckpt = tmp_path / "checkpoint_40"
    ckpt.mkdir()
    (ckpt / RUN_STATS_FILE).write_text(json.dumps(first._cumulative_stats(40)))
    _call("m", 7, 7)  # spent after the checkpoint, then the run died: not counted

    # New process resumes from checkpoint_40 (what _load_checkpoint does)
    second = _bare_runner(start_iteration=41, prior=json.loads((ckpt / RUN_STATS_FILE).read_text()))
    _call("m", 30, 5)
    stats = second._cumulative_stats(100)
    t = stats["token_usage"]["total"]
    assert (t["calls"], t["prompt_tokens"], t["completion_tokens"]) == (2, 130, 25)
    assert stats["token_usage"]["by_model"]["m"]["calls"] == 2
    assert [s["start_iteration"] for s in stats["segments"]] == [0, 41]
    assert stats["wall_clock_seconds"] >= stats["segments"][0]["wall_clock_seconds"]
    assert stats["started_at"] == first._segment_started_at
