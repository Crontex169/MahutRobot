"""mahut-generate'in iş dağıtımı: sahte simülasyonla, gerçek komut kuyruğuyla."""

from concurrent.futures import Future

import pytest

from mahut_kol.commands import BalancedCommandQueue
from mahut_kol.recording.record_scripted import Episode, build_report, generate


class FakeWriter:
    def __init__(self):
        self.saved = []

    def add_episode(self, frames, meta):
        self.saved.append(meta["seed"])


class FakeWorkers:
    """`fails(seed)` doğruysa o sahne başarısız olur; aynı anda kaç işin sürdüğünü sayar."""

    def __init__(self, fails=lambda seed: False):
        self.fails, self.seeds, self.running, self.most_running = fails, [], 0, 0

    def submit(self, cmd, seed):
        workers = self
        workers.seeds.append(seed)
        workers.running += 1
        workers.most_running = max(workers.most_running, workers.running)

        class Job(Future):
            def result(self, timeout=None):
                workers.running -= 1
                return Episode([], {"seed": seed}, "drop" if workers.fails(seed) else None)

        return Job()


def run(count, ahead=1, fails=lambda seed: False, max_attempts=100, queue=None):
    writer, workers, queue = FakeWriter(), FakeWorkers(fails), queue or BalancedCommandQueue(seed=2)
    results = []
    generate(queue, writer, workers.submit, count, ahead, max_attempts, results)
    return writer, workers, queue, results


def test_failed_scenes_are_replaced_until_the_count_is_reached():
    writer, workers, queue, results = run(10, ahead=4, fails=lambda seed: seed % 3 == 0)
    assert len(writer.saved) == queue.n_committed == 10
    assert queue.n_failures == sum(failure == "drop" for _, failure in results) > 0
    assert len(set(workers.seeds)) == len(workers.seeds) == len(results)  # hiçbir sahne iki kez oynanmaz


def test_several_scenes_run_at_once_but_never_more_than_needed():
    assert run(10, ahead=4)[1].most_running == 4
    assert len(run(3, ahead=8)[1].seeds) == 3


def test_scenes_do_not_depend_on_how_many_run_at_once():
    assert run(12, ahead=1)[0].saved == run(12, ahead=5)[0].saved


def test_attempt_limit_stops_a_task_that_never_succeeds():
    writer, workers, _, results = run(5, ahead=3, fails=lambda seed: True, max_attempts=7)
    assert writer.saved == [] and len(results) == len(workers.seeds) == 7


def test_interrupted_run_repeats_the_unfinished_scenes(tmp_path):
    def queue():
        return BalancedCommandQueue(tmp_path / "queue.json", seed=2)

    class Interrupted(FakeWorkers):
        def submit(self, cmd, seed):
            job = super().submit(cmd, seed)
            if len(self.seeds) == 5:
                job.result = lambda timeout=None: (_ for _ in ()).throw(KeyboardInterrupt)
            return job

    writer, workers = FakeWriter(), Interrupted()
    with pytest.raises(KeyboardInterrupt):
        generate(queue(), writer, workers.submit, 10, 4, 100, [])
    rest = run(6, ahead=4, queue=queue())[0]
    assert writer.saved + rest.saved == run(10)[0].saved


def test_report_counts_success_per_shape_and_direction():
    results = run(6, fails=lambda seed: seed % 2)[3]
    report = build_report(results, dataset_episodes=6)
    assert report["attempts"] == len(results) and report["saved"] == 6
    assert report["failure_reasons"] == {"drop": len(results) - 6}
    per_cell = [cell.split("/") for cell in report["success_by_shape_relation"].values()]
    assert [sum(int(n) for n in column) for column in zip(*per_cell)] == [6, len(results)]
