"""Queued experiments are declared by `experiments/<name>/job.toml` (ADR 0004).

Each test has a temporary Git repository (`repository` in conftest.py) holding
a queue entry, a completed job, an unqueued experiment and an invalid
declaration."""

import pytest

from speaker_correction.cli import main
from speaker_correction.jobs import JobFailed, run_one
from speaker_correction.queue import Job, declared_jobs, pending_jobs


def test_each_declared_job_has_a_state_and_its_name_is_the_folder(repository):
    jobs = {job.name: job for job in declared_jobs(repository)}

    assert jobs["queued"] == Job("queued", "pending")
    assert jobs["completed"] == Job("completed", "complete")
    assert jobs["unqueued"] == Job("unqueued", "not queued")
    assert jobs["invalid"].state == "invalid"
    assert "queued" in jobs["invalid"].problem and "boolean" in jobs["invalid"].problem


def test_an_experiment_without_a_job_toml_is_not_declared(repository):
    assert "tiny" not in {job.name for job in declared_jobs(repository)}


def test_jobs_are_listed_in_name_order(repository):
    names = [job.name for job in declared_jobs(repository)]

    assert names == sorted(names) == ["completed", "invalid", "queued", "unqueued"]


def test_only_queued_jobs_without_a_committed_result_are_pending(repository):
    assert [job.name for job in pending_jobs(repository)] == ["queued"]


def test_a_pending_job_the_runner_has_committed_is_complete(repository):
    run_one("queued", "cpu", root=repository)

    assert {job.name: job for job in declared_jobs(repository)}["queued"].state == "complete"
    assert pending_jobs(repository) == []


def test_pending_work_is_discovered_the_same_way_each_time(repository):
    assert pending_jobs(repository) == pending_jobs(repository)


def test_a_result_left_uncommitted_is_not_complete_and_not_pending(repository):
    results = repository / "results" / "queued"
    results.mkdir(parents=True)
    (results / "result.json").write_text('{"name": "queued", "metrics": {}}')

    job = {job.name: job for job in declared_jobs(repository)}["queued"]

    assert job.state == "invalid"
    assert "not committed" in job.problem
    assert pending_jobs(repository) == []


@pytest.mark.parametrize(
    ("declaration", "problem"),
    [
        ("", "queued"),
        ("queued = 1\n", "boolean"),
        ("queued = true\nname = 'other'\n", "name"),
        ("queued = tru\n", "TOML"),
    ],
)
def test_a_declaration_that_is_not_an_explicit_boolean_is_invalid(repository, declaration, problem):
    (repository / "experiments/queued/job.toml").write_text(declaration)

    job = {job.name: job for job in declared_jobs(repository)}["queued"]

    assert job.state == "invalid"
    assert problem in job.problem


@pytest.mark.parametrize("missing", ["run.py", "config.toml"])
def test_a_declaration_without_its_script_or_config_is_invalid(repository, missing):
    (repository / "experiments/queued" / missing).unlink()

    job = {job.name: job for job in declared_jobs(repository)}["queued"]

    assert job.state == "invalid"
    assert missing in job.problem


def test_an_invalid_job_cannot_be_launched(repository, git):
    before = git(repository, "rev-parse", "HEAD")

    with pytest.raises(JobFailed, match="invalid"):
        run_one("invalid", "cpu", root=repository)

    assert git(repository, "rev-parse", "HEAD") == before
    assert not (repository / "results" / "invalid").exists()
    assert not (repository / ".runs" / "invalid").exists()


def test_jobs_list_shows_pending_and_completed_jobs(repository, monkeypatch, capsys):
    monkeypatch.chdir(repository / "experiments")

    status = main(["jobs", "list"])

    lines = capsys.readouterr().out.splitlines()
    assert lines.pop(0) == "runner: none"
    assert lines[0].split() == ["completed", "complete"]
    assert lines[1].startswith("invalid") and "boolean" in lines[1]
    assert lines[2].split() == ["queued", "pending"]
    assert lines[3].split() == ["unqueued", "not", "queued"]
    # An invalid declaration is listed, and the exit status says something needs fixing.
    assert status == 1


def test_jobs_list_exits_0_when_every_declaration_is_valid(repository, monkeypatch, capsys):
    (repository / "experiments/invalid/job.toml").write_text("queued = false\n")
    monkeypatch.chdir(repository)

    assert main(["jobs", "list"]) == 0
