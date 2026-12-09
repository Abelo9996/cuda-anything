from cuda_anything.bench import BenchReport, Row, choose_cutoff


def rows(*triples):
    return [Row(f"{i:04d}", nbytes, original, port) for i, (nbytes, original, port) in enumerate(triples)]


def test_port_that_always_wins_has_no_cutoff():
    assert choose_cutoff(rows((100, 1.0, 0.5), (1000, 10.0, 1.0))) == (0, False)


def test_port_that_never_wins_is_marked():
    assert choose_cutoff(rows((100, 1.0, 2.0), (1000, 10.0, 11.0))) == (0, True)


def test_small_inputs_stay_on_the_cpu():
    data = rows((100, 0.001, 0.010), (1000, 0.010, 0.012), (10_000, 0.100, 0.020), (100_000, 1.0, 0.05))
    cutoff, never = choose_cutoff(data)
    assert (cutoff, never) == (10_000, False)
    report = BenchReport(target="t", rows=data, min_bytes=cutoff, never=never)
    assert report.speedup_dispatched > report.speedup_all > 1


def test_no_rows_means_never():
    assert choose_cutoff([]) == (0, True)


def test_bench_reports_the_aggregate_policy_for_mixed_case_timings(tmp_path, monkeypatch, capsys):
    from cuda_anything import cli

    (tmp_path / "sample.py").write_text("def work(x): return x")
    data = rows((32, 0.060, 0.001), (512, 0.001, 0.012))
    cutoff, never = choose_cutoff(data)
    report = BenchReport(target="sample:work", rows=data, min_bytes=cutoff, never=never)
    monkeypatch.setattr(cli, "run_bench", lambda target, budget: report)

    assert cli.main(["--root", str(tmp_path), "bench", "sample:work"]) == 0
    text = capsys.readouterr().out
    assert "use the port for all recorded inputs" in text
    assert f"Speedup across the recorded calls: {report.speedup_dispatched:.2f}x" in text
