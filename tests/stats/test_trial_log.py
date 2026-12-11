"""trial_log on synthetic rows in a temporary folder. Each test can fail: a check that ignores earlier bytes,
a chain that is not linked, a validator that lets a duplicate id through, or a lock that does not exclude."""
import pytest

from chiruta.stats import trial_log as TL


def _paths(tmp_path):
    return TL.default_paths(tmp_path)


def _row(tid, **kw):
    r = {"trial_id": tid, "study": "demo", "run": "1", "family_id": "fam-a", "utc_time": "2020-01-02T03:04:05Z",
         "tag": "EXPLORATORY", "description": "synthetic", "holdout_opened": "n", "unit": "R",
         "n_trades": "120", "t_stat": "1.5", "sharpe": "0.04", "counts_for_dsr": "Y"}
    r.update(kw)
    return r


def _append(tmp_path, rows, **kw):
    log, chain, lock = _paths(tmp_path)
    return TL.append(rows, "test", log, chain, lock, **kw)


def test_default_paths_follow_the_convention(tmp_path):
    log, chain, lock = _paths(tmp_path)
    assert log == tmp_path / "trial_log" / "trial_log.csv"
    assert chain.name == "trial_log.chain.csv" and lock.name == "trial_log.lock" and chain.parent == log.parent


def test_init_writes_an_empty_checked_log(tmp_path):
    log, chain, lock = _paths(tmp_path)
    h = TL.init(log, chain, lock)
    assert h["n_rows"] == "0"
    assert TL.read_rows(log) == []
    assert TL.check(log, chain) == []
    with pytest.raises(TL.TrialLogError, match="already exists"):
        TL.init(log, chain, lock)


def test_appended_rows_pass_the_check_and_count(tmp_path):
    log, chain, lock = _paths(tmp_path)
    TL.init(log, chain, lock)
    assert _append(tmp_path, [_row("t1"), _row("t2", family_id="fam-b")]) == 2
    assert _append(tmp_path, [_row("t3", counts_for_dsr="N", not_counted_reason="placebo", tag="PLACEBO"),
                              _row("t4", supersedes="t1")]) == 4
    assert TL.check(log, chain) == []
    c = TL.count(TL.read_rows(log))
    assert c["n_raw"] == 2 and c["families"] == 2 and c["superseded_rows"] == 1   # t1 superseded, t3 not counted
    assert TL.head(chain)["n_rows"] == "4"


def test_editing_an_earlier_byte_is_caught(tmp_path):
    log, chain, lock = _paths(tmp_path)
    _append(tmp_path, [_row("t1"), _row("t2")])
    _append(tmp_path, [_row("t3")])
    data = log.read_bytes()
    log.write_bytes(data.replace(b"1.5", b"2.5", 1))            # same length, one changed digit in row 1
    errs = TL.check(log, chain)
    assert errs and any("changed" in e for e in errs)
    with pytest.raises(TL.TrialLogError, match="failed its check"):
        _append(tmp_path, [_row("t4")])


def test_editing_the_chain_is_caught(tmp_path):
    log, chain, lock = _paths(tmp_path)
    _append(tmp_path, [_row("t1")])
    _append(tmp_path, [_row("t2")])
    lines = chain.read_bytes().splitlines(keepends=True)
    lines[1] = lines[1].replace(b"test", b"tEst")
    chain.write_bytes(b"".join(lines))
    assert any("link broken" in e for e in TL.check(log, chain))


def test_a_write_outside_append_is_caught(tmp_path):
    log, chain, _ = _paths(tmp_path)
    _append(tmp_path, [_row("t1")])
    with open(log, "ab") as f:
        f.write(TL.to_csv_bytes([_row("t2")], header=False))
    assert any("outside append" in e for e in TL.check(log, chain))


def test_a_duplicate_trial_id_is_refused(tmp_path):
    log, chain, _ = _paths(tmp_path)
    _append(tmp_path, [_row("t1")])
    with pytest.raises(TL.TrialLogError, match="duplicate trial_id"):
        _append(tmp_path, [_row("t1")])
    with pytest.raises(TL.TrialLogError, match="duplicate trial_id"):
        _append(tmp_path, [_row("t2"), _row("t2")])
    assert len(TL.read_rows(log)) == 1 and TL.check(log, chain) == []


def test_invalid_rows_are_refused():
    errs = TL.validate([_row("x", counts_for_dsr="Y", family_id=""), _row("y", utc_time="yesterday"),
                        _row("z", tag="REGISTRATION", counts_for_dsr="Y")], set())
    assert any("family_id" in e for e in errs)
    assert any("utc_time" in e for e in errs)
    assert any("REGISTRATION" in e for e in errs)


def test_a_second_lock_holder_is_refused(tmp_path):
    log, chain, lock = _paths(tmp_path)
    TL.init(log, chain, lock)
    with TL.Lock(lock):
        with pytest.raises(TL.TrialLogError, match="lock"):
            with TL.Lock(lock, wait_s=0.2):
                pass
        with pytest.raises(TL.TrialLogError, match="lock"):
            _append(tmp_path, [_row("t1")], wait_s=0.2)
    assert not lock.exists()                                     # released by its holder only
    assert _append(tmp_path, [_row("t1")]) == 1


# -- v0.1.2: counts quoted with a pin reproduce after later appends -------------

def test_a_pinned_count_does_not_move_when_rows_are_appended(tmp_path):
    """Planted: two counted rows are appended after a result quoted N = 3."""
    log, chain, lock = _paths(tmp_path)
    TL.init(log, chain, lock)
    _append(tmp_path, [_row("t1"), _row("t2"), _row("t3")])
    pin = TL.head(chain)
    _append(tmp_path, [_row("t4"), _row("t5")])
    assert TL.count(TL.read_rows(log))["n_raw"] == 5           # the live tail moved
    at = TL.count_at(log, pin)
    assert at["n_raw"] == 3                                      # the pinned count did not
    assert at["pin"] == pin
    # the CLI form of the same pin
    assert TL.count_at(log, TL.parse_pin(f"{pin['n_bytes']}:{pin['sha256']}"))["n_raw"] == 3
    assert TL.count_at(log, TL.parse_pin(f"{pin['n_rows']}:{pin['n_bytes']}:{pin['sha256']}"))["n_raw"] == 3


def test_a_pin_refuses_an_edited_or_truncated_prefix(tmp_path):
    log, chain, lock = _paths(tmp_path)
    _append(tmp_path, [_row("t1"), _row("t2")])
    pin = TL.head(chain)
    _append(tmp_path, [_row("t3")])
    data = log.read_bytes()
    log.write_bytes(data.replace(b"1.5", b"2.5", 1))             # one digit inside the pinned rows
    with pytest.raises(TL.TrialLogError, match="no longer match"):
        TL.rows_at(log, pin)
    log.write_bytes(data[: int(pin["n_bytes"]) - 5])
    with pytest.raises(TL.TrialLogError, match="truncated"):
        TL.rows_at(log, pin)


def test_a_pin_with_the_wrong_row_count_or_bad_text_is_refused(tmp_path):
    log, chain, lock = _paths(tmp_path)
    _append(tmp_path, [_row("t1")])
    pin = dict(TL.head(chain), n_rows="7")
    with pytest.raises(TL.TrialLogError, match="the pin says 7"):
        TL.rows_at(log, pin)
    for bad in ("123", "x:abc", "12:" + "A" * 64, "1:2:3:" + "a" * 64):
        with pytest.raises(TL.TrialLogError, match="expected N_BYTES:SHA256"):
            TL.parse_pin(bad)


def test_cli_count_at_reads_the_pinned_prefix(tmp_path, capsys):
    log, chain, lock = _paths(tmp_path)
    TL.init(log, chain, lock)
    _append(tmp_path, [_row("t1"), _row("t2")])
    pin = TL.head(chain)
    _append(tmp_path, [_row("t3")])
    assert TL.main(["--dir", str(log.parent), "count", "--at", f"{pin['n_bytes']}:{pin['sha256']}"]) == 0
    assert "'n_raw': 2" in capsys.readouterr().out
