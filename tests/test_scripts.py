import json, subprocess, sys

def run(*args):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True)

def test_prepare_data(tmp_path):
    r = run("-m", "src.prepare_data", "--out", str(tmp_path))
    assert r.returncode == 0 and "D1=" in r.stdout
    assert (tmp_path / "test.csv").exists()

def test_train_and_promote(tmp_path):
    r = run("-m", "src.train", "--data", "data/processed/train_d1.csv",
            "--model-version", "vtest", "--dataset-version", "D1",
            "--output-dir", str(tmp_path))
    assert r.returncode == 0, r.stderr
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["metrics"]["f1_macro"] > 0.6
    ok = run("-m", "src.promote", "--candidate", str(tmp_path / "metadata.json"))
    assert ok.returncode == 0 and "PROMU" in ok.stdout
    meta["metrics"]["f1_macro"] = 0.40
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    ko = run("-m", "src.promote", "--candidate", str(tmp_path / "metadata.json"))
    assert ko.returncode == 1 and "REFUSE" in ko.stdout
