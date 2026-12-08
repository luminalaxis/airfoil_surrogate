from airfoil_surrogate.cli import main
from airfoil_surrogate.config import load_config

TOML = '[project]\ntemplate = "j.jou"\n[cases]\ncsv = "a.csv"\n'


def test_configs_dir_and_lock(tmp_path, monkeypatch, capsys):
    """하위 폴더의 설정은 최상위 configs/<같은 경로>/ 에서 찾고, configs/lock.toml 잠금이 모든 설정에 적용된다."""
    work = tmp_path / "examples" / "ds"
    work.mkdir(parents=True)
    conf = tmp_path / "configs" / "examples" / "ds"
    conf.mkdir(parents=True)
    (conf / "project.toml").write_text(TOML, encoding="utf-8")
    (conf / "project_x.toml").write_text(TOML, encoding="utf-8")
    monkeypatch.chdir(work)

    cfg = load_config("project.toml")
    assert cfg.path == conf / "project.toml"
    assert cfg.root == work and cfg.output_dir == work / "runs" and cfg.cases_csv == work / "a.csv"

    (tmp_path / "configs" / "lock.toml").write_text("train_only = true\n", encoding="utf-8")
    for argv in (["mesh"], ["run"], ["plan"], ["dataset"], ["collect"], ["-c", "project_x.toml", "run"]):
        assert main(["--no-banner", "--no-clear", *argv]) == 2
        assert "학습·평가 전용" in capsys.readouterr().err
    assert list(work.iterdir()) == []  # 아무것도 만들지 않음
