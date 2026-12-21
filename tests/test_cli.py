import argparse

import pytest

from tvd import demo
from tvd.cli import main, parse_box, parse_line


def test_parse_line():
    assert parse_line("200,200,440,200") == ((200, 200), (440, 200))


@pytest.mark.parametrize("text", ["1,2,3", "a,b,c,d", "5,5,5,5", ""])
def test_parse_line_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_line(text)


def test_parse_box():
    assert parse_box("490,30,36,96") == (490, 30, 36, 96)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_box("490,30,0,96")


def test_light_or_always_red_is_required(capsys):
    with pytest.raises(SystemExit):
        main(["analyse", "video.mp4", "--line", "0,0,10,0"])
    assert "--light" in capsys.readouterr().err


def test_analyse_command(tmp_path, capsys):
    video = demo.generate(tmp_path / "demo.mp4")
    code = main(["analyse", str(video), "--line", "200,200,440,200", "--light", "490,30,36,96",
                 "--out", str(tmp_path / "out"), "--no-video"])
    assert code == 0
    output = capsys.readouterr().out
    assert "Red-light violations: 2" in output
    assert (tmp_path / "out" / "violations.csv").is_file()


def test_missing_video_exits_cleanly(tmp_path, capsys):
    code = main(["analyse", str(tmp_path / "nope.mp4"), "--line", "0,0,10,0", "--always-red", "--out", str(tmp_path)])
    assert code == 2
    assert "Could not open video" in capsys.readouterr().err
