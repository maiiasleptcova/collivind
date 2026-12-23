import os
import pwd
from pathlib import Path


def test_tests_never_see_the_real_home():
    assert Path.home() != Path(pwd.getpwuid(os.getuid()).pw_dir)
    assert not (Path.home() / ".collivind").exists()
