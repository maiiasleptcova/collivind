"""The public site's install commands must name the package as it is published on PyPI."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_site_installs_published_package():
    name = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["name"]
    html = (ROOT / "site" / "index.html").read_text()
    assert f"uv tool install {name}\n" in html, f"site/index.html must install {name!r} (docker mode)"
    assert f'uv tool install "{name}[embedded]"' in html, f"site/index.html must install {name!r}[embedded]"
    assert "releases/download/" not in html, "the site installs from PyPI, not a release wheel"
