#!/usr/bin/env python3
"""Preview, check and publish Anh's portfolio deck.

Usage (run from the repository root):
    python scripts/publish.py preview   # open the deck at http://localhost:8000
    python scripts/publish.py check     # verify every local file the deck links to exists
    python scripts/publish.py setup     # one time: turn on GitHub Pages (needs the GitHub CLI "gh")
    python scripts/publish.py publish   # check, commit and push; GitHub Actions then deploys

Only the Python standard library is needed (plus git, and gh for "setup").
"""
from __future__ import annotations

import http.server
import json
import re
import socketserver
import subprocess
import sys
import webbrowser
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OWNER, REPO = "ttna82", "portfoliodetranthingocanh"
PAGES_URL = f"https://{OWNER}.github.io/{REPO}/"


def run(*cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT, check=check, text=True)


def check() -> int:
    """Make sure images, demos, folders and original files referenced in the deck exist."""
    content = (ROOT / "assets" / "content.js").read_text(encoding="utf-8")
    problems: list[str] = []
    for src in re.findall(r'src:\s*"(assets/[^"]+)"', content):
        if not (ROOT / src).is_file():
            problems.append(f"missing image: {src}")
    for slug in re.findall(r'slug:\s*"([^"]+)"', content):
        folder = ROOT / "projects" / slug
        if not (folder / "README.md").is_file():
            problems.append(f"missing folder or README: projects/{slug}")
    for slug, original in re.findall(r'slug:\s*"([^"]+)"(?:(?!slug:).)*?original:\s*"([^"]+\.(?:pdf|py|ipynb|html))"', content, re.S):
        name = original.replace("%20", " ")
        if not (ROOT / "projects" / slug / name).is_file():
            problems.append(f"missing original file: projects/{slug}/{name}")
    for live in re.findall(r'live:\s*"(projects/[^"]+)"', content):
        if not (ROOT / live / "index.html").is_file():
            problems.append(f"missing live demo: {live}index.html")
    if not (ROOT / "index.html").is_file():
        problems.append("missing index.html")
    for p in problems:
        print("✗", p)
    if not problems:
        print("✓ all deck links point to existing files")
    return 1 if problems else 0


def preview(port: int = 8000) -> int:
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        url = f"http://localhost:{port}/"
        print(f"Serving the deck at {url}  (Ctrl+C to stop)")
        webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
    return 0


def setup() -> int:
    """Enable GitHub Pages with GitHub Actions as the source."""
    body = json.dumps({"build_type": "workflow"})
    res = subprocess.run(
        ["gh", "api", "-X", "POST", f"repos/{OWNER}/{REPO}/pages", "--input", "-"],
        cwd=ROOT, input=body, text=True,
    )
    if res.returncode != 0:
        print("Pages may already be on. Trying to switch its source to GitHub Actions…")
        res = subprocess.run(
            ["gh", "api", "-X", "PUT", f"repos/{OWNER}/{REPO}/pages", "--input", "-"],
            cwd=ROOT, input=body, text=True,
        )
    if res.returncode == 0:
        print(f"✓ GitHub Pages is set to deploy from Actions. Site: {PAGES_URL}")
    else:
        print("Could not change Pages settings. Open the repo on GitHub → Settings → Pages → Source: GitHub Actions.")
    return res.returncode


def publish(message: str = "Update portfolio deck") -> int:
    if check():
        print("Fix the problems above before publishing.")
        return 1
    run("git", "add", "-A")
    if run("git", "diff", "--cached", "--quiet", check=False).returncode == 0:
        print("Nothing new to commit; pushing anyway to trigger a deploy if needed.")
    else:
        run("git", "commit", "-m", message)
    run("git", "push", "-u", "origin", "main")
    print(f"✓ Pushed. GitHub Actions will publish the deck to {PAGES_URL} in about a minute.")
    print(f"  Follow the run at https://github.com/{OWNER}/{REPO}/actions")
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "preview"
    if cmd == "preview":
        return preview(int(argv[2]) if len(argv) > 2 else 8000)
    if cmd == "check":
        return check()
    if cmd == "setup":
        return setup()
    if cmd == "publish":
        return publish(" ".join(argv[2:]) or "Update portfolio deck")
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
