"""Builds Paintdrop, installs it into a throwaway Blender profile and runs tests/test_paintdrop.py.

  python tests/run_tests.py [--blender PATH] [--profile some_profile.json]

Your own Blender settings and add-ons are never touched, nor your ~/.paintdrop
folder (the bridge's address goes to a temporary PAINTDROP_HOME). Needs Python 3
on PATH for the MCP server.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build import build, find_blender  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--blender", default="")
parser.add_argument("--profile", default="", help="also test with this project profile")
options = parser.parse_args()
blender = find_blender(options.blender)
# A short folder: Windows limits paths to 260 characters, and the SDK's are long
work = Path(tempfile.mkdtemp(prefix="jv"))
try:
	package = build(blender, work / "build")
	# Blender falls back to the normal user preferences if the temporary
	# directory does not exist yet. This matters with Paintdrop already installed.
	config = work / "user" / "config"
	config.mkdir(parents=True)
	env = dict(os.environ, PAINTDROP_PYTHON=sys.executable, BLENDER_USER_CONFIG=str(config), BLENDER_USER_RESOURCES=str(config.parent), PAINTDROP_HOME=str(work / "paintdrop_home"), PAINTDROP_REPO=str(ROOT))
	subprocess.run([blender, "--command", "extension", "install-file", "-r", "user_default", "--enable", str(package)], check=True, env=env)
	result = subprocess.run([blender, "-b", "--python", str(ROOT / "tests" / "test_paintdrop.py"), "--", str(work),
		str(Path(options.profile).resolve()) if options.profile else ""], env=env, capture_output=True, text=True)
	lines = [line for line in (result.stdout + result.stderr).splitlines() if line.startswith(("PASS", "FAIL", "PAINTDROP_TEST", "Traceback", "  File", "Error"))]
	print("\n".join(lines))
	if "PAINTDROP_TEST OK" not in result.stdout: print((result.stdout+result.stderr)[-1600:])
	sys.exit(0 if "PAINTDROP_TEST OK" in result.stdout else 1)
finally:
	shutil.rmtree(work, ignore_errors=True)
