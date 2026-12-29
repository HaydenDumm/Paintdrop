"""Builds Paintdrop's installable zip into dist/ (Python's standard library only).

  python build.py [--blender PATH]

Upload dist/paintdrop-<version>.zip to a GitHub release; people install it in
Blender with Edit > Preferences > Get Extensions > Install from Disk.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def find_blender(explicit: str = "") -> str:
	if explicit:
		return explicit
	if os.environ.get("BLENDER_EXE"):
		return os.environ["BLENDER_EXE"]
	if shutil.which("blender"):
		return shutil.which("blender")
	for root in (Path("C:/Program Files/Blender Foundation"), Path("/Applications")):
		found = sorted(root.glob("Blender */blender.exe")) + sorted(root.glob("Blender.app/Contents/MacOS/Blender"))
		if found:
			return str(found[-1])
	sys.exit("Blender not found: pass --blender PATH or set BLENDER_EXE.")


def build(blender: str, out_dir: Path) -> Path:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / 'paintdrop'
        shutil.copytree(ROOT / 'paintdrop', stage, ignore=shutil.ignore_patterns('__pycache__'))
        source = ROOT / 'sculpt'
        sub = stage / 'sculpt'
        sub.mkdir()
        for file in (source / 'blender_addon').glob('*.py'):
            shutil.copy2(file, sub)
        for name in ['dotsculpt.py', 'LICENSE']:
            shutil.copy2(source / name, sub)
        for name, inside in [('scripts', 'engine'), ('templates', 'templates')]:
            (sub / inside).mkdir()
            for file in (source / 'skills/game-ready-character' / name).iterdir():
                if file.suffix in ('.py', '.json'):
                    shutil.copy2(file, sub / inside)
        return package(blender, out_dir, stage)


def package(blender, out_dir, stage):
	out_dir.mkdir(parents=True, exist_ok=True)
	subprocess.run([blender, "--command", "extension", "validate", str(stage)], check=True)
	subprocess.run([blender, "--command", "extension", "build", "--source-dir", str(stage), "--output-dir", str(out_dir)], check=True)
	version = next(line.split('"')[1] for line in (ROOT / "paintdrop" / "blender_manifest.toml").read_text().splitlines() if line.startswith("version"))
	return out_dir / ("paintdrop-%s.zip" % version)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--blender", default="")
	options = parser.parse_args()
	print("Built", build(find_blender(options.blender), ROOT / "dist"))
	print("Which model versions should we keep? Use version_models.py to archive a build and model.")
