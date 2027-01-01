"""Build and run Sculpt Review tests in isolated factory-startup Blender processes."""
from pathlib import Path
import subprocess
import sys

tests = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(tests/'test_brush28.py')],check=True)
subprocess.run([sys.executable, str(tests/'run_portrait26.py'),
                'sculpt28','panel28','motion28','topology28','proof28','audit28',
                *sys.argv[1:]],check=True)
