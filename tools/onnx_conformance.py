# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy", "onnx==1.19.1"]
# ///
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
output = root / "models" / "onnx"
tests_max = 1 << 14


def main() -> None:
    (output / "node").mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        "-I",
        "-m",
        "onnx.backend.test.cmd_tools",
        "generate-data",
        "--output",
        str(output),
    ]

    _ = subprocess.run(command, check=True)

    count = sum(1 for entry in (output / "node").iterdir() if entry.is_dir())

    assert count > 0
    assert count <= tests_max

    print(f"{count} node tests in {output / 'node'}")


if __name__ == "__main__":
    main()
