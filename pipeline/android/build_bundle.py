"""Build the Termux package from the exact same service/worker and the upstream source."""
from pathlib import Path
import argparse
import hashlib
import tarfile

def build(output):
    pipeline = Path(__file__).resolve().parents[1]
    project = pipeline.parent
    apple = project / "vendor/ml-sharp"
    files = {p: p.relative_to(pipeline) for p in (pipeline/"wim").glob("*.py")}
    for name in ("worker.py", "server.py", "mobile_pack.py", "portal.html", "android/low_memory.py"):
        files[pipeline/name] = name
    for name in ("install-termux.sh", "install-debian.sh", "start-phone.sh"):
        files[pipeline/"android"/name] = name
    for p in (apple/"src/sharp").rglob("*.py"):
        files[p] = Path("apple") / p.relative_to(apple/"src")
    if not (apple/"src/sharp/models/predictor.py").is_file():
        raise FileNotFoundError("vendor/ml-sharp/src/sharp/models/predictor.py")
    for name in ("LICENSE", "LICENSE_MODEL", "ACKNOWLEDGEMENTS"):
        files[apple/name] = "licenses/Apple-" + name
    files[project/"licenses/walk-into-memory-MIT.txt"] = "licenses/walk-into-memory-MIT.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        for source, name in sorted(files.items()):
            archive.add(source, arcname=str(name), recursive=False)
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
