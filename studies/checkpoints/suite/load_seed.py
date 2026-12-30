"""Use the same reader and validation on the next seed. Reuse the cached 16 MiB ranges."""

from pathlib import Path
import sys

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent))
import source

if __name__ == "__main__":
    source.R = R
    source.SEED = "dclm-baseline/150M/seed-15/"
    import prepare

    if "--fetch" in sys.argv[2:]:
        for step, blob in source.checkpoints(Path(sys.argv[1])):
            print("Step", step, "bytes", len(blob), flush=True)
    else:
        prepare.build(Path(sys.argv[1]))
