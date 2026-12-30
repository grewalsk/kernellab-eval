from . import DEST, render

if __name__ == "__main__":
    DEST.write_text(render(), encoding="utf-8")
    print(f"Wrote {DEST}")
