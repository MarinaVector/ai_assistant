from pathlib import Path



BASE_DIR = Path(__file__).resolve().parent
for item in(BASE_DIR / "data" / "docs").glob("*"):
    print(item.read_text())