"""Eval: correct-file rate@1/@3 and exact-symbol rate@1 on labelled questions."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from codebase import CodeIndex

ROOT = Path(__file__).resolve().parent.parent

def main():
    index = CodeIndex()
    stats = index.index_repo(ROOT / "sample_repo")
    print(f"indexed files={stats['files']} chunks={stats['chunks']}")
    questions = json.loads((ROOT / "eval" / "questions.json").read_text())
    file1 = file3 = symbol1 = 0
    for item in questions:
        hits = index.retrieve(item["q"], k=3)
        files = [c.file for c, _ in hits]
        file1 += bool(files and files[0] == item["expect_file"])
        file3 += item["expect_file"] in files
        symbol1 += bool(hits and hits[0][0].symbol == item["expect_symbol"])
        if not (files and files[0] == item["expect_file"]):
            print(f"MISS {item['q']!r} -> {files} expected {item['expect_file']}")
    n = len(questions)
    print(f"correct_file@1={file1}/{n} ({file1/n:.0%})  correct_file@3={file3}/{n} ({file3/n:.0%})  "
          f"exact_symbol@1={symbol1}/{n} ({symbol1/n:.0%})")
    return 0

if __name__ == "__main__":
    sys.exit(main())
