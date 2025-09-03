
import sys

from .engine import _embed_labels_once, emojify_lines


def main():
    print("Вставляй текст построчно. 'zzz' — конец ввода. Припевы — КАПСОМ и с бОльшим числом эмодзи.\n")
    buf = []
    for raw in sys.stdin:
        line = raw.rstrip("\n")
        if line.strip() == "zzz":
            break
        buf.append(line)
    if not buf:
        return
    _embed_labels_once()
    for s in emojify_lines(buf):
        print(s)

if __name__ == "__main__":
    main()
