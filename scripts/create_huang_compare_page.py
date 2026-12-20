"""Create a new V3.5 local compare page from the verified V3.4 template."""
import argparse
from pathlib import Path


REPLACEMENTS = (
    ("V3.4", "V3.5"),
    ("V34", "V35"),
    ("HUANG_V34_DELIVERY.md", "HUANG_V35_DELIVERY.md"),
    ("huang_v34c", "huang_v35e"),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    content = args.template.read_text(encoding="utf-8")
    for old, new in REPLACEMENTS:
        content = content.replace(old, new)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
