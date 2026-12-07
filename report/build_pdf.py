"""Render the Markdown report using Pandoc and Typst."""
from pathlib import Path
import tempfile

import pypandoc
import typst


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    folder = root / "report"
    markdown = folder / "rapport.md"
    pandoc_args = ["--standalone", "--wrap=none", "--columns=120",
                   "--lua-filter", str(folder / "pagination.lua"), "--resource-path", str(root)]
    intermediate = pypandoc.convert_file(str(markdown), "typst", format="markdown",
                                         extra_args=pandoc_args)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        source = Path(tmp) / "rapport.typ"
        intermediate = intermediate.replace('image("results/', 'image("/results/')
        intermediate = intermediate.replace('image("../results/', 'image("/results/')
        source.write_text(intermediate.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
        typst.compile(str(source), output=str(folder / "rapport.pdf"), root=str(root))


if __name__ == "__main__":
    main()
