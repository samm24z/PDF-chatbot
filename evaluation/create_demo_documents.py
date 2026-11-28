import argparse
from pathlib import Path

import pymupdf


_DOCUMENTS = {
    "Plan v1.pdf": (
        "Project Atlas Implementation Plan - Version 1.0\n"
        "Source date: 2024-01-15\n\n"
        "Project Atlas is scheduled to launch on 15 June 2025. "
        "The Operations team owns launch readiness. The approval owner is TBD. "
        "The annual program budget for Region A is $10 million. "
        "The data retention period is not specified in this plan. "
        "Northstar Organization sponsors Project Atlas."
    ),
    "Plan updated v2.pdf": (
        "Project Atlas Implementation Plan - Version 2.0\n"
        "Source date: 2025-01-15\n\n"
        "Project Atlas is scheduled to launch on 30 June 2025. "
        "The Operations team owns launch readiness. "
        "The annual program budget for Region A is $12 million. "
        "Northstar Organization sponsors Project Atlas. "
        "Version 2.0 updates the launch date and annual budget."
    ),
}


def create_demo_documents(output_dir: Path, overwrite: bool = False) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / filename for filename in _DOCUMENTS]
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"Demo PDF(s) already exist ({names}); pass --overwrite to replace them."
        )

    for path in paths:
        document = pymupdf.open()
        page = document.new_page()
        page.insert_textbox(
            pymupdf.Rect(54, 54, 540, 740),
            _DOCUMENTS[path.name],
            fontsize=12,
            lineheight=1.5,
        )
        document.set_metadata(
            {
                "title": path.stem,
                "author": "EVIDENCE AI synthetic evaluation fixture",
            }
        )
        document.save(path)
        document.close()
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the synthetic PDFs referenced by example_dataset.json."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "evaluation_demo",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the two named demo PDFs if they already exist.",
    )
    arguments = parser.parse_args()
    for path in create_demo_documents(arguments.output_dir, arguments.overwrite):
        print(path)


if __name__ == "__main__":
    main()
