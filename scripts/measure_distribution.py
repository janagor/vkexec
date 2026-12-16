#!/usr/bin/env python3
"""Measure the vkexec-owned files and public declarations in an installed prefix."""

import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


def public_declarations(headers: list[Path], output: Path) -> int:
    inputs = " ".join(f'"{header}"' for header in headers)
    config = f"""
PROJECT_NAME = vkexec
INPUT = {inputs}
OUTPUT_DIRECTORY = "{output}"
GENERATE_XML = YES
GENERATE_HTML = NO
GENERATE_LATEX = NO
EXTRACT_ALL = YES
EXTRACT_PRIVATE = NO
QUIET = YES
WARNINGS = NO
WARN_IF_DOC_ERROR = NO
WARN_IF_INCOMPLETE_DOC = NO
WARN_NO_PARAMDOC = NO
"""
    subprocess.run(["doxygen", "-"], input=config, text=True, check=True)

    types = set()
    members = set()
    for path in (output / "xml").glob("*.xml"):
        for compound in ET.parse(path).findall("./compounddef"):
            scope = compound.findtext("compoundname", "")
            if scope.split("::")[0] != "vkexec" or "detail" in scope.split("::"):
                continue
            if (compound.get("kind") in {"class", "struct", "concept"}
                    and compound.get("prot") == "public"):
                types.add(scope)
            for member in compound.findall("./sectiondef/memberdef"):
                if member.get("prot") == "public" and member.get("kind") in {
                    "function", "typedef", "variable", "enum",
                }:
                    name = member.findtext("qualifiedname") or f"{scope}::{member.findtext('name')}"
                    members.add((name, member.findtext("argsstring")))
    return len(types) + len(members)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Checkout that produced the install")
    parser.add_argument("prefix", type=Path, help="Install prefix")
    args = parser.parse_args()
    source = args.source.resolve()
    prefix = args.prefix.resolve()
    exports = list(prefix.glob("**/cmake/vkexec/vkexecTargets.cmake"))
    if len(exports) != 1:
        parser.error("Expected one installed vkexecTargets.cmake")
    targets = re.findall(r"^add_library\((vkexec::\S+)", exports[0].read_text(), re.MULTILINE)
    print("Targets:", ", ".join(sorted(targets)))
    print("Module, Installed headers, API headers, Public declarations, C++ lines")
    with TemporaryDirectory() as output:
        for directory in sorted((prefix / "include").glob("vkexec*")):
            module = directory.name
            installed = sorted(directory.rglob("*.hpp"))
            public = [path for path in installed if not {"detail", "common"} & set(path.relative_to(directory).parts)]
            files = [path for tree in ("src", "include") for path in (source / tree / module).rglob("*")
                     if path.suffix in {".hpp", ".cpp"}]
            lines = sum(len(path.read_bytes().splitlines()) for path in files)
            declarations = public_declarations(public, Path(output) / module)
            print(f"{module}, {len(installed)}, {len(public)}, {declarations}, {lines}")


if __name__ == "__main__":
    main()
