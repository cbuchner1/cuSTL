# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

"""Mirror the public headers into a Doxygen-friendly staging tree.

Doxygen determines the language of a file from its extension. cuSTL's public
headers are intentionally extensionless, so this step copies them with an
additional .hpp suffix before Doxygen parses them. The generated tree is only a
documentation input; it is not part of the public include interface.
"""

from pathlib import Path
import shutil


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    source = root / "include" / "cu_stl"
    target = root / "build" / "docs" / "doxygen-input" / "cu_stl"

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    for source_file in sorted(source.rglob("*")):
        if not source_file.is_file():
            continue
        relative = source_file.relative_to(source)
        destination = target / relative
        if not source_file.suffix:
            destination = destination.with_name(destination.name + ".hpp")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, destination)

    # vector<bool> is a public specialization defined in detail/vector_bool.hpp.
    # Keep it in the API while hiding the rest of the detail implementation.
    shutil.copy2(source / "detail" / "vector_bool.hpp",
                 target / "vector_bool.hpp")


if __name__ == "__main__":
    main()
