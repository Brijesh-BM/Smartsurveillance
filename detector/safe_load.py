""".pt files are Python pickles and can run code when loaded. Before loading a
downloaded model, check which Python objects it asks to import, without
loading it. Only PyTorch / Ultralytics / NumPy building blocks are allowed.
"""

import pickletools
import zipfile

from .errors import DetectionError

ALLOWED_PREFIXES = ("torch", "ultralytics.", "collections.", "numpy.")
ALLOWED_EXACT = {"__builtin__.set", "builtins.set", "_codecs.encode"}


def check_checkpoint(path):
    """Raise DetectionError if the file imports anything unexpected."""
    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as error:
        raise DetectionError(f"Not a valid model file: {path} ({error})") from error
    imports = set()
    with archive:
        for name in archive.namelist():
            if not name.endswith(".pkl"):
                continue
            strings = []
            for opcode, argument, _ in pickletools.genops(archive.read(name)):
                if opcode.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
                    strings.append(argument)
                elif opcode.name == "GLOBAL":
                    imports.add(argument.replace(" ", "."))
                elif opcode.name == "STACK_GLOBAL" and len(strings) >= 2:
                    imports.add(f"{strings[-2]}.{strings[-1]}")
    unexpected = sorted(i for i in imports
                        if not i.startswith(ALLOWED_PREFIXES) and i not in ALLOWED_EXACT)
    if unexpected:
        raise DetectionError(
            f"Refusing to load {path}: it would import {', '.join(unexpected)}"
        )
