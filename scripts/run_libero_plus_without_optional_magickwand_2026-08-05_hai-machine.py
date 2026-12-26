#!/usr/bin/env python3
from __future__ import annotations

import runpy
import sys
import types


def install_optional_wand_fallback() -> None:
    try:
        from wand.api import library  # noqa: F401

        return
    except (ImportError, OSError):
        for name in tuple(sys.modules):
            if name == "wand" or name.startswith("wand."):
                del sys.modules[name]

    class UnavailableFunction:
        argtypes: tuple[object, ...] = ()

        def __call__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            raise RuntimeError(
                "LIBERO motion-blur augmentation requires the optional MagickWand library"
            )

    class UnavailableWandImage:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            raise RuntimeError(
                "LIBERO motion-blur augmentation requires the optional MagickWand library"
            )

    package = types.ModuleType("wand")
    package.__path__ = []
    api = types.ModuleType("wand.api")
    api.library = types.SimpleNamespace(MagickMotionBlurImage=UnavailableFunction())
    image = types.ModuleType("wand.image")
    image.Image = UnavailableWandImage
    sys.modules.update({"wand": package, "wand.api": api, "wand.image": image})


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_libero_plus_without_optional_magickwand.py SCRIPT [ARGS ...]")
    target = sys.argv[1]
    sys.argv = [target, *sys.argv[2:]]
    install_optional_wand_fallback()
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
