"""Build one procedural model in a fresh process. Never edit the published GLBs."""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageFilter

from gltf60 import Animation

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "characters"
OUTPUT = ROOT / "build"


def png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def screen_frames(crt):
    """Sample the image first, then lay stationary scanlines over the glass."""
    frames = []
    for i in range(round(60 * crt.COUNT / crt.RATE)):
        frame = Image.new("RGBA", crt.SIZE)
        displays = crt.displays(i * crt.RATE / 60)
        for box, display, rows in zip(crt.BOXES, displays, crt.LINES, strict=True):
            a, b, c, d = crt.area(box, crt.SIZE)
            tile = display.resize((c - a, d - b), Image.Resampling.LANCZOS)
            tile = tile.filter(ImageFilter.UnsharpMask(radius=.75, percent=115, threshold=2))
            frame.paste(crt.scanlines(tile, rows), (a, b))
        frames.append(png(frame))
    return frames


def generate(folder):
    """Each character owns local modules with matching names."""
    sys.path.insert(0, str(folder))
    if (folder / "recipe.py").is_file():
        from recipe import generate as recipe
        return recipe()

    import editable
    import materials
    import motion
    from motion import score

    name = folder.name
    if name in {"glurp", "tollgate", "valehart", "vesper"}:
        model = motion.model
    else:
        from sculpt import model

    mesh = model(0)
    if name == "croakem":
        frames, clips, _ = score([mesh, model(1), model(2)])
    elif name == "resonator":
        frames, clips, _ = score(mesh)
    else:
        frames, clips, _ = score()

    panels = []
    if name == "marrow":
        eyes = list(materials.display(16))
        texture = materials.atlas("default", eyes[0])
        raw = editable.glb(mesh, frames, clips, texture, eyes)
        panels = [png(im) for im in materials.display(60)]
    else:
        if name == "valehart":
            texture = {skin: materials.atlas(skin) for skin in materials.SKINS}
        else:
            texture = materials.atlas("default")
        if (folder / "crt.py").exists():
            import crt
            texture = crt.fallback(texture)
            panels = screen_frames(crt)
        raw = editable.glb(mesh, frames, clips, texture)
    return raw, panels


def build(name):
    source = SOURCES / name
    raw, panels = generate(source)
    actor = Animation(raw)
    OUTPUT.mkdir(exist_ok=True)
    target = OUTPUT / (name + ".glb")
    with TemporaryDirectory(dir=OUTPUT) as scratch:
        candidate = Path(scratch) / target.name
        if actor.d.get("extras", {}).get("sampleRate") == 60 and not panels:
            candidate.write_bytes(raw)
        else:
            actor.export(candidate, panels)
        if (source / "finish.py").exists():
            from finish import polish
            candidate.write_bytes(polish(Animation(candidate.read_bytes())))
        exported = Animation(candidate.read_bytes())
        if not exported.acts or not exported.d.get("meshes"):
            raise ValueError("Missing animation or geometry")
        candidate.replace(target)
    print(f"{target.name}   {len(exported.acts)} clips   {target.stat().st_size:,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", help="character folder name")
    parser.add_argument("--list", action="store_true", help="show available names")
    parser.add_argument("--all", action="store_true", help="rebuild in separate processes")
    args = parser.parse_args()
    names = sorted(p.name for p in SOURCES.iterdir()
                   if p.is_dir() and ((p / "editable.py").is_file() or (p / "recipe.py").is_file()))
    if args.list:
        print("\n".join(names))
    elif args.all:
        for name in names:
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), name], check=True)
    elif args.name in names:
        build(args.name)
    else:
        parser.error("Choose a character from --list or use --all")


if __name__ == "__main__":
    main()
