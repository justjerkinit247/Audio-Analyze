from __future__ import annotations

import argparse
from pathlib import Path

from .asmo_engine import ASMOEngine
from .timeline_exporter import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="ASMO lyric/audio motion sync tools")
    parser.add_argument("--lyrics", required=True)

    parser.add_argument('--audio', type=Path, help='Source recording for beat and onset detection')
    parser.add_argument('--output', type=Path, help='Save the complete motion timeline as JSON')
    args = parser.parse_args()

    engine = ASMOEngine()
    timeline = engine.generate_timeline(lyric_path=args.lyrics, audio_path=args.audio)

    if args.output:
        write_json(args.output, timeline)
        print(args.output.resolve())

    print("ASMO timeline created.")
    print(f"Events: {len(timeline.get('events', []))}")
    print(Path(args.lyrics).resolve())


if __name__ == "__main__":
    main()
