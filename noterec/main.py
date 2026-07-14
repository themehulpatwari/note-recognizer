"""Real-time monophonic note recognition — the live loop that ties it together.

    mic -> frames -> Hann window -> YIN -> stabilize -> note name -> console
"""

import argparse

from . import config
from .audio_capture import AudioCapture, list_devices
from .note_names import frequency_to_note
from .refine import PitchStabilizer
from .windowing import apply_window, hann_window
from .yin import detect_pitch


def run(device=None):
    window = hann_window(config.N)
    stabilizer = PitchStabilizer()
    capture = AudioCapture(device=device)

    print(f"Listening at {config.FS} Hz  (frame {config.N}, hop {config.HOP}).")
    print("Play a note. Press Ctrl+C to stop.\n")
    try:
        for frame in capture.frames():
            f0 = detect_pitch(apply_window(frame, window))
            f0 = stabilizer.update(f0)
            note = frequency_to_note(f0)
            if note is None:
                line = "  ...listening..."
            else:
                line = f"  {note}   ({note.frequency:7.2f} Hz)"
            # \r rewrites the same console line so the note updates in place.
            print("\r" + line.ljust(48), end="", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.")


def main():
    parser = argparse.ArgumentParser(
        description="Real-time monophonic musical note recognition.")
    parser.add_argument("--device", type=int, default=None,
                        help="input device index (see --list-devices)")
    parser.add_argument("--list-devices", action="store_true",
                        help="list audio devices and exit")
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return
    run(device=args.device)


if __name__ == "__main__":
    main()
