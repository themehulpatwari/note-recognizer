"""noterec — real-time monophonic musical note recognition.

Kept intentionally light: importing the package must not pull in the
microphone backend (sounddevice), so the DSP and note-naming code can be
imported and tested without any audio hardware installed.
"""

__version__ = "0.1.0"
