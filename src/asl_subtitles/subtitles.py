"""Turns a noisy stream of per-frame predictions into stable subtitle text.

Rules (all frame counts assume ~24 fps; everything is configurable):

* A letter is committed after being the top prediction for ``hold_frames``
  consecutive frames — so momentary misreads never reach the captions.
* After a commit the same letter is refractory: repeat it by relaxing the
  hand or holding through ``repeat_frames`` (for double letters like "LL").
* No hand in frame for ``space_frames`` ends the word (inserts a space).
* Motion signs (e.g. a recorded "hello") commit as whole words immediately,
  with a cooldown so a single wave doesn't fire five times.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional


@dataclass
class SubtitleConfig:
    hold_frames: int = 10        # frames a letter must persist to commit
    repeat_frames: int = 26      # extra hold to type a double letter
    space_frames: int = 20       # hand absent -> word break
    sign_cooldown_s: float = 1.6  # min seconds between motion-sign commits
    max_chars: int = 200         # transcript kept in memory for display


@dataclass
class SubtitleEngine:
    config: SubtitleConfig = field(default_factory=SubtitleConfig)

    _candidate: Optional[str] = None
    _candidate_frames: int = 0
    _last_committed: Optional[str] = None
    _frames_since_commit: int = 0
    _no_hand_frames: int = 0
    _last_sign_time: float = 0.0
    _chars: Deque[str] = field(default_factory=deque)
    _dirty: bool = False

    # ------------------------------------------------------------------ input

    def push_letter(self, label: Optional[str]) -> None:
        """Feed the top static prediction for this frame (None = no hand)."""
        if label is None:
            self._no_hand_frames += 1
            self._candidate = None
            self._candidate_frames = 0
            if self._no_hand_frames == self.config.space_frames:
                self._append(" ")
                self._last_committed = None
            return

        self._no_hand_frames = 0
        self._frames_since_commit += 1

        if label != self._candidate:
            self._candidate = label
            self._candidate_frames = 0
        self._candidate_frames += 1

        if label == self._last_committed:
            # Double letters need a longer, deliberate hold.
            if self._candidate_frames >= self.config.repeat_frames:
                self._commit(label)
        elif self._candidate_frames >= self.config.hold_frames:
            self._commit(label)

    def push_sign(self, label: str) -> bool:
        """Feed a matched motion sign. Returns True if it was committed."""
        now = time.monotonic()
        if now - self._last_sign_time < self.config.sign_cooldown_s:
            return False
        self._last_sign_time = now
        if self._chars and self._chars[-1] != " ":
            self._append(" ")
        self._append(f"{label} ")
        self._last_committed = None
        return True

    def backspace(self) -> None:
        if self._chars:
            self._chars.pop()
            self._dirty = True

    def clear(self) -> None:
        self._chars.clear()
        self._candidate = None
        self._candidate_frames = 0
        self._last_committed = None
        self._dirty = True

    # ------------------------------------------------------------------ output

    @property
    def text(self) -> str:
        return "".join(self._chars).strip()

    @property
    def current_word(self) -> str:
        return "".join(self._chars).rpartition(" ")[2]

    def consume_dirty(self) -> bool:
        """True once per change — lets the GUI update only when needed."""
        d = self._dirty
        self._dirty = False
        return d

    @property
    def pending(self) -> Optional[str]:
        """The letter currently being held (for a progress hint in the UI)."""
        if self._candidate and self._candidate_frames >= 3:
            return self._candidate
        return None

    @property
    def pending_progress(self) -> float:
        if self._candidate is None:
            return 0.0
        needed = (self.config.repeat_frames
                  if self._candidate == self._last_committed
                  else self.config.hold_frames)
        return min(self._candidate_frames / needed, 1.0)

    # ------------------------------------------------------------------ internal

    def _commit(self, label: str) -> None:
        if label == "del":  # control sign: delete last character
            if self._chars:
                self._chars.pop()
                self._dirty = True
        elif label == "space":  # control sign: word break
            self._append(" ")
        elif len(label) == 1:
            self._append(label)
        else:  # multi-char labels (e.g. "I love you") behave like words
            if self._chars and self._chars[-1] != " ":
                self._append(" ")
            self._append(f"{label} ")
        self._last_committed = label
        self._candidate_frames = 0
        self._frames_since_commit = 0

    def _append(self, s: str) -> None:
        for ch in s:
            if ch == " " and (not self._chars or self._chars[-1] == " "):
                continue
            self._chars.append(ch)
        while len(self._chars) > self.config.max_chars:
            self._chars.popleft()
        self._dirty = True
