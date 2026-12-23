"""Explicit, append-only shared-directory reviews. No watchers or media access."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from uuid import uuid4

from .file_identity import is_plain_file, path_matches_descriptor, same_file_state
from .movie_model_plan import _object_no_duplicates
from .project_review import INVALID, LIMIT, Review, _digest, _valid_text, merged_notes

FOLDER_ERROR = 'Choose an accessible folder. Links and non-directory targets are not supported.'
NOTHING = 'Enter a reviewer name and add your comments or resolve an existing note first.'
DAMAGED = 'Invalid or changed review file for this version. Nothing was merged.'
TOO_LARGE = 'Shared review limits exceeded. Use a separate folder for this version.'
SCHEMA = 'cutcat-shared-review-v1'
MAX_PACKETS = 256
MAX_TOTAL = 16 * 1024 * 1024


def _folder(value):
    raw = os.fspath(value)
    if (not isinstance(raw,str) or '://' in raw or raw.replace('/','\\').startswith(('\\\\?\\','\\\\.\\'))
            or '..' in Path(raw).parts or not Path(raw).is_absolute()):
        raise ValueError(FOLDER_ERROR)
    folder = Path(raw)
    st = folder.lstat()
    if not stat.S_ISDIR(st.st_mode) or getattr(st,'st_file_attributes',0) & 0x400:
        raise ValueError(FOLDER_ERROR)
    return folder


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError


def _key(review, note):
    return _digest([review.version_id, note.frame, note.author, note.text])


def _prefix(review):
    return f'cutcat-{review.version_id[:24]}-'


@dataclass(frozen=True)
class Publication:
    publisher: str
    own: Review
    resolved: tuple[str, ...]

    @classmethod
    def prepare(cls, review, publisher):
        if not _valid_text(publisher,48) or publisher != publisher.strip():
            raise ValueError(NOTHING)
        own = tuple(n for n in review.notes if n.author == publisher)
        # A collaborator may resolve someone else's note. Exchange its opaque
        # ID only, never re-publish another person's private comment body.
        resolved = tuple(_key(review,n) for n in review.notes if n.author != publisher and n.resolved)
        if not own and not resolved:
            raise ValueError(NOTHING)
        return cls(publisher, replace(review,notes=own), resolved)

    def publish(self, folder, cancel=None):
        _check(cancel)
        root = _folder(folder)
        packet = {'schema':SCHEMA, 'publisher':self.publisher, 'review':json.loads(self.own.encode()),
                  'resolved':self.resolved}
        raw = json.dumps(packet, ensure_ascii=False, separators=(',',':')).encode('utf-8')
        if len(raw)>LIMIT:
            raise ValueError(TOO_LARGE)
        # Keep names independent of user-entered text. Only complete and
        # uniquely named files are visible to scanners, including on Windows.
        name = _prefix(self.own)+_digest(self.publisher)[:12]+'-'+uuid4().hex+'.review.json'
        final = root / name
        with tempfile.NamedTemporaryFile(dir=root,prefix='.cutcat-',suffix='.tmp',delete=False) as stream:
            staged = Path(stream.name)
            try:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.close()
                staged.unlink(missing_ok=True)
                raise
        try:
            if cancel is not None and hasattr(cancel,'begin_publication'):
                cancel.begin_publication()
            else:
                _check(cancel)
            if os.name == 'nt':
                os.rename(staged,final)
            else:
                os.link(staged,final)
        finally:
            staged.unlink(missing_ok=True)
        return final


def _read_packet(path, expected, publisher_tag, budget):
    state = path.lstat()
    if not is_plain_file(state):
        raise ValueError(DAMAGED)
    if state.st_size > min(LIMIT, budget):
        raise ValueError(TOO_LARGE)
    with path.open('rb') as stream:
        fd = os.fstat(stream.fileno())
        if not path_matches_descriptor(state,fd):
            raise ValueError(DAMAGED)
        raw = stream.read(min(LIMIT,budget)+1)
        if (len(raw)!=state.st_size or not same_file_state(fd,os.fstat(stream.fileno()))
                or not same_file_state(state,path.lstat())):
            raise ValueError(DAMAGED)
    try:
        packet = json.loads(raw.decode('utf-8'),object_pairs_hook=_object_no_duplicates)
        if (not isinstance(packet,dict) or set(packet) != {'schema','publisher','review','resolved'}
                or packet['schema'] != SCHEMA):
            raise ValueError
        actor = packet['publisher']
        if not _valid_text(actor,48) or actor != actor.strip() or _digest(actor)[:12] != publisher_tag:
            raise ValueError
        review = Review.decode(json.dumps(packet['review'], ensure_ascii=False).encode('utf-8'))
        resolved = packet['resolved']
        if (review.version_id != expected.version_id or any(n.author != actor for n in review.notes)
                or type(resolved) is not list or len(resolved)>2000
                or any(type(value) is not str or not re.fullmatch('[a-f0-9]{64}',value) for value in resolved)
                or not (review.notes or resolved)):
            raise ValueError
        return Publication(actor,review,tuple(resolved)), len(raw)
    except (ValueError, TypeError, RecursionError, AttributeError, KeyError):
        raise ValueError(DAMAGED) from None


@dataclass(frozen=True)
class MergePreview:
    review: Review
    files: int
    participants: int
    added: int
    closed: int
    duplicate_count: int
    orphan_resolutions: int


def preview(folder, current, cancel=None):
    """Untrusted packet validation finishes before any UI or project update."""
    _check(cancel)
    root = _folder(folder)
    prefix = _prefix(current)
    candidates = []
    with os.scandir(root) as entries:
        for number,entry in enumerate(entries):
            _check(cancel)
            if number >= 10000:
                raise ValueError(TOO_LARGE)
            if not entry.name.startswith(prefix) or not entry.name.endswith('.review.json'):
                continue
            match = re.fullmatch(r'([0-9a-f]{12})-[0-9a-f]{32}\.review\.json',entry.name[len(prefix):])
            if not match:
                raise ValueError(DAMAGED)
            candidates.append((entry.name,match[1]))
            if len(candidates)>MAX_PACKETS:
                raise ValueError(TOO_LARGE)
    notes = list(current.notes)
    participants, resolved = set(), set()
    budget = MAX_TOTAL
    for name, publisher_tag in sorted(candidates):
        _check(cancel)
        part, size = _read_packet(root / name,current,publisher_tag,budget)
        budget -= size
        notes.extend(part.own.notes)
        resolved.update(part.resolved)
        participants.add(part.publisher)
    _check(cancel)
    unique = merged_notes(notes)
    before = {_key(current,n):n for n in current.notes}
    remaining = set(resolved)
    merged = []
    closed = 0
    for note in unique:
        key = _key(current,note)
        if key in resolved:
            note = replace(note,resolved=True)
            remaining.discard(key)
        if key in before and note.resolved and not before[key].resolved:
            closed += 1
        merged.append(note)
    if len(merged)>2000:
        raise ValueError(TOO_LARGE)
    review = replace(current,notes=tuple(merged))
    review.encode()
    return MergePreview(review,len(candidates),len(participants),len(merged)-len(current.notes),
                        closed,len(notes)-len(merged),len(remaining))
