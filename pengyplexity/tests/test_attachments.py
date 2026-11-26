"""Tests for :mod:`pengyplexity.core.attachments`.

The composer's paperclip posts files with the question; these tests cover the
server half — safe storage inside the workspace, size/count refusal, and the
prompt/vision context the turn is built from. All offline: the files are
in-memory fakes and the image is a tiny PNG made with Pillow.
"""

from __future__ import annotations

import io

import pytest

from pengyplexity.core.attachments import (
    AttachmentError,
    prepare_attachment_context,
    save_uploaded_files,
)


class FakeUpload:
    """The slice of Flask's FileStorage the saver uses."""

    def __init__(self, filename, data: bytes, content_type="application/octet-stream"):
        self.filename = filename
        self.content_type = content_type
        self._data = data

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            return self._data
        return self._data[:size]


def _png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (6, 4), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


class TestSaveUploadedFiles:
    def test_saves_markdown_into_uploads(self, tmp_path):
        saved = save_uploaded_files(
            tmp_path, [FakeUpload("notes.md", b"# Hello\n", "text/markdown")]
        )

        assert len(saved) == 1
        att = saved[0]
        assert att.filename == "notes.md"
        assert att.path == "uploads/notes.md"
        assert att.kind == "text"
        assert (tmp_path / "uploads" / "notes.md").read_bytes() == b"# Hello\n"

    def test_sanitises_path_traversal(self, tmp_path):
        saved = save_uploaded_files(tmp_path, [FakeUpload("../../etc/passwd", b"x")])

        # The separators are folded into the name; the file can only ever
        # land inside uploads/.
        assert saved[0].path == "uploads/" + saved[0].filename
        assert "/" not in saved[0].filename and ".." not in saved[0].filename
        assert (tmp_path / "uploads" / saved[0].filename).exists()
        assert not (tmp_path / "passwd").exists()

    def test_duplicate_names_are_suffixed(self, tmp_path):
        saved = save_uploaded_files(
            tmp_path,
            [FakeUpload("a.txt", b"one"), FakeUpload("a.txt", b"two")],
        )

        assert [a.filename for a in saved] == ["a.txt", "a-2.txt"]
        assert (tmp_path / "uploads" / "a-2.txt").read_bytes() == b"two"

    def test_image_is_classified_by_suffix(self, tmp_path):
        saved = save_uploaded_files(
            tmp_path, [FakeUpload("shot.png", _png(), "application/octet-stream")]
        )
        assert saved[0].kind == "image"
        assert saved[0].mime == "image/png"

    def test_unknown_extension_is_a_plain_file(self, tmp_path):
        saved = save_uploaded_files(tmp_path, [FakeUpload("archive.bin", b"\x00\x01")])
        assert saved[0].kind == "file"

    def test_no_files_is_empty(self, tmp_path):
        assert save_uploaded_files(tmp_path, []) == []

    def test_too_many_files_is_refused(self, tmp_path):
        files = [FakeUpload(f"{i}.txt", b"x") for i in range(3)]
        with pytest.raises(AttachmentError, match="Too many"):
            save_uploaded_files(tmp_path, files, max_files=2)

    def test_too_large_is_refused(self, tmp_path):
        big = FakeUpload("big.txt", b"x" * 2048)
        with pytest.raises(AttachmentError, match="larger than"):
            save_uploaded_files(tmp_path, [big], max_file_mb=0.001)
        # Nothing half-written.
        assert not (tmp_path / "uploads" / "big.txt").exists()

    def test_classification_uses_content_type_when_suffix_is_odd(self, tmp_path):
        saved = save_uploaded_files(
            tmp_path, [FakeUpload("data", b"{}", "application/json")]
        )
        assert saved[0].kind == "file"  # no text/* content type, no known suffix


# ---------------------------------------------------------------------------
# Context for the turn
# ---------------------------------------------------------------------------


class TestPrepareAttachmentContext:
    def test_no_attachments_is_a_noop(self, tmp_path):
        text, images = prepare_attachment_context(tmp_path, None)
        assert text == ""
        assert images == []

    def test_text_is_inlined_and_manifested(self, tmp_path):
        saved = save_uploaded_files(tmp_path, [FakeUpload("notes.md", b"# Plant\nwater")])
        text, images = prepare_attachment_context(tmp_path, [a.to_dict() for a in saved])

        assert "uploads/notes.md" in text
        assert "# Plant\nwater" in text
        assert images == []

    def test_long_text_is_truncated_with_a_pointer(self, tmp_path):
        saved = save_uploaded_files(tmp_path, [FakeUpload("big.txt", b"x" * 20_000)])
        text, _images = prepare_attachment_context(
            tmp_path, [a.to_dict() for a in saved]
        )

        assert "use read_file for the rest" in text
        assert len(text) < 20_000

    def test_image_becomes_a_pending_image(self, tmp_path):
        saved = save_uploaded_files(tmp_path, [FakeUpload("shot.png", _png())])
        text, images = prepare_attachment_context(tmp_path, [a.to_dict() for a in saved])

        assert "uploads/shot.png" in text
        assert "read_image" in text
        assert len(images) == 1
        assert images[0].mime == "image/jpeg"
        assert images[0].b64

    def test_undecodable_image_degrades_to_a_note(self, tmp_path):
        saved = save_uploaded_files(tmp_path, [FakeUpload("fake.png", b"not a png")])
        text, images = prepare_attachment_context(tmp_path, [a.to_dict() for a in saved])

        assert images == []
        assert "could not be decoded" in text

    def test_missing_file_degrades_to_a_note(self, tmp_path):
        text, images = prepare_attachment_context(
            tmp_path,
            [{"filename": "gone.txt", "path": "uploads/gone.txt", "kind": "text", "size": 3}],
        )
        assert images == []
        assert "missing on disk" in text
