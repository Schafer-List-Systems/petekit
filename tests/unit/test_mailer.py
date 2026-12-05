"""Unit tests for Mailer -- draft composition and the header guard."""

from __future__ import annotations

import json
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.connectivity.mailer import Mailer, _build_email_message

DRAFT_SCOPE = "email:box/OUTBOX"
SMTP = {"sender": "me@example.com", "host": "smtp.example.com", "port": 587}


@pytest.fixture
def mailer():
    return Mailer()


async def _make_draft(mailer, name: str, header: dict, body: str | None = "hi there") -> None:
    await mailer.create_buffer(f"{DRAFT_SCOPE}/{name}/header", text=json.dumps(header))
    if body is not None:
        await mailer.create_buffer(f"{DRAFT_SCOPE}/{name}/body", text=body)


class TestConstruction:
    def test_doc_buffer_seeded(self, mailer):
        assert mailer.get_buffer("doc/mailer") is not None


class TestHeaderGuard:
    async def test_invalid_json_header_rejected(self, mailer):
        result = await mailer.create_buffer(f"{DRAFT_SCOPE}/d1/header", text="not json")

        assert not result["ok"]
        assert "JSON" in result["error"]


class TestBuildEmailMessage:
    async def test_missing_header_is_error(self, mailer):
        result = _build_email_message(mailer, "no_such_draft", SMTP)

        assert isinstance(result, str)
        assert "no header buffer" in result

    async def test_header_without_to_rejected_at_write_time(self, mailer):
        result = await mailer.create_buffer(
            f"{DRAFT_SCOPE}/d1/header",
            text=json.dumps({"subject": "hi", "status": "draft"}),
        )

        assert not result["ok"]
        assert "non-empty 'to'" in result["error"]

    async def test_missing_sender_is_error(self, mailer):
        await _make_draft(mailer, "d1", {"to": "you@example.com", "subject": "hi", "status": "draft"})

        result = _build_email_message(mailer, "d1", {})

        assert isinstance(result, str)
        assert "sender" in result

    async def test_composes_plain_text_message(self, mailer):
        header = {"to": "you@example.com", "subject": "Hello", "status": "draft"}
        await _make_draft(mailer, "d1", header, body="plain body")

        result = _build_email_message(mailer, "d1", SMTP)

        assert not isinstance(result, str)
        assert result["From"] == "me@example.com"
        assert result["To"] == "you@example.com"
        assert result["Subject"] == "Hello"
        assert "plain body" in result.get_content()

    async def test_composes_html_body_when_only_html_present(self, mailer):
        header = {"to": "you@example.com", "subject": "Hello", "status": "draft"}
        await _make_draft(mailer, "d1", header, body=None)
        await mailer.create_buffer(f"{DRAFT_SCOPE}/d1/html", text="<p>rich</p>")

        result = _build_email_message(mailer, "d1", SMTP)

        assert not isinstance(result, str)
        assert "<p>rich</p>" in result.get_content()

    async def test_cc_and_bcc_are_included(self, mailer):
        header = {
            "to": "you@example.com",
            "cc": "a@example.com, b@example.com",
            "bcc": "c@example.com",
            "subject": "Hello",
            "status": "draft",
        }
        await _make_draft(mailer, "d1", header)

        result = _build_email_message(mailer, "d1", SMTP)

        assert not isinstance(result, str)
        assert result["Cc"] == "a@example.com, b@example.com"
        assert result["Bcc"] == "c@example.com"

    async def test_attachments_are_added(self, mailer):
        header = {"to": "you@example.com", "subject": "Hello", "status": "draft", "attachments": ["data.txt"]}
        await _make_draft(mailer, "d1", header)
        await mailer.create_buffer(f"{DRAFT_SCOPE}/d1/attachments/data.txt", text="file content")

        result = _build_email_message(mailer, "d1", SMTP)

        assert not isinstance(result, str)
        names = [part.get_filename() for part in result.walk() if part.get_filename()]
        assert names == ["data.txt"]
