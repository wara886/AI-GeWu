from __future__ import annotations

from internal.domain import ACTIVE_ATTACHMENT_LIMIT, AttachmentContext, normalize_attachment_contexts


def test_attachment_context_infers_supported_types_and_repairs_legacy_document_label():
    assert AttachmentContext.from_mapping({"filename": "photo.png", "answer": "a"}).kind == "image"
    assert AttachmentContext.from_mapping({"filename": "voice.wav", "answer": "a"}).kind == "audio"
    assert AttachmentContext.from_mapping({"filename": "clip.mp4", "answer": "a"}).kind == "video"
    assert AttachmentContext.from_mapping({"kind": "image", "filename": "notes.md", "answer": "a"}).kind == "document"


def test_normalize_attachment_contexts_deduplicates_and_bounds_recent_items():
    contexts = [
        {"artifact_id": f"artifact-{index}", "filename": f"{index}.txt", "answer": f"v{index}"}
        for index in range(ACTIVE_ATTACHMENT_LIMIT + 2)
    ]
    contexts.append({
        "artifact_id": "artifact-9",
        "filename": "9.txt",
        "answer": "latest",
    })

    normalized = normalize_attachment_contexts(contexts)

    assert len(normalized) == ACTIVE_ATTACHMENT_LIMIT
    assert normalized[0]["artifact_id"] == "artifact-2"
    assert normalized[-1]["artifact_id"] == "artifact-9"
    assert normalized[-1]["answer"] == "latest"
