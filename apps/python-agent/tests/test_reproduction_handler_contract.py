import inspect

from internal.handler.handler import resolve_selected_paper_upload, setup_routes


def test_selected_paper_requires_one_explicit_owner_scoped_upload():
    owner_rows = [
        {
            "file_id": "wf-paper",
            "document_id": "doc-paper",
            "kind": "upload",
            "user_id": "alice",
        },
        {
            "file_id": "wf-report",
            "document_id": "",
            "kind": "report",
            "user_id": "alice",
        },
    ]

    assert resolve_selected_paper_upload(owner_rows, []) == []
    assert resolve_selected_paper_upload(owner_rows, ["foreign-doc"]) == []
    assert resolve_selected_paper_upload(owner_rows, ["doc-paper"]) == [owner_rows[0]]
    assert resolve_selected_paper_upload(owner_rows, ["wf-paper"]) == [owner_rows[0]]
    assert resolve_selected_paper_upload(owner_rows, ["wf-report"]) == []


def test_reproduction_routes_keep_execution_explicit_and_owner_scoped():
    source = inspect.getsource(setup_routes)

    assert '@app.post("/api/reproduction/tasks", status_code=202)' in source
    assert 'require_auth=True' in source
    assert 'commands=req.commands' in source
    assert 'confirm_execution=req.confirm_execution' in source
    assert 'paper_reproduction_service.submit,' in source
    assert 'resolve_selected_paper_upload(source_rows, req.selected_document_ids)' in source
    assert 'PAPER_REPRODUCTION_KIND: paper_reproduction_service' in source
    assert '"paper_reproduction_worker_enabled"' in source
