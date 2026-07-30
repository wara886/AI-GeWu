import inspect
import threading
from types import SimpleNamespace


def test_uploaded_document_listing_excludes_shared_rows():
    from internal.infra.infra import Infrastructure

    class Cursor:
        query = ""
        params = ()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            type(self).query = query
            type(self).params = params or ()

        def fetchall(self):
            return []

    class PG:
        def cursor(self):
            return Cursor()

    inf = Infrastructure.__new__(Infrastructure)
    inf._pg = PG()

    assert inf.list_uploaded_documents(owner_id="user-7") == []
    assert "owner_id = %s" in Cursor.query
    assert "IN ('shared'" not in Cursor.query
    assert Cursor.params[0] == "user-7"


def test_agent_document_tools_pass_active_owner_to_every_listing():
    from internal.agent.agent import UnifiedAgent

    calls = []

    class Infra:
        def list_documents(self, *, limit, owner_id):
            calls.append(("documents", owner_id, limit))
            return []

        def list_uploaded_documents(self, *, limit, owner_id):
            calls.append(("uploads", owner_id, limit))
            return []

        def list_rag_documents(self, *, limit, owner_id):
            calls.append(("rag", owner_id, limit))
            return []

    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent.inf = Infra()
    agent._request_local = threading.local()
    agent._request_local.user_id = "owner-42"

    result = agent._tool_list_documents({"limit": 5})

    assert '"count": 0' in result
    assert calls == [
        ("documents", "owner-42", 5),
        ("uploads", "owner-42", 5),
        ("rag", "owner-42", 5),
    ]


def test_document_routes_require_auth_and_scope_artifacts():
    from internal.handler.handler import setup_routes

    source = inspect.getsource(setup_routes)
    assert 'async def documents_list(limit: int = 50, authorization:' in source
    assert 'list_documents, limit=bounded_limit, owner_id=owner' in source
    assert 'list_uploaded_documents, limit=bounded_limit, owner_id=owner' in source
    assert 'list_documents, limit=bounded, owner_id=owner' in source
    assert 'created_by=owner' in source

