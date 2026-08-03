import pytest

from internal.services import (
    AccountDeletionError,
    AccountLifecycleService,
    ActiveAccountRunsError,
)


class Infrastructure:
    def __init__(self, runs=None, deleted=True):
        self.runs = list(runs or [])
        self.deleted = deleted
        self.deleted_owners = []

    def list_background_runs(self, owner, limit):
        assert limit == 200
        return [dict(row, owner=owner) for row in self.runs]

    def delete_user_account(self, owner):
        self.deleted_owners.append(owner)
        return self.deleted


class Workspace:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.deleted = []

    def list(self, *, owner_id, limit):
        assert limit == 200
        return [{"file_id": "file-1", "owner_id": owner_id}]

    def delete(self, file_id, *, owner_id):
        self.deleted.append((file_id, owner_id))


class Purger:
    def __init__(self):
        self.owners = []

    def purge_user(self, owner):
        self.owners.append(owner)


def service(infrastructure=None, workspace=None):
    paper = Purger()
    skills = Purger()
    cleared = []
    lifecycle = AccountLifecycleService(
        infrastructure or Infrastructure(),
        workspace or Workspace(),
        paper,
        skills,
        clear_profile=cleared.append,
    )
    return lifecycle, paper, skills, cleared


def test_delete_account_cleans_owned_resources_before_profile():
    infrastructure = Infrastructure()
    workspace = Workspace()
    lifecycle, paper, skills, cleared = service(infrastructure, workspace)

    lifecycle.delete_account("alice")

    assert workspace.deleted == [("file-1", "alice")]
    assert paper.owners == ["alice"]
    assert skills.owners == ["alice"]
    assert infrastructure.deleted_owners == ["alice"]
    assert cleared == ["alice"]


def test_delete_account_refuses_active_runs_without_cleanup():
    infrastructure = Infrastructure(runs=[{"status": "running"}])
    workspace = Workspace()
    lifecycle, paper, skills, cleared = service(infrastructure, workspace)

    with pytest.raises(ActiveAccountRunsError):
        lifecycle.delete_account("alice")

    assert workspace.deleted == []
    assert paper.owners == []
    assert skills.owners == []
    assert infrastructure.deleted_owners == []
    assert cleared == []


def test_delete_account_does_not_clear_profile_when_database_deletion_fails():
    infrastructure = Infrastructure(deleted=False)
    lifecycle, _paper, _skills, cleared = service(infrastructure, Workspace(enabled=False))

    with pytest.raises(AccountDeletionError):
        lifecycle.delete_account("alice")

    assert cleared == []
