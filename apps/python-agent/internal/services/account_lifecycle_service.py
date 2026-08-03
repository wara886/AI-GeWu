"""Application service for destructive account cleanup."""

from __future__ import annotations

from typing import Any, Callable


class ActiveAccountRunsError(RuntimeError):
    pass


class AccountDeletionError(RuntimeError):
    pass


class AccountLifecycleService:
    _ACTIVE_RUN_STATUSES = {"queued", "running", "cancel_requested"}

    def __init__(
        self,
        infrastructure: Any,
        workspace_repository: Any,
        paper_daily_runner: Any,
        skillhub: Any,
        *,
        clear_profile: Callable[[str], None],
    ) -> None:
        self.infrastructure = infrastructure
        self.workspace_repository = workspace_repository
        self.paper_daily_runner = paper_daily_runner
        self.skillhub = skillhub
        self.clear_profile = clear_profile

    def delete_account(self, owner_id: str) -> None:
        owner = str(owner_id or "").strip()
        if not owner:
            raise AccountDeletionError("missing account owner")

        list_runs = getattr(self.infrastructure, "list_background_runs", None)
        if callable(list_runs):
            rows = list_runs(owner, limit=200)
            if any(str(row.get("status") or "") in self._ACTIVE_RUN_STATUSES for row in rows):
                raise ActiveAccountRunsError("account has active background runs")

        if bool(getattr(self.workspace_repository, "enabled", False)):
            rows = self.workspace_repository.list(owner_id=owner, limit=200)
            for row in rows:
                file_id = str(row.get("file_id") or "")
                if file_id:
                    self.workspace_repository.delete(file_id, owner_id=owner)

        self.paper_daily_runner.purge_user(owner)
        self.skillhub.purge_user(owner)
        if not self.infrastructure.delete_user_account(owner):
            raise AccountDeletionError("account deletion was not confirmed")
        self.clear_profile(owner)
