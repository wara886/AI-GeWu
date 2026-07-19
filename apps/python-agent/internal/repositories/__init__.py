"""Persistence boundaries used by application services and runtimes."""

from .snapshots import InfrastructureSnapshotRepository, SnapshotRepository

__all__ = ["InfrastructureSnapshotRepository", "SnapshotRepository"]
