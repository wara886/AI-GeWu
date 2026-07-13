# A4 Skill Lifecycle Report

Run date: 2026-07-13

## Result

Both pinned Anthropic skills passed their full lifecycle in 35.5 seconds.

| Skill | Bytes | SHA256 | Active trace | Disabled trace |
| --- | ---: | --- | --- | --- |
| Frontend Design | 8,260 | `1608ea77fbb6fc30d13a97d12cfa8ebf31358d40f0dd97beed24829d6b3f45dd` | `anthropic-frontend-design` | Empty |
| Doc Co-authoring | 15,815 | `2e47d78846faeea4a56e9809c52700087a15a2155a3f293a3efbaded81398ef4` | `anthropic-doc-coauthoring` | Empty |

Both files came from commit
`9d2f1ae187231d8199c64b5b762e1bdf2244733d` of
`https://github.com/anthropics/skills`.

## What Was Proved

- Marketplace entries are installable and pinned.
- Downloaded `SKILL.md` files match their local SHA256 manifests.
- Real `/api/chat` requests expose the expected skill in `skill_traces`.
- Disabling removes the skill from the next request's trace.
- Test cleanup restores pre-existing installations and enabled states.
- Uninstall now removes the local directory instead of leaving stale files.

The smoke does not prove that every model response is stylistically perfect. It
proves that installation, progressive loading, trace visibility, disable, and
uninstall behavior are deterministic and auditable.
