# SkillHub Security And Usage

SkillHub adds task-specific instructions through progressive disclosure. It is
not an arbitrary Git clone or plugin execution system.

## Lifecycle

1. The marketplace exposes a curated allowlist of skill IDs.
2. Remote skills use a pinned Git commit and a `raw.githubusercontent.com`
   allowlist restricted to `anthropics/skills`.
3. Installation downloads only `SKILL.md`, rejects files over 64 KB, validates
   the front matter, and stores a SHA256 manifest.
4. An installed and enabled skill is loaded only when the current query matches
   one of its declared triggers.
5. The selected instructions are appended to prompt context; repository code is
   never cloned or executed.
6. The response includes `skill_traces` with skill ID, matched triggers, local
   path, and content size so the client can show why it was loaded.
7. Disable stops loading immediately. Uninstall removes both registry state and
   the local skill directory.

## Verified Open-Source Skills

| Skill | GitHub | Pinned commit | Verified behavior |
| --- | --- | --- | --- |
| Anthropic Frontend Design | `https://github.com/anthropics/skills/tree/main/skills/frontend-design` | `9d2f1ae187231d8199c64b5b762e1bdf2244733d` | Loaded for interface-design requests; absent after disable |
| Anthropic Doc Co-authoring | `https://github.com/anthropics/skills/tree/main/skills/doc-coauthoring` | `9d2f1ae187231d8199c64b5b762e1bdf2244733d` | Loaded for technical-document requests; absent after disable |

## API

```text
GET  /api/skills/marketplace
GET  /api/skills/installed
POST /api/skills/install    {"skill_id":"..."}
POST /api/skills/toggle     {"skill_id":"...","enabled":true}
POST /api/skills/uninstall  {"skill_id":"..."}
```

## Repeat Verification

```bash
cd apps/python-agent
.venv/bin/python scripts/skill_lifecycle_smoke.py \
  --base-url http://127.0.0.1:8080
```

The smoke records the initial installation state, tests install/enable/match/
disable/uninstall, and restores the original state before it exits.
