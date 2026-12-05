---
name: commit-push
description: Commit and push at natural break points without asking, split by topic; force pushes, history rewrites and publishing anywhere else still need the user's word; never commit private strings or data. Use whenever a piece of work is finished or a commit or push is about to be made.
---

# Commit and push

- Commit and push without asking when a piece of work is finished (notes updated, a script working, a result table
  written). Split commits by topic.
- This holds in a project where this kit is installed. Force pushes, history rewrites and anything published elsewhere
  still need the user's word.
- Never commit e-mail addresses, tokens, internal addresses, account names or data files. The pre-commit hook
  (`scripts/dev/privacy_check.py`) checks; look at the staged diff anyway.
- Stage by name, not `git add -A`: other sessions may have left changes that are not part of this topic.
