#!/usr/bin/env bash
# SessionStart(compact) rule (user, 2026-11-23): after every compaction, re-read the conversation transcript before
# doing anything else. The summary loses detail; the user's latest messages and Codex's notes are the source of truth.
tp=$(jq -r '.transcript_path // ""' 2>/dev/null)
[ -n "$tp" ] || tp="the newest .jsonl under ~/.claude/projects/-home-antithetical-EPITA-PERSO-DynamicHorizons-Mamba-JEPA/"
reason="Rule (user, 11-23): the context was just compacted. Before any other action, re-read the transcript at $tp: every user message since the last few compactions, each Codex note they pasted, and your own last replies and commitments (what you promised to run, report or not do). The summary is not enough. Then continue."
jq -n --arg r "$reason" '{hookSpecificOutput: {hookEventName: "SessionStart", additionalContext: $r}}'
exit 0
