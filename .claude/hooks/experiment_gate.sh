#!/usr/bin/env bash
# PreToolUse(Bash) reminder: before a command that launches a job or runs an experiment / EDA script, inject the project's
# rule into Claude's context (user, 2026-10-23/24: no half-truth ablations, no experiment chaining). No permission prompt:
# the user wants Claude to step back and reason each time, not to ask.
cmd=$(jq -r '.tool_input.command // ""' | head -n 1)
if printf '%s' "$cmd" | grep -qE '(^|[;&|] *)systemd-run |python[0-9.]*( +-[^ ]+)* +[^ ]*(artifacts/(experiments|eda)/[^ ]*|(eda|ana)_[^ ]*)\.py'; then
  reason='Experiment reminder (user rule): step back before launching. (1) Claim, competing explanation, separating control. (2) What each outcome rules out; if none rules anything out, do not run it. (3) Could reasoning or the literature answer it instead? Then do not run it. (4) It must inform us about the DATA or the environment, never select architecture. (5) Not a reaction to a previous result, and no queueing follow-ups (no chaining). (6) Coherent with the current discussion and what the user has agreed.'
  jq -n --arg r "$reason" '{hookSpecificOutput: {hookEventName: "PreToolUse", additionalContext: $r}}'
fi
exit 0
