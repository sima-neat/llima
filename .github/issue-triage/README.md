# LLiMa issue triage

The shared workflow reads [the LLiMa triage skill](skills/llima-triage/SKILL.md) and [repository policy](config.json). It assigns eligible Priority values only on the first run for a new issue. Later runs can recommend a value in the triage comment.

Confirmed High assignments and evidenced Urgent recommendations alert Slack. Give LLiMa access to the shared issue-triage runner, the organization variable `SLACK_ISSUE_TRIAGE_CHANNEL_ID`, and `SLACK_BOT_TOKEN`. Invite the configured bot to the channel. The workflow loads from `main` for issue events.

Use a manual dry run after rollout to check triage and runner access. Verify Slack delivery with an eligible issue or an explicitly marked notification test. Review legacy labels manually.
