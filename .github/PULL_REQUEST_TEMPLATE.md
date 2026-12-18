## Summary and risk

<!-- Explain what changed and why. Link the issue with Fixes #<issue> or Refs #<issue>. Identify the main risk. -->

## Validation

<!-- Give the commands and results. For a fix, show the original failure and the passing regression.
     For model or runtime work, identify the model revision or artifact, package, and target.
     List any checks that still need to run. -->

## Compatibility, migration, and docs

<!-- Describe effects on CLI, installed C++, model artifacts, or packages where applicable.
     Link required migration guidance and docs. Write No docs update needed when existing guidance still applies. -->

## Checklist

- [ ] I kept the change focused and tied each new guard or fallback to a reachable failure.
- [ ] I kept comments and docs focused on what callers and maintainers need.
- [ ] I used `llima-review-pr` in a fresh session or subagent and addressed applicable findings.

**Review outcome**

<!-- Name one concrete change from the review, or write No findings. -->
