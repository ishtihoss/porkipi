---
name: Feature request
about: Suggest a new educational metric, HUD improvement, or CLI feature
title: "[feat] "
labels: ["enhancement"]
---

### Problem / Learning Goal
What LLM engineering concept or developer workflow would this improve?

### Proposed Design
How should it appear in the HUD, `/explain`, `/system`, or CLI?

### Overhead & KV Cache Impact
Confirm this keeps hot-path rendering O(1) and preserves fixed system-prompt KV prefix caching.
