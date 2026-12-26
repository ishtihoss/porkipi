## Summary
Briefly describe what this PR changes and why.

## Type of Change
- [ ] New model architecture / telemetry profile
- [ ] Educational HUD / `/explain` / `/system` enhancement
- [ ] Bug fix
- [ ] Documentation / Quickstart update

## Verification
- [ ] `npx vitest run test/porkipi.test.ts test/interactive-mode-compaction.test.ts` passes
- [ ] `npx tsc -p packages/coding-agent/tsconfig.build.json --noEmit` passes
- [ ] `npx biome check packages/coding-agent/src/extensions/porkipi packages/coding-agent/test/porkipi.test.ts` passes
- [ ] Confirmed no system prompt mutation per turn (preserves KV prefix caching)
- [ ] Confirmed no personal paths, private IPs, or secrets in code or tests
