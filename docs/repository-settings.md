# Repository settings checklist

These are recommended maintainer settings for this repository. Editing this
file does not apply the settings on GitHub.

## Protect the default branch

In **Settings → Rules → Rulesets**, create an active branch ruleset targeting
`main`:

- [ ] Enable **Restrict deletions**.
- [ ] Enable **Block force pushes**.
- [ ] Enable **Require a pull request before merging**.
- [ ] Set required approvals to **0** while there is one active maintainer.
- [ ] After CI has reported the check at least once, require the
  **Mechanics and exports** status check from GitHub Actions.

The lightweight workflow must run on every pull request if its check is
required. The **Coupled solver smoke** job uses path filters, so leave it
optional in a global ruleset; otherwise a documentation-only change can wait
for a check that was never scheduled. Review that check before merging
changes to the Firedrake solvers.

GitHub describes each rule in its
[ruleset documentation](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/available-rules-for-rulesets).

## Merge and feature preferences

| Location | Recommended choice | Reason |
|---|---|---|
| Settings → General → Pull Requests | Enable **Automatically delete head branches** | Remove merged feature branches |
| Settings → General → Pull Requests | Prefer **Allow squash merging**; optionally disable merge commits and rebase merging | Keep one concise history entry per reviewed change |
| Settings → General → Features | Keep **Issues** enabled | Track benchmarks, bugs and research tasks |
| Settings → General → Features | Disable Wiki or Projects if they are unused | Keep documentation and planning in their maintained locations |

## About section

Suggested description:

> Python examples of phase-field fracture, poroelastic coupling and
> crushable-foam plasticity, with animated results.

Suggested topics:

`fracture-mechanics`, `phase-field`, `finite-element-method`, `poroelasticity`,
`computational-mechanics`, `firedrake`, `python`.

Set a homepage only when there is a maintained project page. A software
licence and any release version should reflect the maintainer's explicit
choice; the citation file does not establish a licence or a release.
