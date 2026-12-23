# Workflow

## Branches

| Branch | Purpose | How it changes |
|---|---|---|
| `main` | Stable: every commit builds, passes CI, and reproduces its figures | Pull request from `dev` only |
| `dev` | Integration: where finished work collects | Pull requests from feature branches |
| `feature/<topic>` | One piece of work, e.g. `feature/ch09-era`, `fix/lqe-dims` | Your commits; branch off `dev` |

`main` and `dev` are protected: no direct pushes, no force pushes, no deletion,
and the CI checks (`fmt`, `clippy`, `test` and the `embedded` builds) must pass
before a pull request can merge. The rules are in
[`.github/rulesets/protect-main-dev.json`](.github/rulesets/protect-main-dev.json).
If they or the names of the CI jobs change, delete the old ruleset on GitHub under
Settings > Rules > Rulesets and import the file again. A ruleset that waits for a
check that no longer exists blocks every pull request.

To catch mistakes before you push, run `pixi run install-hooks` once per clone. It
enables [`.githooks/pre-push`](.githooks/pre-push), which refuses direct pushes to
`main` and `dev`, and refuses to push a feature branch that does not contain the
latest `origin/dev` (see [Keeping up with `dev`](#keeping-up-with-dev)).

## Day to day

```sh
git switch dev && git pull
git switch -c feature/ch09-era
# ... work, commit ...
pixi run ci                      # fmt check, clippy, tests, docs: same as CI
git fetch origin && git merge origin/dev   # required before every push
git push -u origin feature/ch09-era
gh pr create --base dev          # squash-merge once CI is green
```

### Keeping up with `dev`

Merge `dev` into your branch before every push. The pre-push hook enforces
this: it fetches `dev` and refuses the push if your branch doesn't contain it.
Merging first means conflicts turn up locally and CI tests exactly what will
land.

It matters most for stacked PRs. Once the PR below yours is squash-merged, its
commits reach `dev` under a new hash. Merge `dev` into your branch, push, and
retarget your PR to `dev`.

Release to `main` when `dev` is in a good state:

```sh
gh pr create --base main --head dev --title "Release: <summary>"
```

Merge that one with a merge commit (not squash) so `dev` and `main` keep a
shared history.

## Checks

`pixi run ci` runs what `.github/workflows/ci.yml` runs, except for the builds of `skeg` for chips. Individual
pieces: `pixi run fmt` (fix formatting), `pixi run lint`, `pixi run test`,
`pixi run doc`. Tests against the book data and the Python reference are
`#[ignore]`d in CI; run them locally with `pixi run test-ref`.

The toolchain is pinned in `rust-toolchain.toml`. To upgrade, bump it, fix any
new clippy lints, and land that as its own pull request.

Lint policy lives in the root `Cargo.toml` (`[workspace.lints]`). Override a lint
on a single item with `#[expect(clippy::lint, reason = "...")]`, never a blanket
`#[allow]`.
