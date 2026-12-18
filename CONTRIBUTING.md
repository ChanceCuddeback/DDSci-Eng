# Workflow

## Branches

| Branch | Purpose | How it changes |
|---|---|---|
| `main` | Stable: every commit builds, passes CI, and reproduces its figures | Pull request from `dev` only |
| `dev` | Integration: where finished work collects | Pull requests from feature branches |
| `feature/<topic>` | One piece of work, e.g. `feature/ch09-era`, `fix/lqe-dims` | Your commits; branch off `dev` |

Both `main` and `dev` are protected on GitHub: no direct pushes, no force
pushes, no deletion, and the `fmt`, `clippy` and `test` CI checks must pass
before a pull request can merge.

## Day to day

```sh
git switch dev && git pull
git switch -c feature/ch09-era
# ... work, commit ...
pixi run ci                      # fmt check, clippy, tests, docs: same as CI
git push -u origin feature/ch09-era
gh pr create --base dev          # squash-merge once CI is green
```

Release to `main` when `dev` is in a good state:

```sh
gh pr create --base main --head dev --title "Release: <summary>"
```

Merge that one with a merge commit (not squash) so `dev` and `main` keep a
shared history.

## Checks

`pixi run ci` runs exactly what `.github/workflows/ci.yml` runs. Individual
pieces: `pixi run fmt` (fix formatting), `pixi run lint`, `pixi run test`,
`pixi run doc`. Tests against the book data and the Python reference are
`#[ignore]`d in CI; run them locally with `pixi run test-ref`.

The toolchain is pinned in `rust-toolchain.toml`. To upgrade, bump it, fix any
new clippy lints, and land that as its own pull request.

Lint policy lives in the root `Cargo.toml` (`[workspace.lints]`). Override a lint
on a single item with `#[expect(clippy::lint, reason = "...")]`, never a blanket
`#[allow]`.
