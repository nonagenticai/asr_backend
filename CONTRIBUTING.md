# Contributing to W2V ASR Backend

Thanks for your interest in W2V ASR Backend. Contributions of every size are welcome —
bug reports, documentation fixes, and code.

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ground rules

- **Open an issue before a large change.** It saves you writing code that will not be merged.
- **One concern per pull request.** A feature and a refactor belong in two PRs.
- **Keep the tree green.** If a check fails, say so in the PR rather than working around it.
- **No credentials, ever.** Not in code, tests, fixtures, CI, or commit messages.

## Development setup

The service is the Rust crate in `rust/asr-backend-rs` (whisper.cpp via
`whisper-rs`, Metal on macOS). The former Python implementation was retired
on 2026-12-26.

```bash
git clone https://github.com/nonagenticai/asr_backend.git
cd asr_backend/rust/asr-backend-rs
```

## Tests and lint

```bash
cargo fmt --check
cargo clippy --locked --all-targets --no-default-features -- -D warnings
cargo test --locked --no-default-features
```

`--no-default-features` builds whisper.cpp for CPU so the suite runs on Linux
CI. The DB-backed job tests need Postgres 19 via `JOBS_TEST_DATABASE_URL`
(CI provides a throwaway database named `app_ci`). On macOS arm64 the default
`metal` feature is the deployed build (`cargo build --release --locked`).

CI (`ci-public.yml`) runs these on GitHub-hosted runners together with the
secret scan, the no-private-refs check, and `cargo audit`. The arm64 release
binary is produced and published by `server-build.yml` on every push to
`main`.

## Branches and commits

Branch names: `feat/`, `fix/`, `docs/`, `chore/`, `ci/` — for example `fix/retry-on-502`.

Commit messages follow `type(scope): summary` in the imperative mood, for example
`fix(api): reject an empty tenant header`.

This project uses the [Developer Certificate of Origin](https://developercertificate.org).
Sign off every commit:

```bash
git commit -s -m "fix(api): reject an empty tenant header"
```

## Pull requests

- Describe the problem before the solution.
- Link the issue it closes, if there is one.
- Add or update tests for behaviour changes.
- A maintainer reviews every PR. First-time contributors and fork PRs need approval
  before CI runs — that is a GitHub default, not a comment on your patch.

## Reporting a security issue

Do **not** open a public issue. See [SECURITY.md](SECURITY.md).

## License

By contributing you agree that your contribution is licensed under Apache-2.0, as
described in [LICENSE](LICENSE).
