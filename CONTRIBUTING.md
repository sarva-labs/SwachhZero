# Contributing to SwachhZero

Thank you for your interest in contributing to SwachhZero! This project aims to build a DeepMind-caliber open-source AI system for planetary well-being, and we welcome contributions from the community.

## Code of Conduct

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md). Please read it before contributing.

## How to Contribute

### Reporting Issues

- Use [GitHub Issues](https://github.com/swachhzero/swachhzero/issues) to report bugs or request features
- Search existing issues before creating a new one
- Use issue templates when available
- Include reproduction steps, expected behavior, and actual behavior for bugs

### Development Setup

1. **Fork and clone** the repository:
   ```bash
   git clone https://github.com/<your-username>/swachhzero.git
   cd swachhzero
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # or .venv\Scripts\activate on Windows
   ```

3. **Install development dependencies**:
   ```bash
   make dev
   # or: pip install -e ".[dev,test,docs]"
   ```

4. **Set up pre-commit hooks**:
   ```bash
   pre-commit install
   ```

5. **Copy environment variables**:
   ```bash
   cp .env.example .env
   ```

6. **Run tests** to verify your setup:
   ```bash
   make test
   ```

### Making Changes

1. **Create a feature branch** from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```

2. **Write your code** following the project's code style (see below)

3. **Add tests** for any new functionality

4. **Run the full test suite**:
   ```bash
   make lint
   make test
   ```

5. **Commit your changes** using [Conventional Commits](#commit-messages)

6. **Push and create a Pull Request**

### Code Style

- **Python 3.11+** with full type annotations
- **Ruff** for linting and formatting (configuration in `pyproject.toml`)
- **mypy** for static type checking in strict mode
- **Docstrings**: Google-style docstrings for all public APIs
- **Imports**: Use `from __future__ import annotations` in every module
- **Line length**: 120 characters maximum
- **Testing**: pytest with >80% code coverage requirement

### Commit Messages

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]
```

**Types:**
- `feat`: A new feature
- `fix`: A bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, missing semicolons, etc.)
- `refactor`: Code refactoring without feature changes
- `perf`: Performance improvements
- `test`: Adding or updating tests
- `build`: Build system or dependency changes
- `ci`: CI/CD configuration changes
- `chore`: Other changes that don't modify src or test files

**Examples:**
```
feat(data): add Sentinel-2 STAC ingestion pipeline
fix(api): correct CORS header configuration
docs: update contributing guidelines
test(core): add config validation tests
```

### Testing Requirements

- All new code must have accompanying tests
- Maintain minimum 80% code coverage
- Use `pytest` for all tests
- Place unit tests in `tests/unit/`, integration tests in `tests/integration/`
- Use fixtures from `tests/conftest.py` where possible
- Mark slow tests with `@pytest.mark.slow`
- Mark tests requiring external services with `@pytest.mark.integration`

### Pull Request Process

1. **Update documentation** for any public API changes
2. **Add a changelog entry** under `## [Unreleased]` in `CHANGELOG.md`
3. **Ensure all CI checks pass** (lint, type check, tests)
4. **Request review** from at least one maintainer
5. **Squash commits** into meaningful units before merge
6. PRs require at least **1 approving review** from a maintainer

### Review Criteria

Reviewers will check for:
- Correctness and completeness
- Test coverage and quality
- Code style and documentation
- Performance implications
- Security considerations
- Backward compatibility

## Release Process

Releases follow [Semantic Versioning](https://semver.org/):

- **MAJOR**: Breaking API changes
- **MINOR**: New features, backward compatible
- **PATCH**: Bug fixes, backward compatible

Releases are automated via CI/CD when a version tag is pushed.

## Questions?

- Open a [Discussion](https://github.com/swachhzero/swachhzero/discussions) for general questions
- Join our community channels (links in README)
- Tag maintainers in issues for urgent matters

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
