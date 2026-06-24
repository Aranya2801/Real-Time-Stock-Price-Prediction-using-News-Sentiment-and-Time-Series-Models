# Contributing to QuantAI

## Quick Start
```bash
git clone https://github.com/Aranya2801/quant-ai-platform.git
cd quant-ai-platform
cp .env.example .env
make up
```

## Development Workflow
1. Fork the repository
2. Create a branch: `git checkout -b feature/your-feature`
3. Write code + tests
4. Run `make lint && make test`
5. Commit using Conventional Commits (`feat:`, `fix:`, `docs:`, etc.)
6. Open a Pull Request

## Code Standards
- **Python**: Black (100 char line length), Ruff, type hints on public functions
- **TypeScript**: Strict mode, no `any`, functional components only
- **Tests**: pytest, >75% coverage on new code

## Adding a New Forecasting Model
1. Implement in `ml/models/<model_name>/`
2. Follow the `forward()` signature pattern from `ml/models/lstm/lstm_forecaster.py`
3. Register in `ml/models/ensemble/meta_learner.py` MODEL_NAMES
4. Add training script in `ml/training/train_<model_name>.py`
5. Add unit tests

## License
MIT — by contributing you agree your work is licensed under MIT.
