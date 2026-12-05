.PHONY: install pipeline test lint format api dashboard benchmark docker-up

install:
	pip install -r requirements.txt

pipeline:            ## raw data -> features -> models -> segments -> explanations -> DB -> report
	python -m src.pipeline

test:
	pytest --cov=src --cov=api --cov-report=term-missing

lint:
	ruff check .

format:
	black . && ruff check --fix .

api:
	uvicorn api.main:app --reload

dashboard:
	streamlit run frontend/dashboard.py

benchmark:
	python -m scripts.benchmark_api

docker-up:
	docker-compose up --build
