NAME=employee-churn-prediction
COMMIT_ID=$(shell git rev-parse HEAD)
WD="$(shell pwd)"

fix-pre-commit:
	@git config --local core.hooksPath .git/hooks

init:
	@poetry install

venv:
	@poetry shell

check-all:
	@poetry run prek run --all-files

check:
	@poetry run prek

jupyter:
	@poetry run jupyter lab

zenml-deps:
	@zenml integration install sklearn pandas -y

zenml-start:
	@poetry run zenml login --local

zenml-stop:
	@poetry run zenml down

help:
	@poetry run python src/employee-churn-prediction --help

default-pipeline:
	@poetry run python src/employee-churn-prediction

feature_engineering-pipeline:
	@poetry run python src/employee-churn-prediction pipelines=feature_engineering

training-pipeline:
	@poetry run python src/employee-churn-prediction pipelines=training
