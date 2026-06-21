ARG BASE_IMAGE=python:3.12
FROM $BASE_IMAGE

# install project requirements

COPY . .

ENTRYPOINT ["poetry", "run", "entrypoint"]
