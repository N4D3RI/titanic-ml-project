# Titanic Survival API

[![checks](https://github.com/N4D3RI/titanic-ml-project/actions/workflows/ci.yml/badge.svg)](https://github.com/N4D3RI/titanic-ml-project/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)

A trained model behind a real API. One command to run, no setup.

![Overview](docs/overview.png)

```bash
docker run -p 8000:8000 naderi11/titanic-survival-api:latest
```

Then open http://localhost:8000/docs and try it.

## Why Titanic

Everyone knows the dataset, so the attention goes where it should: getting a model out of a notebook and into something other people can use. The model is a random forest that gets 81.6 percent of held out passengers right.

## How it ships

Every change to the service triggers the same path:

1. GitHub Actions builds the image.
2. It starts the container and sends real requests.
3. It checks every field in the response.
4. Only then does it publish to Docker Hub.

If a field goes missing, the build fails before anyone downloads it.

## The API

| | |
| --- | --- |
| `GET /` | Health check |
| `GET /model-info` | What the model is and how it was trained |
| `POST /predict` | One passenger |
| `POST /predict-batch` | Many passengers |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Pclass":1,"Sex":"female","Age":30,"SibSp":0,"Parch":0,"Fare":100,"Embarked":"C"}'
```

## Layout

* `training/` builds the model from the raw data (download it first, see the writeup)
* `serving/` holds the API and the Docker image, with no training code inside
* `tests/` checks the API against the shipped model

[Full writeup](docs/WRITEUP.md) and [step by step notes](docs/NOTES.md) explain every piece.

**Stack:** FastAPI, scikit-learn, Docker, GitHub Actions

**Data:** [Kaggle Titanic](https://www.kaggle.com/c/titanic/data), under Kaggle's competition terms. Code is [MIT](LICENSE).
