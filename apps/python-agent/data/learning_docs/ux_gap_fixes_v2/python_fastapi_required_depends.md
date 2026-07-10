# Python argparse required and FastAPI Depends

## argparse required=True

In Python `argparse`, optional-style arguments can be made mandatory with `required=True`:

```python
parser.add_argument("--config", required=True)
```

Positional arguments are required by default:

```python
parser.add_argument("input_file")
```

Use `required=True` for named options that must be supplied.

## FastAPI dependency injection uses Depends

FastAPI declares dependencies with `Depends`. A dependency can be a function or callable, and a path operation can request it as a parameter.

```python
from fastapi import Depends, FastAPI

app = FastAPI()

def get_db():
    return "db"

@app.get("/items")
def read_items(db = Depends(get_db)):
    return {"db": db}
```

`Depends(get_db)` tells FastAPI to resolve the dependency and pass the result to the path operation.
