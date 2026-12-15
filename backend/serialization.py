import datetime as dt
import json
import math
from collections.abc import Mapping
from decimal import Decimal

import numpy as np
import pandas as pd
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def clean_json(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    kind = type(value)
    if kind in (str, int, bool):
        return value
    if kind is float:
        return value if math.isfinite(value) else None
    if isinstance(value, BaseModel):
        return clean_json(value.model_dump())
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            item_kind = type(item)
            if item is None:
                result[str(key)] = None
            elif item_kind in (str, int, bool):
                result[str(key)] = item
            elif item_kind is float:
                result[str(key)] = item if math.isfinite(item) else None
            else:
                result[str(key)] = clean_json(item)
        return result
    if kind is list or kind is tuple:
        result = []
        append = result.append
        for item in value:
            item_kind = type(item)
            if item is None:
                append(None)
            elif item_kind in (str, int, bool):
                append(item)
            elif item_kind is float:
                append(item if math.isfinite(item) else None)
            else:
                append(clean_json(item))
        return result
    if isinstance(value, (np.ndarray, pd.Index, pd.Series)):
        return [clean_json(item) for item in value]
    if isinstance(value, pd.DataFrame):
        return clean_json(value.to_dict(orient="records"))
    if isinstance(value, (dt.datetime, dt.date, pd.Timestamp)):
        return value.isoformat()
    # Durations are not JSON numbers: expose the exact seconds as a float.
    if isinstance(value, (dt.timedelta, pd.Timedelta)):
        return value.total_seconds()
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        # float() raises on signaling NaN, and is_infinite() covers both signs.
        if not value.is_finite():
            return None
        return float(value)
    return value


def figure(fig):
    return clean_json(json.loads(fig.to_json()))


def csv_response(frame, filename, index=True):
    return Response(
        frame.to_csv(index=index).encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"},
    )
