"""
ingestion/csv_loader.py

Loads CSV / XLSX files into a pandas DataFrame.
Returns a LoadedData model so the rest of the system is type-safe.
"""
from __future__ import annotations

import io
import logging

import pandas as pd
from opentelemetry import trace
from pydantic import BaseModel

log = logging.getLogger("poc.csv_loader")


class LoadedDataFrame(BaseModel):
    file_name:  str
    file_type:  str
    num_rows:   int
    num_cols:   int
    columns:    list[str]
    # The actual DataFrame is stored separately (not in Pydantic — not serialisable)

    class Config:
        arbitrary_types_allowed = True


class CSVLoader:
    def load(self, file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, LoadedDataFrame]:
        tracer = trace.get_tracer("poc.csv_loader")

        with tracer.start_as_current_span("csv_loader.load") as span:
            ext = file_name.rsplit(".", 1)[-1].lower()
            span.set_attribute("file.name", file_name)
            span.set_attribute("file.extension", ext)

            if ext == "csv":
                df = pd.read_csv(io.BytesIO(file_bytes))
            elif ext in ("xlsx", "xls"):
                df = pd.read_excel(io.BytesIO(file_bytes))
            else:
                raise ValueError(f"CSVLoader: unsupported extension '{ext}'")

            span.set_attribute("dataframe.rows", len(df))
            span.set_attribute("dataframe.cols", len(df.columns))
            log.info(f"Loaded '{file_name}': {len(df)} rows × {len(df.columns)} cols")

            meta = LoadedDataFrame(
                file_name=file_name,
                file_type=ext,
                num_rows=len(df),
                num_cols=len(df.columns),
                columns=list(df.columns),
            )
            return df, meta
