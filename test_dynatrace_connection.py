from dotenv import load_dotenv
load_dotenv()

import os
import time

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor

endpoint = os.getenv("DT_OTLP_ENDPOINT")
token = os.getenv("DT_API_TOKEN")


provider = TracerProvider()

exporter = OTLPSpanExporter(
    endpoint=endpoint,
    headers={"Authorization": f"Api-Token {token}"}
)

processor = BatchSpanProcessor(exporter)
provider.add_span_processor(processor)

trace.set_tracer_provider(provider)

tracer = trace.get_tracer("dynatrace-test")

with tracer.start_as_current_span("dynatrace.connection.test") as span:
    span.set_attribute("test.attribute", "hello-dynatrace")
    print("Span sent to Dynatrace")

time.sleep(5)