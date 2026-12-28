"""Structured generation behind one call: complete(prompts, schema) -> [schema | None].

None marks a refusal, a truncated reply or invalid JSON; callers drop those.
"""
import hashlib
import json
import time

from pydantic import BaseModel, ValidationError

from .common import RUNS

CLAUDE_MODEL = "claude-opus-5-6"
LOCAL_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"


def parse(schema: type[BaseModel], text):
    try:
        return schema.model_validate_json(text)
    except ValidationError:
        return None


class ClaudeBatch:
    """Message Batches API (half price). The batch id is saved so a killed run resumes
    instead of paying twice."""

    def __init__(self, model=None):
        import anthropic
        self.client, self.model = anthropic.Anthropic(), model or CLAUDE_MODEL

    def complete(self, prompts, schema, deterministic=False):   # no sampling controls on this model
        params = [{
            "model": self.model, "max_tokens": 16000,
            "output_config": {"effort": "low", "format": {
                "type": "json_schema", "schema": schema.model_json_schema()}},
            "messages": [{"role": "user", "content": p}]} for p in prompts]
        key = hashlib.sha1(json.dumps(params).encode()).hexdigest()[:16]
        marker = RUNS / "batches" / key
        if marker.exists():
            batch_id = marker.read_text()
        else:
            batch_id = self.client.messages.batches.create(requests=[
                {"custom_id": str(i), "params": p} for i, p in enumerate(params)]).id
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(batch_id)
        while self.client.messages.batches.retrieve(batch_id).processing_status != "ended":
            time.sleep(30)
        out = [None] * len(prompts)
        for r in self.client.messages.batches.results(batch_id):
            if r.result.type == "succeeded" and r.result.message.stop_reason == "end_turn":
                text = next((b.text for b in r.result.message.content if b.type == "text"), "")
                out[int(r.custom_id)] = parse(schema, text)
        return out


class LocalVLLM:
    def __init__(self, model=None):
        from vllm import LLM
        self.llm = LLM(model or LOCAL_MODEL, max_model_len=4096,
                       gpu_memory_utilization=0.88, enable_prefix_caching=True,
                       # engine-level only: without it some replies pad JSON until max_tokens
                       structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True})

    def complete(self, prompts, schema, deterministic=False):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        style = ({"temperature": 0, "max_tokens": 64} if deterministic else
                 {"temperature": 0.9, "top_p": 0.95, "max_tokens": 1800, "repetition_penalty": 1.05})
        sp = SamplingParams(**style, seed=0,
                            structured_outputs=StructuredOutputsParams(json=schema.model_json_schema()))
        outs = self.llm.chat([[{"role": "user", "content": p}] for p in prompts], sp)
        return [parse(schema, o.outputs[0].text) if o.outputs[0].finish_reason == "stop" else None
                for o in outs]


def get_backend(name, model=None):
    return {"claude": ClaudeBatch, "local": LocalVLLM}[name](model)
