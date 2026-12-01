"""The Tinker wire format.

forward_backward and SampleResponse travel as protobuf end to end: the gateway forwards the bytes untouched, and the workers read or write tensors straight to them. Every other call is JSON.
"""

import struct
import sys
from dataclasses import dataclass
from itertools import groupby, pairwise
from operator import itemgetter
from typing import Literal

import msgspec
import numpy as np
from google.protobuf.message import DecodeError

from tinyrl.proto import tinker_public_pb2 as pb

assert sys.byteorder == "little", "the wire format is little endian"

PROTO = "application/x-protobuf"
JSON = "application/json"
MASK_LOGPROB = -99999.0  # the SDK's logprob for a top-k slot that wasn't scored

NUMPY_DTYPES = {
  pb.DTYPE_FLOAT32: np.float32,
  pb.DTYPE_INT64: np.int64,
  pb.DTYPE_INT32: np.int32,
}


SampledSpan = pb.SampledProvenanceSpan
Span = pb.PromptProvenanceSpan | SampledSpan


@dataclass(frozen=True)
class Datum:
  tokens: np.ndarray
  inputs: dict[str, np.ndarray]
  model_spans: tuple[Span, ...] = ()
  loss_spans: tuple[Span, ...] = ()
  sampled_heads: tuple[tuple[int, np.ndarray, np.ndarray], ...] = ()  # start, token IDs and logprobs from the sampler


def pack_stability(ids: np.ndarray, lps: np.ndarray) -> bytes:
  return (
    struct.pack("<II", *ids.shape)
    + ids.astype(np.int32, copy=False).tobytes()
    + lps.astype(np.float32, copy=False).tobytes()
  )


def unpack_stability(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
  n, k = struct.unpack("<II", raw[:8])
  ids = np.frombuffer(raw, np.int32, n * k, 8).reshape(n, k)
  lps = np.frombuffer(raw, np.float32, n * k, 8 + 4 * n * k).reshape(n, k)
  return ids, lps


def parse_spans(spans) -> tuple[Span, ...]:
  return tuple(getattr(s, kind) for s in spans if (kind := s.WhichOneof("span")))


def referenced_sequences(req: pb.ForwardBackwardRequest) -> set[str]:
  return {
    s.sampled_tokens.sequence_id
    for d in req.data
    for s in d.loss_fn_input_spans
    if s.WhichOneof("span") == "sampled_tokens"
  }


# ***** requests *****


def parse(raw: bytes) -> pb.ForwardBackwardRequest:
  try:
    return pb.ForwardBackwardRequest.FromString(raw)
  except DecodeError as e:
    raise ValueError(f"bad ForwardBackwardRequest: {e}") from e


def cost(req: pb.ForwardBackwardRequest) -> int:
  """The tokens a request trains on."""
  return sum(len(chunk.encoded_text.tokens) // 4 for d in req.data for chunk in d.model_input)


def datums(req: pb.ForwardBackwardRequest) -> list[Datum]:
  out = []
  for d in req.data:
    chunks = [chunk_tokens(chunk) for chunk in d.model_input]
    inputs = {name: loss_input(tensor) for name, tensor in d.loss_fn_inputs.items()}
    out.append(
      Datum(
        np.frombuffer(b"".join(chunks), np.int32),
        inputs,
        parse_spans(d.model_input_spans),
        parse_spans(d.loss_fn_input_spans),
      )
    )
  return out


def chunk_tokens(chunk: pb.Chunk) -> bytes:
  kind = chunk.WhichOneof("chunk")
  if kind != "encoded_text":
    raise ValueError(f"{kind} chunks are not supported, this trainer is text only")
  raw = chunk.encoded_text.tokens
  if len(raw) % 4:
    raise ValueError("encoded text must contain whole int32 tokens")
  return raw


def loss_input(tensor: pb.Tensor) -> np.ndarray:
  if tensor.WhichOneof("encoding") == "sparse_csr":
    raise ValueError("sparse tensors are not supported")
  if len(tensor.shape) > 2:
    raise ValueError(f"expected at most 2-D tensor, got shape {list(tensor.shape)}")
  if tensor.dtype not in NUMPY_DTYPES:
    raise ValueError(f"tensors of {pb.DType.Name(tensor.dtype)} are not supported")
  arr = np.frombuffer(tensor.dense, NUMPY_DTYPES[tensor.dtype])
  if tensor.shape:
    return arr.reshape(tuple(tensor.shape))
  return arr.reshape(()) if arr.size == 1 else arr


def loss_config(req: pb.ForwardBackwardRequest) -> dict[str, float | str]:
  # v2 holds strings as well as numbers. The SDK also writes its numbers into the legacy map, for older servers.
  if req.loss_fn_config_v2:
    return {k: v.text if v.WhichOneof("value") == "text" else v.number for k, v in req.loss_fn_config_v2.items()}
  return dict(req.loss_fn_config)


# ***** outputs *****


def output(logprobs: list[np.ndarray], metrics: dict[str, float]) -> bytes:
  """Pack each datum's logprobs into a ForwardBackwardOutput: one ArrayRecord per distinct trailing shape, sliced apart by byte offsets."""
  out = pb.ForwardBackwardOutput(loss_fn_output_type="ArrayRecord", metrics=metrics)
  for trailing, group in groupby(logprobs, key=lambda x: x.shape[1:]):
    chunk = list(group)
    field = out.loss_fn_outputs.add(num_datums=len(chunk)).fields["logprobs"]
    field.dtype = pb.DTYPE_FLOAT32
    field.trailing_shape.extend(trailing)
    field.data = np.concatenate([x.reshape(-1) for x in chunk], dtype=np.float32).tobytes()
    field.offsets = np.cumsum([0] + [4 * x.size for x in chunk], dtype=np.int64).tobytes()
  return out.SerializeToString()


@dataclass(frozen=True)
class Seq:
  tokens: list[int]
  logprobs: list[float]
  top: list[dict[int, float]]
  stop: bool


@dataclass(frozen=True)
class Out:
  seqs: list[Seq]
  prompt: list[dict[int, float] | None]


def topk(rows: list[dict[int, float] | None], k: int) -> tuple[np.ndarray, np.ndarray]:
  ids = np.zeros((len(rows), k), np.int32)
  scores = np.full((len(rows), k), MASK_LOGPROB, np.float32)
  for i, row in enumerate(rows):
    if row and k:
      choices = sorted(row.items(), key=itemgetter(1), reverse=True)[:k]
      ids[i, : len(choices)], scores[i, : len(choices)] = zip(*choices)
  return ids, scores


class TargetTokens(msgspec.Struct):
  dtype: Literal["int64"]
  shape: tuple[int, int]
  data: list[int]
  sparse_crow_indices: list[int] | None = None
  sparse_col_indices: list[int] | None = None

  def __post_init__(self):
    rows, width = self.shape
    count = len(self.data)
    crow, col = self.sparse_crow_indices, self.sparse_col_indices
    if min(rows, width) < 0:
      raise ValueError("negative target_prompt_logprobs dimension")
    if crow is None and col is None:
      if count != rows * width:
        raise ValueError("target_prompt_logprobs data length does not match shape")
      return
    if crow is None or col is None or len(crow) != rows + 1 or len(col) != count:
      raise ValueError("invalid CSR dimensions in target_prompt_logprobs")
    if crow[0] or crow[-1] != count or any(a > b for a, b in pairwise(crow)) or any(i < 0 or i >= width for i in col):
      raise ValueError("invalid CSR indices in target_prompt_logprobs")

  def scores(self, prompt_rows):
    rows, width = self.shape
    offsets = self.sparse_crow_indices or (i * width for i in range(rows + 1))
    values = np.empty(len(self.data), np.float32)
    for r, (start, end) in enumerate(pairwise(offsets), 1):
      scores = (prompt_rows[r] if r < len(prompt_rows) else None) or {}
      for i in range(start, end):
        token = self.data[i]
        values[i] = 0.0 if token < 0 else scores.get(token, MASK_LOGPROB)
    if self.sparse_crow_indices is None:
      return tensor(values.reshape(self.shape))
    csr = pb.SparseCsr(
      values=values.tobytes(),
      crow_indices=np.asarray(self.sparse_crow_indices, np.int64).tobytes(),
      col_indices=np.asarray(self.sparse_col_indices, np.int64).tobytes(),
    )
    return pb.Tensor(dtype=pb.DTYPE_FLOAT32, shape=self.shape, sparse_csr=csr)


def encode_prompt_alt(
  k: int, prompt_len: int, prompt_rows: list[dict[int, float] | None], seed: int | None
) -> tuple[np.ndarray, np.ndarray]:
  n = max(0, prompt_len - 1)
  rng = np.random.default_rng(seed)
  toks, lps = np.zeros((n, k), np.int32), np.full((n, k), MASK_LOGPROB, np.float32)
  for r in range(n):
    row = prompt_rows[r + 1] if r + 1 < len(prompt_rows) else None
    if not row:
      continue
    items = sorted(row.items(), key=lambda kv: -kv[1])
    ids = np.array([t for t, _ in items], np.int32)
    raw_lp = np.array([lp for _, lp in items], np.float64)
    probs = np.exp(raw_lp - raw_lp.max())
    probs /= probs.sum()
    picks = rng.choice(len(ids), size=k, p=probs)
    toks[r], lps[r] = ids[picks], raw_lp[picks].astype(np.float32)
  return toks, lps


def pack_topk(dst, topk: tuple[np.ndarray, np.ndarray]) -> None:
  tk_ids, tk_lps = topk
  dst.token_ids, dst.logprobs = (
    tk_ids.astype(np.int32, copy=False).tobytes(),
    tk_lps.astype(np.float32, copy=False).tobytes(),
  )
  dst.k, dst.length = tk_ids.shape[-1], tk_ids.shape[0]


PROTO_DTYPES = {np.dtype(dtype): tag for tag, dtype in NUMPY_DTYPES.items()}


def tensor(array):
  return pb.Tensor(dtype=PROTO_DTYPES[array.dtype], shape=array.shape, dense=array.tobytes())


class SamplingParams(msgspec.Struct, kw_only=True):
  max_tokens: int = 128
  temperature: float = 1.0
  top_k: int = -1
  top_p: float = 1.0
  seed: int | None = None
  stop: str | list[int | str] | None = None


class SampleJob(SamplingParams, kw_only=True, omit_defaults=True):
  prompt: list[int]
  num_samples: int = 1
  prompt_logprobs: bool = False
  prompt_logprobs_last_n: int | None = None
  topk_prompt: int = 0
  topk_sample: int = 0
  target_prompt_logprobs: TargetTokens | None = None
  prompt_alt_tokens_k: int = 0
  record_stability_info: bool = False

  def __post_init__(self):
    if not self.prompt:
      raise ValueError("empty prompt is not supported")
    if self.target_prompt_logprobs and self.target_prompt_logprobs.shape[0] != len(self.prompt) - 1:
      raise ValueError("target_prompt_logprobs must have one row per predicted prompt token")
    if self.prompt_alt_tokens_k < 0:
      raise ValueError("prompt_alt_tokens_k must be >= 0")
    if self.prompt_logprobs_last_n is not None and (
      not self.prompt_logprobs or not 1 <= self.prompt_logprobs_last_n < len(self.prompt)
    ):
      raise ValueError("invalid prompt_logprobs_last_n")


def sample_options(body: dict) -> SampleJob:
  """Compile a Tinker sampling call once. Absent values take these same defaults in the worker."""
  chunks = (body.get("prompt") or {}).get("chunks", ())
  if any(chunk.get("type", "encoded_text") != "encoded_text" for chunk in chunks):
    raise ValueError("only encoded_text prompt chunks are supported")
  prompt = [int(token) for chunk in chunks for token in chunk.get("tokens", ())]
  params = (body.get("sampling_params") or {}).copy()
  if not params.get("max_tokens"):
    params.pop("max_tokens", None)
  options = {k: v for k, v in body.items() if k not in SamplingParams.__struct_fields__}
  options.update({k: v for k, v in params.items() if k in SamplingParams.__struct_fields__})
  options.update(
    prompt=prompt,
    topk_prompt=body.get("topk_prompt_logprobs", 0),
    topk_sample=body.get("topk_sample_logprobs", 0),
    prompt_alt_tokens_k=body.get("prompt_alt_tokens_k") or 0,
  )
  return msgspec.convert(options, type=SampleJob, strict=False)


def sample_output(job: SampleJob | dict, out: Out, stability: list[bytes] | None = None) -> bytes:
  """Serialize the engine's sequences once; requested stability blobs reuse the same sorted token heads."""
  job = msgspec.convert(job, type=SampleJob) if isinstance(job, dict) else job
  response = pb.SampleResponse()
  k = job.topk_sample
  recorded = max((len(row) for seq in out.seqs for row in seq.top if row), default=1) if stability is not None else 0
  for s in out.seqs:
    seq = response.sequences.add(stop_reason=pb.STOP_REASON_STOP if s.stop else pb.STOP_REASON_LENGTH)
    seq.tokens, seq.logprobs = np.asarray(s.tokens, np.int32).tobytes(), np.asarray(s.logprobs, np.float32).tobytes()
    if width := max(k, recorded):
      ids, lps = topk(s.top, width)
      if k:
        pack_topk(seq.topk_sampled_logprobs, (ids[:, :k], lps[:, :k]))
      if stability is not None:
        stability.append(pack_stability(ids[:, :recorded], lps[:, :recorded]))

  prompt, last_n = job.prompt, job.prompt_logprobs_last_n
  first = len(prompt) - last_n if last_n else 1
  rows = [r if i >= first else None for i, r in enumerate(out.prompt)]
  if job.prompt_logprobs:
    response.prompt_logprobs = np.asarray([r[t] if r else np.nan for r, t in zip(rows, prompt)], np.float32).tobytes()
  if job.topk_prompt:
    pack_topk(response.topk_prompt_logprobs, topk(rows, job.topk_prompt))
  if job.target_prompt_logprobs:
    response.target_prompt_logprobs.CopyFrom(job.target_prompt_logprobs.scores(out.prompt))
  if alt_k := job.prompt_alt_tokens_k:
    toks, lps = encode_prompt_alt(alt_k, len(prompt), out.prompt, job.seed)
    response.prompt_alt_tokens.tokens.CopyFrom(tensor(toks))
    response.prompt_alt_tokens.logprobs.CopyFrom(tensor(lps))
  return response.SerializeToString()
