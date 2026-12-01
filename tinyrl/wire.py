"""Tinker protobuf/numpy wire codec and top-k stability packing."""

import struct
import sys
from dataclasses import dataclass

import numpy as np
from google.protobuf.message import DecodeError

from tinyrl.proto import tinker_public_pb2 as pb

assert sys.byteorder == "little", "the wire format is little endian"
PROTO, JSON, MASK_LOGPROB = "application/x-protobuf", "application/json", -99999.0
NUMPY_DTYPES = {pb.DTYPE_FLOAT32: np.float32, pb.DTYPE_INT64: np.int64, pb.DTYPE_INT32: np.int32}
PB_DTYPES = {v: k for k, v in NUMPY_DTYPES.items()}


@dataclass(frozen=True)
class Span:
  kind: str
  sequence_id: str
  offset: int
  length: int


@dataclass(frozen=True)
class Datum:
  tokens: np.ndarray
  inputs: dict[str, np.ndarray]
  model_spans: tuple[Span, ...] = ()
  loss_spans: tuple[Span, ...] = ()


@dataclass(frozen=True)
class SampleOut:
  stop: bool
  tokens: np.ndarray
  logprobs: np.ndarray
  topk: tuple[np.ndarray, np.ndarray] | None = None


def pack_stability(ids: np.ndarray, lps: np.ndarray) -> bytes:
  return struct.pack("<II", *ids.shape) + ids.astype(np.int32).tobytes() + lps.astype(np.float32).tobytes()


def unpack_stability(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
  n, k = struct.unpack("<II", raw[:8])
  ids = np.frombuffer(raw, np.int32, n * k, 8).reshape(n, k)
  return ids, np.frombuffer(raw, np.float32, n * k, 8 + 4 * n * k).reshape(n, k)


def parse_spans(spans) -> tuple[Span, ...]:
  return tuple(
    Span("sampled" if w == "sampled_tokens" else "prompt", p.sequence_id, p.offset, p.length)
    for s in spans
    if (w := s.WhichOneof("span")) in ("sampled_tokens", "prompt_tokens")
    for p in (getattr(s, w),)
  )


def referenced_sequences(req) -> set[str]:
  return {
    s.sampled_tokens.sequence_id
    for d in req.data
    for s in d.loss_fn_input_spans
    if s.WhichOneof("span") == "sampled_tokens"
  }


def parse(raw: bytes) -> pb.ForwardBackwardRequest:
  try:
    return pb.ForwardBackwardRequest.FromString(raw)
  except DecodeError as e:
    raise ValueError(f"bad ForwardBackwardRequest: {e}") from e


def cost(req) -> int:
  return sum(len(c.encoded_text.tokens) // 4 for d in req.data for c in d.model_input)


def loss_input(tensor: pb.Tensor) -> np.ndarray:
  if tensor.WhichOneof("encoding") == "sparse_csr":
    raise ValueError("sparse tensors are not supported")
  if len(tensor.shape) > 2:
    raise ValueError(f"expected at most 2-D tensor, got shape {list(tensor.shape)}")
  if tensor.dtype not in NUMPY_DTYPES:
    raise ValueError(f"tensors of {pb.DType.Name(tensor.dtype)} are not supported")
  arr = np.frombuffer(tensor.dense, NUMPY_DTYPES[tensor.dtype])
  return arr.reshape(tuple(tensor.shape)) if tensor.shape else (arr.reshape(()) if arr.size == 1 else arr)


def datums(req) -> list[Datum]:
  out = []
  for d in req.data:
    chunks = []
    for c in d.model_input:
      if (kind := c.WhichOneof("chunk")) != "encoded_text":
        raise ValueError(f"{kind} chunks are not supported, this trainer is text only")
      chunks.append(np.frombuffer(c.encoded_text.tokens, np.int32))
    toks = np.concatenate(chunks) if chunks else np.zeros(0, np.int32)
    inputs = {name: loss_input(t) for name, t in d.loss_fn_inputs.items()}
    out.append(Datum(toks, inputs, parse_spans(d.model_input_spans), parse_spans(d.loss_fn_input_spans)))
  return out


def loss_config(req) -> dict[str, float | str]:
  if req.loss_fn_config_v2:
    return {k: v.text if v.WhichOneof("value") == "text" else v.number for k, v in req.loss_fn_config_v2.items()}
  return dict(req.loss_fn_config)


def output(logprobs: list[np.ndarray], metrics: dict[str, float]) -> bytes:
  out, i = pb.ForwardBackwardOutput(loss_fn_output_type="ArrayRecord", metrics=metrics), 0
  while i < len(logprobs):
    trailing, j = logprobs[i].shape[1:], i + 1
    while j < len(logprobs) and logprobs[j].shape[1:] == trailing:
      j += 1
    chunk = logprobs[i:j]
    f = out.loss_fn_outputs.add(num_datums=len(chunk)).fields["logprobs"]
    f.dtype = pb.DTYPE_FLOAT32
    f.trailing_shape.extend(map(int, trailing))
    f.data = np.concatenate([x.reshape(-1) for x in chunk]).astype(np.float32).tobytes()
    f.offsets = np.cumsum([0] + [4 * x.size for x in chunk], dtype=np.int64).tobytes()
    i = j
  return out.SerializeToString()


def pack_topk(dst, topk: tuple[np.ndarray, np.ndarray]) -> None:
  tk_ids, tk_lps = topk
  dst.token_ids, dst.logprobs = tk_ids.astype(np.int32).tobytes(), tk_lps.astype(np.float32).tobytes()
  dst.k, dst.length = tk_ids.shape[-1], tk_ids.shape[0]


def pack_tensor(dst: pb.Tensor, arr: np.ndarray, shape, crow=None, col=None) -> None:
  dst.dtype = PB_DTYPES.get(arr.dtype.type, pb.DTYPE_FLOAT32)
  dst.shape.extend(map(int, shape))
  if crow is not None and col is not None:
    dst.sparse_csr.values = arr.tobytes()
    dst.sparse_csr.crow_indices = np.asarray(crow, np.int64).tobytes()
    dst.sparse_csr.col_indices = np.asarray(col, np.int64).tobytes()
  else:
    dst.dense = arr.tobytes()


def sample_output(
  sequences, prompt_logprobs=None, topk_prompt=None, target_prompt_logprobs=None, prompt_alt_tokens=None
):
  out = pb.SampleResponse()
  for s in sequences:
    seq = out.sequences.add()
    seq.stop_reason = pb.STOP_REASON_STOP if s.stop else pb.STOP_REASON_LENGTH
    seq.tokens, seq.logprobs = s.tokens.astype(np.int32).tobytes(), s.logprobs.astype(np.float32).tobytes()
    if s.topk:
      pack_topk(seq.topk_sampled_logprobs, s.topk)
  if prompt_logprobs is not None:
    out.prompt_logprobs = prompt_logprobs.astype(np.float32).tobytes()
  if topk_prompt is not None:
    pack_topk(out.topk_prompt_logprobs, topk_prompt)
  if target_prompt_logprobs is not None:
    arr, shape, crow, col = target_prompt_logprobs
    pack_tensor(out.target_prompt_logprobs, arr.astype(np.float32), shape, crow, col)
  if prompt_alt_tokens is not None:
    toks, lps = prompt_alt_tokens
    pack_tensor(out.prompt_alt_tokens.tokens, toks.astype(np.int32), toks.shape)
    pack_tensor(out.prompt_alt_tokens.logprobs, lps.astype(np.float32), lps.shape)
  return out.SerializeToString()
