"""The Tinker wire format.

forward_backward and SampleResponse travel as protobuf end to end: the gateway forwards the bytes untouched, and the workers read or write tensors straight to them. Every other call is JSON.
"""

import struct
import sys
from dataclasses import dataclass

import numpy as np
from google.protobuf.message import DecodeError

from tinyrl.api.proto import tinker_public_pb2 as pb

assert sys.byteorder == "little", "the wire format is little endian"

PROTO = "application/x-protobuf"
JSON = "application/json"
MASK_LOGPROB = -99999.0  # the SDK's logprob for a top-k slot that wasn't scored

NUMPY_DTYPES = {
  pb.DTYPE_FLOAT32: np.float32,
  pb.DTYPE_INT64: np.int64,
  pb.DTYPE_INT32: np.int32,
}


@dataclass(frozen=True)
class Span:
  kind: str  # "prompt" | "sampled"
  sequence_id: str
  offset: int
  length: int


@dataclass(frozen=True)
class Datum:
  tokens: np.ndarray
  inputs: dict[str, np.ndarray]
  model_spans: tuple[Span, ...] = ()
  loss_spans: tuple[Span, ...] = ()


def pack_stability(ids: np.ndarray, lps: np.ndarray) -> bytes:
  return struct.pack("<II", *ids.shape) + ids.astype(np.int32).tobytes() + lps.astype(np.float32).tobytes()


def unpack_stability(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
  n, k = struct.unpack("<II", raw[:8])
  ids = np.frombuffer(raw, np.int32, n * k, 8).reshape(n, k)
  lps = np.frombuffer(raw, np.float32, n * k, 8 + 4 * n * k).reshape(n, k)
  return ids, lps


def parse_spans(spans) -> tuple[Span, ...]:
  out = []
  for s in spans:
    if (which := s.WhichOneof("span")) in ("sampled_tokens", "prompt_tokens"):
      p = getattr(s, which)
      out.append(Span("sampled" if which == "sampled_tokens" else "prompt", p.sequence_id, p.offset, p.length))
  return tuple(out)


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
    tokens = [chunk_tokens(chunk) for chunk in d.model_input]
    inputs = {name: loss_input(tensor) for name, tensor in d.loss_fn_inputs.items()}
    out.append(
      Datum(
        np.concatenate(tokens) if tokens else np.zeros(0, np.int32),
        inputs,
        parse_spans(d.model_input_spans),
        parse_spans(d.loss_fn_input_spans),
      )
    )
  return out


def chunk_tokens(chunk: pb.Chunk) -> np.ndarray:
  kind = chunk.WhichOneof("chunk")
  if kind != "encoded_text":
    raise ValueError(f"{kind} chunks are not supported, this trainer is text only")
  return np.frombuffer(chunk.encoded_text.tokens, np.int32)


def loss_input(tensor: pb.Tensor) -> np.ndarray:
  if tensor.WhichOneof("encoding") == "sparse_csr":
    raise ValueError("sparse tensors are not supported")
  if len(tensor.shape) > 2:
    raise ValueError(f"expected at most 2-D tensor, got shape {list(tensor.shape)}")
  arr = to_numpy(tensor.dtype, tensor.dense)
  if tensor.shape:
    return arr.reshape(tuple(tensor.shape))
  return arr.reshape(()) if arr.size == 1 else arr


def to_numpy(dtype: int, raw: bytes) -> np.ndarray:
  if dtype not in NUMPY_DTYPES:
    raise ValueError(f"tensors of {pb.DType.Name(dtype)} are not supported")
  return np.frombuffer(raw, NUMPY_DTYPES[dtype])


def loss_config(req: pb.ForwardBackwardRequest) -> dict[str, float | str]:
  # v2 holds strings as well as numbers. The SDK also writes its numbers into the legacy map, for older servers.
  if req.loss_fn_config_v2:
    return {k: v.text if v.WhichOneof("value") == "text" else v.number for k, v in req.loss_fn_config_v2.items()}
  return dict(req.loss_fn_config)


# ***** outputs *****


def output(logprobs: list[np.ndarray], metrics: dict[str, float]) -> bytes:
  """Pack each datum's logprobs into a ForwardBackwardOutput: one ArrayRecord per distinct trailing shape, sliced apart by byte offsets."""
  out = pb.ForwardBackwardOutput(loss_fn_output_type="ArrayRecord", metrics=metrics)
  i = 0
  while i < len(logprobs):
    trailing = logprobs[i].shape[1:]
    j = i + 1
    while j < len(logprobs) and logprobs[j].shape[1:] == trailing:
      j += 1
    chunk = logprobs[i:j]
    field = out.loss_fn_outputs.add(num_datums=len(chunk)).fields["logprobs"]
    field.dtype = pb.DTYPE_FLOAT32
    if trailing:
      field.trailing_shape.extend(int(d) for d in trailing)
    field.data = np.concatenate([x.reshape(-1) for x in chunk]).astype(np.float32).tobytes()
    field.offsets = np.cumsum([0] + [4 * x.size for x in chunk], dtype=np.int64).tobytes()
    i = j
  return out.SerializeToString()


@dataclass(frozen=True)
class SampleOut:
  stop: bool
  tokens: np.ndarray
  logprobs: np.ndarray
  topk: tuple[np.ndarray, np.ndarray] | None = None


def pack_topk(dst, topk: tuple[np.ndarray, np.ndarray]) -> None:
  tk_ids, tk_lps = topk
  dst.token_ids, dst.logprobs = tk_ids.astype(np.int32).tobytes(), tk_lps.astype(np.float32).tobytes()
  dst.k, dst.length = tk_ids.shape[-1], tk_ids.shape[0]


def pack_tensor(
  dst: pb.Tensor,
  arr: np.ndarray,
  shape: list[int] | tuple[int, ...],
  crow: list[int] | None = None,
  col: list[int] | None = None,
) -> None:
  dst.dtype = pb.DTYPE_INT32 if arr.dtype == np.int32 else pb.DTYPE_INT64 if arr.dtype == np.int64 else pb.DTYPE_FLOAT32
  dst.shape.extend(int(d) for d in shape)
  raw = arr.tobytes()
  if crow is not None and col is not None:
    dst.sparse_csr.values = raw
    dst.sparse_csr.crow_indices = np.asarray(crow, np.int64).tobytes()
    dst.sparse_csr.col_indices = np.asarray(col, np.int64).tobytes()
  else:
    dst.dense = raw


def sample_output(
  sequences: list[SampleOut],
  prompt_logprobs: np.ndarray | None = None,
  topk_prompt: tuple[np.ndarray, np.ndarray] | None = None,
  target_prompt_logprobs: tuple[np.ndarray, list[int], list[int] | None, list[int] | None] | None = None,
  prompt_alt_tokens: tuple[np.ndarray, np.ndarray] | None = None,
) -> bytes:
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
    alt_toks, alt_lps = prompt_alt_tokens
    pack_tensor(out.prompt_alt_tokens.tokens, alt_toks.astype(np.int32), alt_toks.shape)
    pack_tensor(out.prompt_alt_tokens.logprobs, alt_lps.astype(np.float32), alt_lps.shape)
  return out.SerializeToString()
