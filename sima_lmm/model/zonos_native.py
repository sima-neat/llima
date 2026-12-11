"""ZONOS parts for the LLiMa SDK graph, quantization and MPK pipeline."""

from dataclasses import asdict, dataclass
from functools import cached_property, lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from safetensors.torch import save_file

from sima_lmm.hf.zonos import ZonosCheckpoint, ZonosPartSource
from sima_lmm.hf.zonos_int8 import quantize_rows
from sima_lmm.model.base import BaseModel, FileGenPrecision
from sima_lmm.model.model_graph import ModelGraph
from sima_lmm.model.zac_decoder import ZacDecoderGraphs
from sima_lmm.model.zonos_backbone import BackboneParts


def validate_precision(expert_index, precision, part):
    if precision == FileGenPrecision.BF16:
        return
    if expert_index < 0 or precision != FileGenPrecision.A_BF16_W_INT8:
        raise ValueError(f"Unsupported ZONOS precision {precision} for {part}")


@lru_cache(maxsize=1)
def _checkpoint(directory):
    return ZonosCheckpoint(directory)


class _CompilerBackbone(BackboneParts):
    def __init__(self, part, source, layer_idx, rows, quantizable):
        self.part = part
        super().__init__(
            source,
            layer_idx,
            bf16=not quantizable,
            bf16_state=True,
            rows=rows,
        )

    def _graph(self, part, inputs, *, fp32=False, input_dtypes=None):
        if "bank" in inputs:
            inputs = dict(inputs)
            _, rows, depth, width = inputs.pop("bank")
            inputs.update({f"bank_{i}": (1, 1, rows, width) for i in range(depth)})
        return ModelGraph(self.part, inputs, not self.bf16, input_dtypes=input_dtypes)

    def _bank_input(self, graph):
        slots = [
            graph.inputs[f"bank_{i}"]
            for i in range(sum(name.startswith("bank_") for name in graph.inputs))
        ]
        bank = graph.concat(slots, 1) if len(slots) > 1 else slots[0]
        return graph.transpose(bank, [0, 2, 1, 3])


def zonos_attention_parts(model, precision, quantizable):
    """Bind the checkpoint's attention math to a standard language pre/post unit."""
    validate_precision(-1, precision, model.model_name)
    source = _checkpoint(model.hf_model.hf_cache)
    params = ZonosPartSource(source, model.model_name, model.sima_model_sdk_path)
    return _CompilerBackbone(params, source, model.layer_idx, model.num_tokens, quantizable)


@dataclass
class ZonosNativePart(BaseModel):
    kind: str
    rows: int
    layer_idx: int
    expert_idx: int

    @classmethod
    def from_language_model(cls, language, kind, rows, layer_idx, expert_idx):
        suffix = f"n{rows}_{kind}_layer{layer_idx}"
        if expert_idx >= 0:
            suffix += f"_expert{expert_idx}"
        return cls(
            language.cfg,
            f"{language.model_name}_{suffix}",
            kind,
            rows,
            layer_idx,
            expert_idx,
            sima_path=language.sima_path,
            hf_model=language.hf_model,
        )

    @property
    def source(self):
        return _checkpoint(self.hf_model.hf_cache)

    @cached_property
    def parameter_source(self):
        return ZonosPartSource(self.source, self.model_name, self.sima_model_sdk_path)

    def check_hf_param(self, name):
        return self.parameter_source.check_hf_param(name)

    def get_hf_param(self, name):
        return self.parameter_source.get_hf_param(name)

    def generate_graph(self, layer_cfg, quantizable):
        precision = layer_cfg["precision"]
        validate_precision(self.expert_idx, precision, self.model_name)

        if self.kind.startswith("zac_"):
            codec = ZacDecoderGraphs(
                self.source, bf16=not quantizable, compiler_part=self
            )
            if self.kind == "zac_fused":
                graph = codec.fused(self.rows)
            elif self.kind == "zac_stage":
                graph = codec.stage(self.layer_idx, self.rows)
            elif self.kind == "zac_head":
                graph = codec.head.build(self.rows * 16)
            else:
                graph = codec.latent(self.rows)
        else:
            part = _CompilerBackbone(self, self.source, self.layer_idx, self.rows, quantizable)
            if self.expert_idx >= 0:
                graph = self._expert(quantizable, precision)
            elif self.kind == "moe_weightedsum":
                width = self.source.config["lm"]["moe_routed_dim"]
                shape = (1, 1, self.rows, width)
                slots = 2 if self.rows == 1 else self.source.config["lm"]["n_experts"]
                inputs = {f"expert_{i}": shape for i in range(slots)}
                # Each of the two routes selects one output per row. Three BF16
                # limbs preserve the FP32 softmax weight until product rounding.
                inputs["weights"] = (1, self.rows, 2, 3 * slots)
                graph = ModelGraph(self, inputs, quantizable)
                experts = graph.concat(
                    [graph.inputs[f"expert_{i}"] for i in range(slots)], 1
                )
                experts = graph.transpose(experts, [0, 2, 1, 3])
                products = graph.matmul(
                    graph.inputs["weights"], graph.concat([experts] * 3, 2)
                )
                first = graph.slice(products, axis=2, start=0, stop=1)
                second = graph.slice(products, axis=2, start=1, stop=2)
                y = graph.reshape(graph.add(first, second), list(shape))
                graph.finish([graph.linear(part.base + ".feed_forward.latent_up", y)])
            elif self.kind == "linear_fused":
                graph = part.linear_mixer()
            elif self.kind == "router":
                graph = part.router(include_normalized=False)
            elif self.kind == "audio_head":
                graph = part.head(raw_logits=True)
            elif self.kind == "norm":
                graph = part.norm()
            elif self.kind == "dense":
                graph = part.dense()
            else:
                raise ValueError(f"Unknown ZONOS part {self.kind}")
        graph.save()

    def _expert(self, quantizable, precision):
        c = self.source.config["lm"]
        shape = (1, 1, self.rows, c["moe_routed_dim"])
        graph = ModelGraph(self, {"latent": shape}, quantizable)
        base = f"lm.layers.{self.layer_idx}.feed_forward.experts."

        def project(x, kind):
            weight = self.source.tensor(base + kind)[self.expert_idx].float().numpy()
            if not quantizable and precision == FileGenPrecision.A_BF16_W_INT8:
                q, scales = quantize_rows(weight)
                params = scales, q
            else:
                params = weight
            name = f"{base}{self.expert_idx}.{kind}"
            return graph.linear(
                name,
                x,
                get_param_func=lambda _: params,
                check_param_func=lambda k: k == name + ".weight",
                relocatable=True,
            )

        packed = project(graph.inputs["latent"], "gate_up_proj")
        h = c["moe_hidden"]
        gate = graph.activation(graph.slice(packed, axis=3, start=0, stop=h), "silu")
        up = graph.slice(packed, axis=3, start=h, stop=2 * h)
        graph.finish([project(graph.mul(gate, up), "down_proj")])
        return graph


def write_runtime_assets(model, resume):
    target = model.sima_devkit_path
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as tmp:
        directory = Path(tmp)
        source = _checkpoint(model.hf_model.hf_cache)
        for name in (
            "config.json",
            "tokenizer.json",
            "voices.json",
            "voices.safetensors",
        ):
            shutil.copyfile(source.source.hf_cache / name, directory / name)
        for notice in (
            source.source.hf_cache / "NOTICE",
            *(source.source.hf_cache / "licenses").glob("*.txt"),
        ):
            if notice.is_file():
                dest = directory / notice.relative_to(source.source.hf_cache)
                dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(notice, dest)
        pipeline = asdict(model.cfg.pipeline_cfg)
        from sima_lmm.config.vlm_config import (
            group_cache_model_indices,
            single_cache_model_indices,
        )

        pipeline["zonos_group_cache_indices"] = group_cache_model_indices(
            model.cfg.pipeline_cfg
        )
        pipeline["zonos_single_cache_indices"] = single_cache_model_indices(
            model.cfg.pipeline_cfg
        )
        metadata = dict(
            backbone_abi=2,
            pipeline=pipeline,
            semantic_history=source.tensor("codec.semantic_head.0.dwconv.weight").shape[
                -1
            ]
            - 1,
            head_history=source.tensor("codec.head.blocks.0.dwconv.weight").shape[-1]
            - 1,
        )
        (directory / "zonos_runtime.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        path = directory / "zonos_host.safetensors"
        keys = [
            k
            for k in source.source.weight_map
            if k.startswith(
                (
                    "lm.multi_embedder.",
                    "lm.speaker_projection.",
                    "lm.condition_embeddings.",
                )
            )
            or k.endswith((".balancing_biases", ".codebook"))
            or k in ("codec.head.mixer.weight", "codec.to_external_kernel")
        ]
        if resume and (target / path.name).is_file():
            path = target / path.name
        else:
            save_file({k: source.tensor(k).contiguous() for k in keys}, str(path))
        shutil.copymode(directory / "config.json", path)
        (directory / "vlm_config.json").write_text(
            json.dumps(asdict(model.cfg), indent=2) + "\n"
        )
        # Publish complete assets, with the config readiness marker last.
        for asset in sorted(
            directory.rglob("*"), key=lambda f: f.name == "vlm_config.json"
        ):
            if asset.is_file():
                destination = target / asset.relative_to(directory)
                destination.parent.mkdir(exist_ok=True)
                asset.replace(destination)
