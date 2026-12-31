import dataclasses

@dataclasses.dataclass(frozen=True)
class LayerID:
    """
    Identifies a part of a model that may be treated as a
    single model for the purpose of compiling and running
    on the MLA.
    The set of valid layer ID values depends on the model
    architecture.

    Args:
        part: Type of layer.  Valid values are 'group_pre',
            'group_cache', 'group_sliding_cache', 'group_post', 'single_pre',
            'single_cache', 'single_sliding_cache', 'single_post', 'group_conv',
            'single_conv', 'group_linear', 'single_linear', 'conv_post_final', 'vision', 'audio',
            'group_per_layer',
            'single_per_layer', 'group_dflash_context', 'single_dflash_context',
            and for Mixture-of-Experts models 'group_router',
            'single_router', 'group_weightedsum', 'single_weightedsum',
            'group_expert_template' and 'single_expert_template' (one expert
            template per token width serves every layer and expert), and for
            streamed experts 'single_final_head', 'group_moe_combine',
            'single_moe_combine' and 'single_moe_dense'.
        part_idx: Index of the layer.
    """
    part: str
    part_idx: int
