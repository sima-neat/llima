"""Compile LFM3 Audio components with BF16 activations/state and INT8 compute weights."""

from sima_lmm.host.lfm3_audio_contract import load_supported_checkpoint
from sima_lmm.host.compile_lfm2_audio import TOKENIZER_FILES, main as compile_components
from sima_lmm.model.lfm3_audio_compiler import plan_lfm3_audio_components


def main():
    compile_components(checkpoint_loader=load_supported_checkpoint, planner=plan_lfm3_audio_components,
                       default_options=dict(group_size=64, audio_frames=1501, decoder_frames=1),
                       source_files=("config.json", "model.safetensors", "generation_config.json",
                                     "audio_tokenizer/config.json", "audio_tokenizer/model.safetensors", *TOKENIZER_FILES))


if __name__ == "__main__":
    main()
