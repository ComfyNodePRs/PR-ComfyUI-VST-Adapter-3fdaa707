from .vst_adapter_nodes import ComfyUIVSTEffectAdapter, ComfyUIVSTSynthAdapter

NODE_CLASS_MAPPINGS = {
    "ComfyUIVSTEffectAdapter": ComfyUIVSTEffectAdapter,
    "ComfyUIVSTSynthAdapter": ComfyUIVSTSynthAdapter
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ComfyUIVSTEffectAdapter": "VST Effect Processing Host",
    "ComfyUIVSTSynthAdapter": "VST Synth Generator Host"
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
