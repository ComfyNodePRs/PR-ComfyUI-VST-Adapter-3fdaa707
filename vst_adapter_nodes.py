import os
import json
import torch
import numpy as np
from pedalboard import VST3Plugin
from mido import Message

# ==========================================
# 1. VST EFFECTS ADAPTER
# ==========================================
class ComfyUIVSTEffectAdapter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "vst_path": ("STRING", {"default": "C:/Program Files/Common Files/VST3/Effect.vst3"}),
                "bypass": (["False", "True"], {"default": "False"}),
            },
            "optional": {
                "vst_parameters_json": ("STRING", {
                    "multiline": True, 
                    "default": '{\n  "mix": 0.5\n}'
                }),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("AUDIO",)
    FUNCTION = "process_effect"
    CATEGORY = "Audio Processing/VST"

    def process_effect(self, audio, vst_path, bypass, vst_parameters_json="{}"):
        if bypass == "True" or not os.path.exists(vst_path):
            return (audio,)

        waveform_tensor = audio["waveform"]
        sample_rate = audio["sample_rate"]

        try:
            params = json.loads(vst_parameters_json) if vst_parameters_json.strip() else {}
        except Exception as e:
            print(f"[VST Effect] JSON Error: {e}")
            params = {}

        try:
            vst = VST3Plugin(vst_path)
            for param_name, value in params.items():
                if hasattr(vst, param_name):
                    setattr(vst, param_name, value)
                else:
                    vst.raw_parameter_values[param_name] = float(value)
        except Exception as e:
            print(f"[VST Effect] Initialization Failed: {e}")
            return (audio,)

        output_waveforms = []
        waveform_cpu = waveform_tensor.detach().cpu().to(torch.float32)
        
        for b in range(waveform_cpu.shape[0]):
            audio_np = waveform_cpu[b].numpy()
            try:
                processed_np = vst(audio_np, sample_rate=sample_rate)
                output_waveforms.append(torch.from_numpy(processed_np))
            except Exception as e:
                print(f"[VST Effect] Processing Error at index {b}: {e}")
                output_waveforms.append(waveform_cpu[b])

        processed_tensor = torch.stack(output_waveforms).to(waveform_tensor.device)
        return ({"waveform": processed_tensor, "sample_rate": sample_rate},)


# ==========================================
# 2. VST SYNTH / INSTRUMENT ADAPTER
# ==========================================
class ComfyUIVSTSynthAdapter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vst_path": ("STRING", {"default": "C:/Program Files/Common Files/VST3/Generator.vst3"}),
                "midi_note": ("INT", {"default": 60, "min": 0, "max": 127}), # 60 = Middle C
                "velocity": ("INT", {"default": 100, "min": 0, "max": 127}),
                "duration_seconds": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 300.0, "step": 0.1}),
                "sample_rate": ("INT", {"default": 44100, "options": [22050, 32000, 44100, 48000]}),
                "channels": ([2, 1], {"default": 2}), # Default Stereo
                "bypass": (["False", "True"], {"default": "False"}),
            },
            "optional": {
                "audio_reference": ("AUDIO",), # Optional upstream audio to auto-match duration/SR
                "vst_parameters_json": ("STRING", {
                    "multiline": True, 
                    "default": '{\n  "cutoff": 0.8\n}'
                }),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("AUDIO",)
    FUNCTION = "generate_audio"
    CATEGORY = "Audio Processing/VST"

    def generate_audio(self, vst_path, midi_note, velocity, duration_seconds, sample_rate, channels, bypass, audio_reference=None, vst_parameters_json="{}"):
        # Setup defaults or match baseline track parameters if audio_reference is passed
        batch_size = 1
        if audio_reference is not None and isinstance(audio_reference, dict):
            ref_waveform = audio_reference["waveform"]
            sample_rate = audio_reference["sample_rate"]
            channels = ref_waveform.shape[1]
            batch_size = ref_waveform.shape[0]
            duration_seconds = ref_waveform.shape[2] / sample_rate

        # Safe fallback blank canvas if bypassed
        num_samples = int(duration_seconds * sample_rate)
        fallback_tensor = torch.zeros((batch_size, channels, num_samples), dtype=torch.float32)
        fallback_output = {"waveform": fallback_tensor, "sample_rate": sample_rate}

        if bypass == "True" or not os.path.exists(vst_path):
            return (fallback_output,)

        try:
            params = json.loads(vst_parameters_json) if vst_parameters_json.strip() else {}
        except Exception as e:
            print(f"[VST Synth] JSON Error: {e}")
            params = {}

        try:
            vst = VST3Plugin(vst_path)
            for param_name, value in params.items():
                if hasattr(vst, param_name):
                    setattr(vst, param_name, value)
                else:
                    vst.raw_parameter_values[param_name] = float(value)
        except Exception as e:
            print(f"[VST Synth] Initialization Failed: {e}")
            return (fallback_output,)

        # Build basic MIDI sequence: Note On at zero, Note Off near conclusion
        midi_sequence = [
            Message("note_on", note=midi_note, velocity=velocity, time=0.0),
            Message("note_off", note=midi_note, velocity=0, time=max(0.0, duration_seconds - 0.05))
        ]

        output_waveforms = []
        
        for b in range(batch_size):
            # Synths need an empty incoming buffer frame to render synthesis streams into
            silent_input = np.zeros((channels, num_samples), dtype=np.float32)
            try:
                # Run engine rendering pass with injected MIDI data
                synthesized_np = vst(silent_input, sample_rate=sample_rate, midi_messages=midi_sequence)
                output_waveforms.append(torch.from_numpy(synthesized_np))
            except Exception as e:
                print(f"[VST Synth] Synthesis Execution Error at batch index {b}: {e}")
                output_waveforms.append(torch.zeros((channels, num_samples), dtype=torch.float32))

        processed_tensor = torch.stack(output_waveforms)
        return ({"waveform": processed_tensor, "sample_rate": sample_rate},)
