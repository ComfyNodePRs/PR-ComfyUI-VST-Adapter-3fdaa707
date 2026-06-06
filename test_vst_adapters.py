import unittest
from unittest.mock import patch, MagicMock, mock_open
import torch
import numpy as np
import json

# Import the adapters from your node file
# Assumes your file is named vst_adapter_nodes.py
#from vst_adapter_nodes import ComfyUIVSTEffectAdapter, ComfyUIVSTSynthAdapter
from vst_adapter_nodes import ComfyUIVSTEffectAdapter, ComfyUIVSTSynthAdapter

class TestComfyUIVSTEffectAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = ComfyUIVSTEffectAdapter()
        # Mock ComfyUI input audio frame: Batch=2, Channels=2, Samples=44100 (1 second at 44.1kHz)
        self.sample_rate = 44100
        self.waveform = torch.zeros((2, 2, self.sample_rate), dtype=torch.float32)
        self.mock_audio = {
            "waveform": self.waveform,
            "sample_rate": self.sample_rate
        }
        self.vst_path = "/mock/path/to/effect.vst3"

    @patch('os.path.exists', return_value=True)
    @patch('vst_adapter_nodes.VST3Plugin')
    def test_effect_processing_success(self, mock_vst_class, mock_exists):
        """Test standard pipeline execution when VST is loaded successfully."""
        # Setup mock VST instance behavior
        mock_vst_instance = MagicMock()
        # Pedalboard returns a numpy array. Match incoming shape per batch element: (channels, samples)
        mock_vst_instance.return_value = np.zeros((2, self.sample_rate), dtype=np.float32)
        mock_vst_class.return_value = mock_vst_instance

        params_json = '{"mix": 0.8, "room_size": 0.5}'
        
        # Execute node
        result = self.adapter.process_effect(
            audio=self.mock_audio,
            vst_path=self.vst_path,
            bypass="False",
            vst_parameters_json=params_json
        )

        # Assertions
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 1)
        self.assertIn("waveform", result[0])
        self.assertEqual(result[0]["sample_rate"], self.sample_rate)
        
        # Confirm array dimensions survived tracking back to the tensor stack [B, C, S]
        self.assertEqual(result[0]["waveform"].shape, (2, 2, self.sample_rate))
        
        # Ensure parameter extraction was called on mock
        mock_vst_class.assert_called_once_with(self.vst_path)

    def test_effect_bypass(self):
        """Test that enabling bypass outputs the unmodified tensor immediately."""
        result = self.adapter.process_effect(
            audio=self.mock_audio,
            vst_path=self.vst_path,
            bypass="True"
        )
        # Tensors should be identical reference points
        self.assertIs(result[0], self.mock_audio)

    @patch('os.path.exists', return_value=False)
    def test_effect_missing_file_fallback(self, mock_exists):
        """Test graceful baseline fallback if the plugin file doesn't exist on disk."""
        result = self.adapter.process_effect(
            audio=self.mock_audio,
            vst_path="/invalid/path/plugin.vst3",
            bypass="False"
        )
        self.assertIs(result[0], self.mock_audio)

    
    @patch('os.path.exists', return_value=True)
    @patch('vst_adapter_nodes.VST3Plugin')
    @patch('builtins.print')
    def test_effect_malformed_json_handling(self,mock_print, mock_vst_class, mock_exists):
        """Verify processing continues undamaged even if user provides garbage JSON string input."""
        mock_vst_instance = MagicMock()
        mock_vst_instance.return_value = np.zeros((2, self.sample_rate), dtype=np.float32)
        mock_vst_class.return_value = mock_vst_instance

        invalid_json = "{ malformed _ json !!!"
        
        # Should catch exception internally and run processing with empty dictionary params
        result = self.adapter.process_effect(
            audio=self.mock_audio,
            vst_path=self.vst_path,
            bypass="False",
            vst_parameters_json=invalid_json
        )
        self.assertEqual(result[0]["waveform"].shape, (2, 2, self.sample_rate))


class TestComfyUIVSTSynthAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = ComfyUIVSTSynthAdapter()
        self.vst_path = "/mock/path/to/synth.vst3"

    @patch('os.path.exists', return_value=True)
    @patch('vst_adapter_nodes.VST3Plugin')
    @patch('vst_adapter_nodes.Message')
    def test_synth_generation_manual_specs(self, mock_message, mock_vst_class, mock_exists):
        """Test synth synthesis from purely manual duration/spec controls."""
        mock_vst_instance = MagicMock()
        # Expecting stereo output based on manual inputs: channels=2, samples = 2.0s * 44100
        expected_samples = int(2.0 * 44100)
        mock_vst_instance.return_value = np.zeros((2, expected_samples), dtype=np.float32)
        mock_vst_class.return_value = mock_vst_instance

        result = self.adapter.generate_audio(
            vst_path=self.vst_path,
            midi_note=60,
            velocity=100,
            duration_seconds=2.0,
            sample_rate=44100,
            channels=2,
            bypass="False"
        )

        self.assertEqual(result[0]["waveform"].shape, (1, 2, expected_samples))
        self.assertEqual(result[0]["sample_rate"], 44100)

    @patch('os.path.exists', return_value=True)
    @patch('vst_adapter_nodes.VST3Plugin')
    def test_synth_generation_with_audio_reference(self, mock_vst_class, mock_exists):
        """Verify the node adapts matching shapes when an external diffusion reference is connected."""
        # Create a sample reference input representing a specific generation output batch
        ref_sample_rate = 32000
        ref_waveform = torch.zeros((3, 1, int(ref_sample_rate * 1.5)), dtype=torch.float32) # Batch=3, Mono, 1.5s
        audio_reference = {"waveform": ref_waveform, "sample_rate": ref_sample_rate}

        mock_vst_instance = MagicMock()
        mock_vst_instance.return_value = np.zeros((1, int(ref_sample_rate * 1.5)), dtype=np.float32)
        mock_vst_class.return_value = mock_vst_instance

        result = self.adapter.generate_audio(
            vst_path=self.vst_path,
            midi_note=48,
            velocity=120,
            duration_seconds=10.0, # This manual input should be overridden by reference track properties
            sample_rate=44100,      # Overridden
            channels=2,             # Overridden
            bypass="False",
            audio_reference=audio_reference
        )

        # Output shape must dynamically duplicate reference tracks: Batch=3, Mono, Samples=48000
        self.assertEqual(result[0]["waveform"].shape, (3, 1, int(ref_sample_rate * 1.5)))
        self.assertEqual(result[0]["sample_rate"], ref_sample_rate)


if __name__ == '__main__':
    unittest.main()
