import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from train.utils.amp import create_grad_scaler  # noqa: E402


class AmpCompatibilityTest(unittest.TestCase):
    def test_create_cuda_grad_scaler_falls_back_to_legacy_torch_api(self):
        class FakeLegacyGradScaler:
            def __init__(self, enabled=True):
                self.enabled = enabled

            def scale(self, value):
                return value

            def step(self, optimizer):
                return None

            def update(self):
                return None

        class FakeTorch:
            class amp:
                pass

            class cuda:
                class amp:
                    GradScaler = FakeLegacyGradScaler

        scaler = create_grad_scaler(device_type="cuda", enabled=False, torch_module=FakeTorch)

        self.assertTrue(hasattr(scaler, "scale"))
        self.assertTrue(hasattr(scaler, "step"))
        self.assertTrue(hasattr(scaler, "update"))
        self.assertFalse(scaler.enabled)


if __name__ == "__main__":
    unittest.main()
