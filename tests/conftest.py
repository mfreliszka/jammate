import pytest

from jammate.audio import engine as engine_module
from jammate.audio.devices import DeviceInventory
from tests.fakes import INPUT_DEVICE, OUTPUT_DEVICE, FakeStream


def _fake_default_inventory() -> DeviceInventory:
    return DeviceInventory(
        devices=(INPUT_DEVICE, OUTPUT_DEVICE),
        default_input_index=INPUT_DEVICE.index,
        default_output_index=OUTPUT_DEVICE.index,
    )


@pytest.fixture
def fake_stream(monkeypatch: pytest.MonkeyPatch) -> type[FakeStream]:
    """Replace `sd.Stream` and `query_inventory` in the engine for hardware-free CI VMs."""
    FakeStream.reset()
    monkeypatch.setattr(engine_module.sd, "Stream", FakeStream)
    monkeypatch.setattr(engine_module, "query_inventory", _fake_default_inventory)
    return FakeStream
