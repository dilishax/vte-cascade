"""The owner-confirmed retrospective R1 pilot and planned calibration sizes."""

DEV_GATE_START = 31
DEV_GATE_END = 80
DEV_GATE_SIZE = DEV_GATE_END - DEV_GATE_START + 1
DEV_GATE_SLICE = slice(DEV_GATE_START - 1, DEV_GATE_END)
DEV_GATE_STAGE = "dev_pilot"
CAL_SIZE = 100
TEST_SIZE = 240
